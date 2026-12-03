"""Frozen two-stage detector/density predictions with a learned spatial count gate."""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from model_data import PestDataset, DetectorDensity, build_detector, collate, seed_all
from train import (DEFAULT_BOX_CONFIG, file_sha256, metrics, run_directory,
                   save_checkpoint, summarize, write_json)


def box_mass(detection, size=160, threshold=.30):
    """Rasterize each accepted detection as one normalized Gaussian."""
    output = np.zeros((size, size), np.float32)
    boxes = detection['boxes'].detach().cpu().numpy()
    scores = detection['scores'].detach().cpu().numpy()
    for box in boxes[scores >= threshold]:
        cx, cy = (box[0] + box[2]) / 8, (box[1] + box[3]) / 8
        sx = max(1., (box[2] - box[0]) / 16)
        sy = max(1., (box[3] - box[1]) / 16)
        x0, x1 = max(0, int(cx - 3 * sx)), min(size, int(cx + 3 * sx) + 1)
        y0, y1 = max(0, int(cy - 3 * sy)), min(size, int(cy + 3 * sy) + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        patch = np.exp(-.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
        output[y0:y1, x0:x1] += patch / patch.sum()
    return output


class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(4, 24, 5, padding=2), nn.SiLU(),
                                 nn.Conv2d(24, 24, 5, padding=2), nn.SiLU(),
                                 nn.Conv2d(24, 1, 5, padding=2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, maps):
        den, box = maps[:, :1], maps[:, 1:2]
        local_den = F.avg_pool2d(den, 9, stride=1, padding=4)
        local_box = F.avg_pool2d(box, 9, stride=1, padding=4)
        gate = self.net(100 * torch.cat((den, box, local_den, local_box), 1)).sigmoid()
        return gate * box + (1 - gate) * den, gate


class Cache(Dataset):
    def __init__(self, folder):
        self.arr = np.load(folder / 'maps.npy', mmap_mode='r')
        self.meta = json.loads((folder / 'meta.json').read_text())

    def __len__(self):
        return len(self.arr)

    def __getitem__(self, index):
        return torch.from_numpy(self.arr[index].astype(np.float32)), self.meta[index]


@torch.no_grad()
def build_cache(model, dataset, folder, device, workers):
    # Each run owns a fresh directory; validation maps are reused across gate epochs.
    folder.mkdir(parents=True, exist_ok=False)
    model.eval()
    array = np.lib.format.open_memmap(folder / 'maps.npy', mode='w+', dtype='float16',
                                      shape=(len(dataset), 3, 160, 160))
    loader = DataLoader(dataset, batch_size=2, shuffle=False, num_workers=workers,
                        collate_fn=collate)
    records, offset = [], 0
    for images, _, target, meta in loader:
        _, density, detections = model([im.to(device) for im in images])
        for i, record in enumerate(meta):
            den = density[i, 0].float().cpu().numpy()
            box = box_mass(detections[i])
            gt = target[i, 0].numpy()
            if abs(float(box.sum()) - int((detections[i]['scores'] >= .30).sum())) > .01:
                raise RuntimeError('Box mass does not equal selected detection count')
            if abs(float(gt.sum()) - record['gt']) > .01:
                raise RuntimeError('Target mass does not equal annotation count')
            array[offset] = np.stack((den, box, gt))
            records.append(record)
            offset += 1
    array.flush()
    write_json(folder / 'meta.json', records)
    write_json(folder / 'done.json', {'n': offset, 'time': time.time()})


@torch.no_grad()
def evaluate(gate, dataset, device):
    gate.eval()
    rows = []
    for maps, records in DataLoader(dataset, batch_size=16, shuffle=False, collate_fn=lambda b:
                                    (torch.stack([x[0] for x in b]), [x[1] for x in b])):
        maps = maps.to(device)
        fused, route = gate(maps)
        for i, record in enumerate(records):
            row = dict(record)
            row['count_box'] = float(maps[i, 1].sum().item())
            row['count_den'] = float(maps[i, 0].sum().item())
            row['count_fused'] = float(fused[i].sum().item())
            row['mean_box_gate'] = float(route[i].mean().item())
            rows.append(row)
    return rows, summarize_fused(rows)


def summarize_fused(rows):
    out = summarize(rows)
    out['overall']['count_fused'] = metrics(rows, 'count_fused')
    for group in out:
        if group != 'overall':
            out[group]['count_fused'] = metrics([r for r in rows if r['group'] == group],
                                                'count_fused')
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--density', required=True, help='Validation-selected density checkpoint (best.pt).')
    p.add_argument('--out', required=True, help='New or empty output directory.')
    p.add_argument('--data', required=True, help='Dataset root containing images/ and labels/.')
    p.add_argument('--box-config', default=DEFAULT_BOX_CONFIG)
    p.add_argument('--groups', help='Optional JSON mapping image stems to reporting groups.')
    p.add_argument('--device', choices=['cuda', 'cpu'],
                   default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--epochs', type=int, default=12)
    p.add_argument('--workers', type=int, default=2)
    args = p.parse_args()
    if args.epochs < 1 or args.workers < 0:
        p.error('--epochs must be positive and --workers must be nonnegative')
    if args.device == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA is unavailable; pass --device cpu or install a CUDA-enabled PyTorch')
    with run_directory(args.out) as out:
        train_gate(args, out)


def train_gate(args, out):
    torch.set_num_threads(4)
    source = Path(args.density)
    checkpoint = torch.load(source, map_location='cpu', weights_only=False)
    density_config = checkpoint['config']
    if (density_config.get('mode') != 'density' or density_config.get('ablation')
            or density_config.get('ablation_arm') or density_config.get('no_det_loss')):
        raise ValueError('Use a global or roi density checkpoint trained without ablations')
    variant = density_config['variant']
    if variant not in ('global', 'roi'):
        raise ValueError('Unsupported density variant: ' + str(variant))
    seed = density_config['seed']
    seed_all(seed)
    model = DetectorDensity(build_detector(), variant)
    model.load_state_dict(checkpoint['model'], strict=True)
    device = torch.device(args.device)
    model.to(device).eval()
    groups = json.loads(Path(args.groups).read_text()) if args.groups else {}
    config = dict(vars(args), seed=seed, variant=variant, density_checkpoint=str(source),
                  density_sha256=file_sha256(source),
                  gate_code_sha256=file_sha256(__file__),
                  selection='validation fused-count MAE',
                  count_box_threshold=.30, gate_train_split='train')
    write_json(out / 'config.json', config)
    for split in ('train', 'val'):
        dataset = PestDataset(args.data, split, args.box_config, groups=groups)
        build_cache(model, dataset, out / split, device, args.workers)
        print('CACHE', split, len(dataset), flush=True)
    del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    train_data, val_data = Cache(out / 'train'), Cache(out / 'val')
    gate = Gate().to(device)
    opt = torch.optim.AdamW(gate.parameters(), lr=1e-3, weight_decay=1e-4)
    history, best = [], math.inf
    for epoch in range(1, args.epochs + 1):
        gate.train()
        losses = []
        loader = DataLoader(train_data, batch_size=16, shuffle=True, num_workers=0)
        for maps, _ in loader:
            maps = maps.to(device)
            fused, _ = gate(maps)
            target = maps[:, 2:3]
            map_loss = (fused - target).square().flatten(1).sum(1).mean()
            count_loss = (fused.flatten(1).sum(1) - target.flatten(1).sum(1)).abs().mean()
            loss = map_loss + .1 * count_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        rows, score = evaluate(gate, val_data, device)
        mae = score['overall']['count_fused']['mae']
        history.append(dict(epoch=epoch, train_loss=float(np.mean(losses)), val=score))
        write_json(out / 'history.json', history)
        if mae < best:
            best = mae
            save_checkpoint(out / 'best.pt', dict(model=gate.state_dict(), epoch=epoch,
                                                  val=score, config=config))
            write_json(out / 'best_val_predictions.json', dict(rows=rows, metrics=score))
        print('EPOCH', epoch, 'fused_mae', mae, 'best', best, flush=True)
    state = torch.load(out / 'best.pt', map_location='cpu', weights_only=False)
    gate.load_state_dict(state['model'])
    model = DetectorDensity(build_detector(), variant)
    model.load_state_dict(checkpoint['model'], strict=True)
    model.to(device).eval()
    test_data = PestDataset(args.data, 'test', args.box_config, groups=groups)
    build_cache(model, test_data, out / 'test', device, args.workers)
    rows, score = evaluate(gate, Cache(out / 'test'), device)
    write_json(out / 'test_predictions.json', dict(rows=rows, metrics=score,
        selected_epoch=state['epoch'], gate_sha256=file_sha256(out / 'best.pt'),
        density_sha256=config['density_sha256']))
    write_json(out / 'finished.json', dict(status='completed', best_epoch=state['epoch'], test=score))
    print('TEST', json.dumps(score['overall']), flush=True)


if __name__ == '__main__':
    main()
