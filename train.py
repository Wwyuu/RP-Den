"""Train on train/val; evaluate test only after validation-based selection."""
import argparse
import hashlib
import json
import math
import os
import platform
from contextlib import contextmanager
import random
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from filelock import FileLock
from torch.utils.data import DataLoader

from model_data import (PestDataset, DetectorDensity, build_detector, collate,
                        density_loss, seed_all, worker_seed)


DEFAULT_BOX_CONFIG = str(Path(__file__).resolve().parent / 'configs' / 'pseudo_box_sides.json')


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def run_directory(path, resume=False):
    """Serialize writers and protect existing outputs from accidental replacement."""
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    lock = out / '.run.lock'
    with FileLock(str(lock), timeout=0):
        if resume:
            if not (out / 'last.pt').is_file() or (out / 'finished.json').exists():
                raise ValueError(f'Resume requires an unfinished run with last.pt in {out}')
        elif any(entry != lock for entry in out.iterdir()):
            raise FileExistsError(f'Choose an empty output directory: {out}')
        yield out


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def save_checkpoint(path, value):
    path = Path(path)
    temp = path.with_suffix('.tmp.pt')
    torch.save(value, temp)
    temp.replace(path)


def metrics(rows, key):
    errors = [row[key] - row['gt'] for row in rows]
    return dict(n=len(errors), mae=statistics.mean(abs(e) for e in errors),
                rmse=math.sqrt(statistics.mean(e * e for e in errors)))


def summarize(rows):
    result = {'overall': {k: metrics(rows, k) for k in ['count_box', 'count_den']
                           if k in rows[0]}}
    for group in sorted(set(row['group'] for row in rows)):
        selected = [row for row in rows if row['group'] == group]
        result[group] = {k: metrics(selected, k) for k in result['overall']}
    return result


def to_device(batch, device):
    images, targets, density, meta = batch
    return ([im.to(device) for im in images],
            [{k: v.to(device) for k, v in target.items()} for target in targets],
            density.to(device), meta)


@torch.no_grad()
def evaluate(model, loader, device, mode, max_batches=0):
    model.eval()
    rows = []
    for step, batch in enumerate(loader):
        if max_batches and step >= max_batches:
            break
        images, _, _, meta = to_device(batch, device)
        if mode == 'detector':
            detections, density = model(images), None
        else:
            _, density, detections = model(images)
        for index, record in enumerate(meta):
            record = dict(record)
            record['count_box'] = int((detections[index]['scores'] >= .30).sum().item())
            if density is not None:
                record['count_den'] = float(density[index].sum().item())
            rows.append(record)
    return rows, summarize(rows)


def get_loader(dataset, args, training=False):
    generator = torch.Generator().manual_seed(args.seed + (0 if training else 10000))
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=training,
                      num_workers=args.workers, pin_memory=args.device == 'cuda', collate_fn=collate,
                      worker_init_fn=worker_seed, persistent_workers=False,
                      generator=generator)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode', choices=['detector', 'density'], required=True)
    ap.add_argument('--variant', choices=['global', 'roi'], default='global')
    ap.add_argument('--data', required=True, help='Dataset root containing images/ and labels/.')
    ap.add_argument('--device', choices=['cuda', 'cpu'],
                    default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--ablation', choices=['geometry', 'shuffle', 'grid', 'no_p2',
                                           'no_axismix', 'roi_no_p2', 'roi_no_axismix'])
    ap.add_argument('--box-config', default=DEFAULT_BOX_CONFIG)
    ap.add_argument('--groups')
    ap.add_argument('--out', required=True)
    ap.add_argument('--init')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--epochs', type=int, help='Defaults to 30 for detector and 25 for density.')
    ap.add_argument('--batch-size', type=int, default=2)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--max-batches', type=int, default=0)
    ap.add_argument('--val-max-batches', type=int, default=0)
    ap.add_argument('--skip-test', action='store_true')
    ap.add_argument('--resume', action='store_true')
    args = ap.parse_args()
    if args.epochs is None:
        args.epochs = 30 if args.mode == 'detector' else 25
    if min(args.epochs, args.batch_size, args.threads) < 1:
        ap.error('--epochs, --batch-size and --threads must be positive')
    if min(args.workers, args.max_batches, args.val_max_batches) < 0:
        ap.error('--workers, --max-batches and --val-max-batches must be nonnegative')
    if (args.mode == 'density') != bool(args.init):
        ap.error('Specify --init with --mode density only, using the matched detector checkpoint')
    if args.ablation:
        variant = 'global' if args.ablation in ('no_p2', 'no_axismix') else 'roi'
        if args.mode != 'density' or args.variant != variant:
            ap.error(f'--ablation {args.ablation} requires --mode density --variant {variant}')
    if args.device == 'cuda' and not torch.cuda.is_available():
        ap.error('CUDA is unavailable; pass --device cpu or install a CUDA-enabled PyTorch')
    with run_directory(args.out, resume=args.resume) as out:
        train(args, out)


def train(args, out):
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    seed_all(args.seed)
    groups = json.loads(Path(args.groups).read_text()) if args.groups else {}
    train_ds = PestDataset(args.data, 'train', args.box_config, augment=True, groups=groups)
    val_ds = PestDataset(args.data, 'val', args.box_config, groups=groups)
    data_manifest = {'train': train_ds.manifest, 'val': val_ds.manifest}
    dataset_hash = hashlib.sha256(json.dumps(data_manifest, sort_keys=True).encode()).hexdigest()
    configuration = dict(vars(args), python=platform.python_version(),
                         torch=torch.__version__, torchvision=torchvision.__version__,
                         cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                         cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                         dataset_hash=dataset_hash, selection='validation count_box MAE' if
                         args.mode == 'detector' else 'validation count_den MAE',
                         box_config_sha256=file_sha256(args.box_config),
                         group_config_sha256=file_sha256(args.groups)
                         if args.groups else None,
                         sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in Path(__file__).parent.glob('*.py')})
    if args.init:
        configuration['init_sha256'] = file_sha256(args.init)
    resume_state = None
    if args.resume:
        resume_state = torch.load(out / 'last.pt', map_location='cpu', weights_only=False)
        saved_config = resume_state['config']
        for key in ('mode', 'variant', 'ablation', 'epochs', 'seed', 'batch_size', 'max_batches',
                    'val_max_batches', 'workers', 'device', 'dataset_hash', 'init_sha256',
                    'box_config_sha256', 'group_config_sha256'):
            if saved_config.get(key) != configuration.get(key):
                raise ValueError(f'Cannot resume a run with a different {key}')
    write_json(out / 'data_manifest.json', data_manifest)
    train_loader = get_loader(train_ds, args, True)
    val_loader = get_loader(val_ds, args)
    detector = build_detector(pretrained=args.mode == 'detector')
    if args.mode == 'density':
        checkpoint = torch.load(args.init, map_location='cpu', weights_only=False)
        if checkpoint['config']['mode'] != 'detector' or checkpoint['config']['seed'] != args.seed:
            raise ValueError('--init must be a detector checkpoint from the same seed')
        detector.load_state_dict(checkpoint['model'], strict=True)
        if args.ablation:
            from ablations import build_ablation
            model = build_ablation(detector, args.ablation)
        else:
            model = DetectorDensity(detector, args.variant)
        model.to(device)
        optimizer = torch.optim.AdamW([
            {'params': model.detector.parameters(), 'lr': 1e-5},
            {'params': model.density.parameters(), 'lr': 1e-3}], weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=1e-6)
    else:
        model = detector.to(device)
        optimizer = torch.optim.SGD(model.parameters(), lr=.005, momentum=.9, weight_decay=.0005)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[20, 27], gamma=.1)
    configuration['parameter_count'] = sum(p.numel() for p in model.parameters())
    write_json(out / 'config.json', configuration)
    history, first_epoch, best = [], 1, float('inf')
    if resume_state is not None:
        checkpoint = resume_state
        model.load_state_dict(checkpoint['model'], strict=True)
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        first_epoch, best = checkpoint['epoch'] + 1, checkpoint['best_val_mae']
        history = checkpoint['history']
        random.setstate(checkpoint['rng']['python'])
        np.random.set_state(checkpoint['rng']['numpy'])
        torch.set_rng_state(checkpoint['rng']['torch'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all(checkpoint['rng']['cuda'])
        train_loader.generator.set_state(checkpoint['rng']['train_loader'])
        val_loader.generator.set_state(checkpoint['rng']['val_loader'])
        del checkpoint, resume_state
    print('START', json.dumps(configuration), flush=True)
    started = time.time()
    for epoch in range(first_epoch, args.epochs + 1):
        model.train()
        frozen = args.mode == 'density' and epoch <= 3
        if args.mode == 'density':
            model.detector.requires_grad_(not frozen)
            if frozen:
                model.detector.eval()
        elapsed_epoch, totals = time.time(), []
        n_steps = min(len(train_loader), args.max_batches or len(train_loader))
        for step, batch in enumerate(train_loader):
            if step >= n_steps:
                break
            images, targets, target_den, meta = to_device(batch, device)
            if not torch.allclose(target_den.flatten(1).sum(1),
                                  torch.tensor([m['gt'] for m in meta], device=device).float(),
                                  atol=1e-3, rtol=1e-5):
                raise RuntimeError('Density target mass does not match point count')
            if args.mode == 'detector':
                losses = model(images, targets)
                loss = sum(losses.values())
                if epoch == 1:
                    warm = .01 + .99 * min(1., (step + 1) / 500)
                    for group in optimizer.param_groups:
                        group['lr'] = .005 * warm
            else:
                losses, predicted_den, _ = model(images, targets)
                den_loss, loss_map, loss_count = density_loss(predicted_den, target_den)
                loss = den_loss + sum(losses.values())
                losses = dict(losses, density_map=loss_map, density_count=loss_count)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite loss: ' + str(losses))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            totals.append(float(loss.item()))
            if step < 3 or (step + 1) % 50 == 0 or step + 1 == n_steps:
                duration = time.time() - elapsed_epoch
                progress = dict(mode=args.mode, variant=args.variant, seed=args.seed,
                    epoch=epoch, total_epochs=args.epochs, step=step + 1,
                    steps_per_epoch=n_steps, loss=totals[-1],
                    terms={k: float(v.detach().item()) for k, v in losses.items()},
                    seconds_per_step=duration / (step + 1),
                    epoch_eta_seconds=duration / (step + 1) * (n_steps - step - 1),
                    allocated_mib=torch.cuda.max_memory_allocated(device) / 1024 ** 2 if device.type == 'cuda' else 0)
                write_json(out / 'progress.json', progress)
                print('PROGRESS', json.dumps(progress), flush=True)
        rows, validation = evaluate(model, val_loader, device, args.mode, args.val_max_batches)
        key = 'count_box' if args.mode == 'detector' else 'count_den'
        score = validation['overall'][key]['mae']
        scheduler.step()
        record = dict(epoch=epoch, train_loss=statistics.mean(totals),
                      val=validation, seconds=time.time() - elapsed_epoch,
                      frozen_detector=frozen)
        history.append(record)
        if score < best:
            best = score
            save_checkpoint(out / 'best.pt', dict(model=model.state_dict(), epoch=epoch,
                config=configuration, val=validation, best_val_mae=best))
            write_json(out / 'best_val_predictions.json', dict(epoch=epoch, metrics=validation, rows=rows))
        save_checkpoint(out / 'last.pt', dict(model=model.state_dict(), epoch=epoch,
            optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
            best_val_mae=best, config=configuration, history=history,
            rng=dict(python=random.getstate(), numpy=np.random.get_state(),
                     torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if device.type == 'cuda' else [],
                     train_loader=train_loader.generator.get_state(),
                     val_loader=val_loader.generator.get_state())))
        write_json(out / 'history.json', history)
        print('EPOCH', epoch, 'val_mae', score, 'best', best,
              'seconds', record['seconds'], flush=True)
    checkpoint = torch.load(out / 'best.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model'], strict=True)
    test_metrics = None
    if not args.skip_test:
        test_ds = PestDataset(args.data, 'test', args.box_config, groups=groups)
        write_json(out / 'test_manifest.json', test_ds.manifest)
        rows, test_metrics = evaluate(model, get_loader(test_ds, args), device, args.mode)
        write_json(out / 'test_predictions.json', dict(checkpoint=str(out / 'best.pt'),
            checkpoint_sha256=file_sha256(out / 'best.pt'),
            selected_epoch=checkpoint['epoch'], metrics=test_metrics, rows=rows))
    write_json(out / 'finished.json', dict(status='completed', best_epoch=checkpoint['epoch'],
        best_val_mae=best, test=test_metrics, elapsed_seconds=time.time() - started))
    print('FINISHED', out, 'seconds', time.time() - started, flush=True)


if __name__ == '__main__':
    main()
