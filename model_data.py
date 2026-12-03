"""RP-Den dataset, target generation, detector and density head."""
import hashlib
import json
import math
import random
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn,
)
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import MultiScaleRoIAlign
from torchvision.ops.misc import FrozenBatchNorm2d

cv2.setNumThreads(0)
SPECIES = {0: 'gudu', 1: 'jugudao', 2: 'mixiang', 3: 'shushi',
           4: 'xiuchibiangudao', 5: 'yumixiang', 6: 'huabanpidu'}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def worker_seed(_):
    seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(seed)
    random.seed(seed)


def density_target(points, size=640, stride=4, sigma=4.0):
    """One unit of mass per point, including points near image boundaries."""
    full = np.zeros((size, size), np.float32)
    radius = int(math.ceil(3 * sigma))
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    kernel = np.exp(-(xx * xx + yy * yy) / (2 * sigma * sigma))
    for x, y in points:
        cx, cy = int(round(x)), int(round(y))
        cx, cy = min(max(cx, 0), size - 1), min(max(cy, 0), size - 1)
        x0, x1 = max(0, cx - radius), min(size, cx + radius + 1)
        y0, y1 = max(0, cy - radius), min(size, cy + radius + 1)
        g = kernel[y0 - cy + radius:y1 - cy + radius,
                   x0 - cx + radius:x1 - cx + radius]
        full[y0:y1, x0:x1] += (g / g.sum()).astype(np.float32)
    low = cv2.resize(full, (size // stride, size // stride),
                     interpolation=cv2.INTER_AREA) * stride ** 2
    return torch.from_numpy(low.copy()).unsqueeze(0)


def prepare_image(bgr):
    """Return a letterboxed RGB tensor and its scale and padding offsets."""
    h, w = bgr.shape[:2]
    scale = min(640 / w, 640 / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    left, top = int(round((640 - nw) / 2 - .1)), int(round((640 - nh) / 2 - .1))
    resized = cv2.resize(bgr, (nw, nh))
    canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
    canvas[top:top + nh, left:left + nw] = resized
    image = torch.from_numpy(canvas[:, :, ::-1].copy()).permute(2, 0, 1).float() / 255
    return image, scale, left, top


class PestDataset(torch.utils.data.Dataset):
    def __init__(self, root, split, box_config, augment=False, groups=None):
        self.root, self.split = Path(root), split
        self.images = sorted(p for p in (self.root / 'images' / split).iterdir()
                             if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
        if not self.images:
            raise RuntimeError('Empty image split: ' + split)
        self.box_config = json.loads(Path(box_config).read_text())
        self.augment = augment
        self.groups = groups or {}
        self.points = {}
        self.manifest = []
        for image in self.images:
            label = self.root / 'labels' / split / (image.stem + '.txt')
            raw = label.read_bytes()  # Missing labels are errors, not empty GT.
            points = []
            for line in raw.decode().splitlines():
                cols = line.split()
                if not cols:
                    continue
                if len(cols) < 2:
                    raise ValueError('Invalid point annotation: ' + str(label))
                cid = int(float(cols[2])) if len(cols) >= 3 else None
                points.append((float(cols[0]), float(cols[1]), cid))
            self.points[image.stem] = points
            self.manifest.append(dict(stem=image.stem, n=len(points),
                image_bytes=image.stat().st_size,
                label_sha256=hashlib.sha256(raw).hexdigest()))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        path = self.images[index]
        im = cv2.imread(str(path))
        if im is None:
            raise RuntimeError('Cannot read image: ' + str(path))
        h, w = im.shape[:2]
        points = self.points[path.stem]
        if self.augment and random.random() < 0.5:
            im = np.ascontiguousarray(im[:, ::-1])
            points = [(w - 1 - x, y, cid) for x, y, cid in points]
        image, scale, left, top = prepare_image(im)
        boxes, mapped = [], []
        for x, y, cid in points:
            if not (-1 <= x <= w and -1 <= y <= h):
                raise ValueError('Point outside image: ' + str(path))
            x, y = np.clip(x * scale + left, 0, 639.999), np.clip(y * scale + top, 0, 639.999)
            side = self.box_config['by_class_id'].get(str(cid)) if cid is not None else None
            if side is None:
                side = self.box_config['by_species'].get(path.stem.split('_')[0], 15)
            side = float(side)
            boxes.append([max(0, x - side / 2), max(0, y - side / 2),
                          min(640, x + side / 2), min(640, y + side / 2)])
            mapped.append((x, y))
        target = dict(boxes=torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                      labels=torch.ones(len(boxes), dtype=torch.int64),
                      image_id=torch.tensor(index))
        meta = dict(stem=path.stem, gt=len(points),
                    group=self.groups.get(path.stem, 'prefix:' + path.stem.split('_')[0]))
        return image, target, density_target(mapped), meta


def collate(batch):
    images, targets, density, meta = zip(*batch)
    return list(images), list(targets), torch.stack(density), list(meta)


def build_detector(pretrained=False):
    detector = fasterrcnn_resnet50_fpn(
        weights=FasterRCNN_ResNet50_FPN_Weights.COCO_V1 if pretrained else None,
        weights_backbone=None, trainable_backbone_layers=5,
        min_size=640, max_size=640, box_detections_per_img=1000,
        box_score_thresh=.05, box_nms_thresh=.4,
        rpn_pre_nms_top_n_train=2000, rpn_pre_nms_top_n_test=1000,
        rpn_post_nms_top_n_train=1000, rpn_post_nms_top_n_test=1000,
    )
    # FPN levels P2--P6: small anchors match the stored 8--20 px pseudo boxes.
    detector.rpn.anchor_generator = AnchorGenerator(
        sizes=((8,), (16,), (32,), (64,), (128,)),
        aspect_ratios=((.5, 1., 2.),) * 5)
    detector.roi_heads.box_predictor = FastRCNNPredictor(
        detector.roi_heads.box_predictor.cls_score.in_features, 2)
    # The factory otherwise uses trainable BN when weights=None. Keep the
    # checkpoint-loading architecture identical to the pretrained detector.
    def freeze_bn(module):
        for name, child in list(module.named_children()):
            if isinstance(child, nn.BatchNorm2d):
                replacement = FrozenBatchNorm2d(child.num_features, eps=child.eps)
                replacement.load_state_dict(child.state_dict())
                setattr(module, name, replacement)
            else:
                freeze_bn(child)
    freeze_bn(detector)
    return detector


class AxisMix(nn.Module):
    def __init__(self, channels=128):
        super().__init__()
        self.h = nn.Conv2d(channels, channels, (1, 9), padding=(0, 4), groups=channels)
        self.v = nn.Conv2d(channels, channels, (9, 1), padding=(4, 0), groups=channels)
        self.pick = nn.Conv2d(2, 1, 1)
        self.out = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.pick.weight)
        nn.init.zeros_(self.pick.bias)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        h, v = self.h(x), self.v(x)
        a = self.pick(torch.cat((h.mean(1, keepdim=True), v.mean(1, keepdim=True)), 1)).sigmoid()
        return x * (1 + self.out(a * h + (1 - a) * v).tanh())


def raster_context(values, boxes, height, width, image_size=640):
    """Average proposal descriptors at each covered feature cell."""
    channels = values.shape[1]
    if not len(boxes):
        return values.new_zeros(channels, height, width)
    xy0 = torch.floor(boxes[:, :2] * (width / image_size)).long()
    xy1 = torch.ceil(boxes[:, 2:] * (width / image_size)).long()
    x0, y0 = xy0[:, 0].clamp(0, width - 1), xy0[:, 1].clamp(0, height - 1)
    x1 = torch.maximum(xy1[:, 0].clamp(1, width), x0 + 1)
    y1 = torch.maximum(xy1[:, 1].clamp(1, height), y0 + 1)
    indices = torch.cat((y0 * (width + 1) + x0, y1 * (width + 1) + x0,
                         y0 * (width + 1) + x1, y1 * (width + 1) + x1))
    v = torch.cat((values, values.new_ones(len(values), 1)), 1).T
    updates = torch.cat((v, -v, -v, v), 1)
    delta = values.new_zeros(channels + 1, (height + 1) * (width + 1))
    delta.scatter_add_(1, indices.unsqueeze(0).expand(channels + 1, -1), updates)
    out = delta.view(channels + 1, height + 1, width + 1).cumsum(1).cumsum(2)
    out = out[:, :height, :width]
    return out[:-1] / out[-1:].clamp_min(1)


class DensityHead(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        self.p2 = nn.Conv2d(256, 128, 1)
        self.p3 = nn.Conv2d(256, 128, 1)
        self.mix2, self.mix3 = AxisMix(), AxisMix()
        self.fuse = nn.Sequential(nn.Conv2d(256, 128, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(128, 128, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(128, 1, 1))
        for module in [self.p2, self.p3, self.fuse[0], self.fuse[2], self.fuse[4]]:
            nn.init.normal_(module.weight, std=.01)
            nn.init.zeros_(module.bias)
        nn.init.constant_(self.fuse[4].bias, -6.)
        if variant == 'roi':
            self.pool = MultiScaleRoIAlign(['0', '1', '2', '3'], output_size=7, sampling_ratio=2)
            self.roi_project = nn.Sequential(nn.Linear(256, 128), nn.SiLU())
            self.roi_scale = nn.Parameter(torch.zeros(()))

    def forward(self, features, proposals):
        a, b = self.mix2(self.p2(features['0'])), self.mix3(self.p3(features['1']))
        if self.variant == 'roi':
            # RPN proposals are detached by torchvision. No GT-derived RoIs are used.
            chosen = [boxes[:128] for boxes in proposals]
            roi = self.pool(features, chosen, [(640, 640)] * len(chosen)).mean((2, 3))
            vectors = self.roi_project(roi)
            offset, contexts = 0, []
            for boxes in chosen:
                n = len(boxes)
                contexts.append(raster_context(vectors[offset:offset + n], boxes,
                                                a.shape[-2], a.shape[-1]))
                offset += n
            a = a + self.roi_scale.tanh() * torch.stack(contexts)
        b = F.interpolate(b, a.shape[-2:], mode='bilinear', align_corners=False)
        return F.softplus(self.fuse(torch.cat((a, b), 1)))


class DetectorDensity(nn.Module):
    def __init__(self, detector, variant):
        super().__init__()
        self.detector = detector
        self.density = DensityHead(variant)

    def forward(self, images, targets=None):
        images, targets = self.detector.transform(images, targets)
        features = self.detector.backbone(images.tensors)
        if isinstance(features, torch.Tensor):
            features = OrderedDict([('0', features)])
        proposals, rpn_losses = self.detector.rpn(images, features, targets)
        detections, roi_losses = self.detector.roi_heads(features, proposals, images.image_sizes, targets)
        density = self.density(features, proposals)
        return {**rpn_losses, **roi_losses}, density, detections


def density_loss(prediction, target):
    if prediction.shape != target.shape:
        raise ValueError('Density grid mismatch: %r vs %r' % (prediction.shape, target.shape))
    map_loss = (prediction - target).square().flatten(1).sum(1).mean()
    count_loss = (prediction.flatten(1).sum(1) - target.flatten(1).sum(1)).abs().mean()
    return map_loss + .1 * count_loss, map_loss, count_loss
