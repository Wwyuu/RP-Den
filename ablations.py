"""Density-head structure and proposal-feature controls from the RP-Den experiments."""
import torch

from model_data import DetectorDensity


ABLATION_VARIANTS = {
    "roi": "roi",
    "geometry": "roi",
    "shuffle": "roi",
    "grid": "roi",
    "no_p2": "global",
    "no_axismix": "global",
    "roi_no_p2": "roi",
    "roi_no_axismix": "roi",
}


def intervene_on_pool(arm):
    def hook(module, inputs, pooled):
        # Keep boxes, overlap handling, projection and parameter initialization intact.
        if arm == 'geometry':
            return torch.ones_like(pooled)
        proposals = inputs[1]
        chunks = []
        offset = 0
        for boxes in proposals:
            n = len(boxes)
            chunk = pooled[offset:offset + n]
            if n >= 2:
                centers = (boxes[:, :2] + boxes[:, 2:]) / 2
                # Stable sort by y, then x within a row, then original RPN ranking.
                by_x = torch.argsort(centers[:, 0], stable=True)
                order = by_x[torch.argsort(centers[by_x, 1], stable=True)]
                source = torch.empty_like(order)
                source[order] = torch.roll(order, shifts=n // 2)
                chunk = chunk[source]
            chunks.append(chunk)
            offset += n
        return torch.cat(chunks, dim=0)

    return hook


def content_bounds(image):
    """Return exclusive xyxy limits after trimming the constant letterbox borders."""
    with torch.no_grad():
        h, w = image.shape[-2:]
        occupied = (image != image.new_tensor(114 / 255)).any(dim=0)
        xs = torch.arange(w, device=image.device)
        ys = torch.arange(h, device=image.device)
        columns, rows = occupied.any(dim=0), occupied.any(dim=1)
        bounds = torch.stack((torch.where(columns, xs, w).amin(), torch.where(rows, ys, h).amin(),
                              torch.where(columns, xs + 1, 0).amax(), torch.where(rows, ys + 1, 0).amax()))
        return torch.where(bounds[2] > 0, bounds, bounds.new_tensor([0, 0, w, h]))


def grid_boxes(boxes, bounds):
    """Place the original proposal sizes on a grid inside the image content."""
    bounds = bounds.to(boxes)
    extent = bounds[2:] - bounds[:2]
    boxes = boxes[:128]
    sizes = torch.minimum((boxes[:, 2:] - boxes[:, :2]).clamp(min=0), extent)
    # Sort shapes without their detection rank or original coordinates.
    by_height = torch.argsort(sizes[:, 1], stable=True)
    by_size = by_height[torch.argsort(sizes[by_height, 0], stable=True)]
    sizes = sizes[by_size]
    # 53 is coprime to 128: every grid cell is visited once for a full proposal set.
    cells = (53 * torch.arange(len(boxes), device=boxes.device)) % 128
    unit_centers = torch.stack(((cells % 16 + .5) / 16, (cells // 16 + .5) / 8), 1)
    centers = bounds[:2] + unit_centers * extent
    corners = torch.minimum(torch.maximum(centers - sizes / 2, bounds[:2]), bounds[2:] - sizes)
    return torch.cat((corners, corners + sizes), 1).to(boxes)


def build_ablation(detector, arm):
    """Attach the density-head controls used during training and inference."""
    model = DetectorDensity(detector, ABLATION_VARIANTS[arm])
    if arm in ('no_p2', 'roi_no_p2'):
        model.density.mix2.register_forward_hook(lambda module, inputs, output: torch.zeros_like(output))
    elif arm in ('no_axismix', 'roi_no_axismix'):
        for layer in (model.density.mix2, model.density.mix3):
            layer.register_forward_hook(lambda module, inputs, output: inputs[0])
    elif arm == 'grid':
        bounds = []

        def observe_images(module, inputs):
            # Forward input arrives before detector normalization; fill color is exactly 114/255.
            bounds[:] = [content_bounds(image) for image in inputs[0]]

        def replace_centers(module, inputs):
            features, proposals = inputs
            if len(bounds) != len(proposals):
                raise RuntimeError('Input image and proposal batch sizes differ')
            return features, [grid_boxes(boxes, rect) for boxes, rect in zip(proposals, bounds)]
        # Modify only density-head inputs; RPN/box losses still use real proposals.
        model.register_forward_pre_hook(observe_images)
        model.density.register_forward_pre_hook(replace_centers)
    elif arm in ('geometry', 'shuffle'):
        model.density.pool.register_forward_hook(intervene_on_pool(arm))
    return model
