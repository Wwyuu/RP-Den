# RP-Den

RP-Den counts stored-grain insects in trap-camera images. A Faster R-CNN detector can locate a cluster along the trap wall even when it misses individual insects. RP-Den uses those regions to guide a density head, so a cluster can contribute more than one insect to the estimated count.

The detector and density head share a ResNet-50 feature pyramid. The density head takes up to 128 post-NMS proposals, extracts appearance from P2–P5 with RoIAlign, and writes each descriptor back to its footprint on P2. Overlapping descriptors are averaged. A learned residual scale injects this context into P2. The decoder combines P2 and P3 after AxisMix and estimates count per cell on a 160 × 160 grid. The optional spatial gate blends this map with a unit-mass map of the final detections. Summing the blended map gives the full RP-Den count.

## Installation

Use Python 3.10 or 3.11. The paper used PyTorch 2.1.2 and torchvision 0.16.2. For GPU training, install the matching PyTorch and torchvision wheels for your CUDA runtime.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Data

Point the training scripts to a dataset with the following layout. For each image, supply a UTF-8 text file with the same stem. Each line contains the center of one insect as `x y` in **original image pixels**, optionally followed by a numeric species ID. Use an empty text file for an image with zero insects.

```text
data/
  images/{train,val,test}/
  labels/{train,val,test}/
```

The loader letterboxes each image to 640 × 640 and maps the points into the same coordinates. The target density preserves one unit of mass per point, including near the image boundary. The detector uses point-centered pseudo-boxes whose side lengths are defined in [configs/pseudo_box_sides.json](configs/pseudo_box_sides.json). For labels with a known species ID the loader uses that ID. Otherwise it uses the image stem prefix before the first underscore, with a 15-pixel fallback for unrecognized prefixes.

For per-species or count-stratified evaluation, pass `--groups path/to/groups.json` to the training and gate commands. This JSON object maps image stems to group names, for example `{"image_001": "Mixed", "image_002": "gudu"}`. Supply the dataset's image-level grouping for mixed-species frames. Without a mapping the loader groups images by filename prefix. Training images, annotations and trained weights are supplied separately by the user.

## Train RP-Den

Run the stages in order. The commands below use seed 42. For the paper protocol, repeat each stage with seeds 43 and 44 and use a separate output directory per seed. Fresh detector training loads the official torchvision COCO initialization, which is downloaded on first use.

```bash
# Train the detector on point-derived pseudo-boxes for 30 epochs.
python train.py --mode detector --seed 42 --data data --out runs/detector_42

# Train the proposal-guided density head for 25 epochs.
python train.py --mode density --variant roi --seed 42 --data data \
  --init runs/detector_42/best.pt --out runs/roi_42

# Fit the spatial gate for 12 epochs using the frozen detector and density head.
python spatial_gate.py --data data --density runs/roi_42/best.pt --out runs/gate_roi_42
```

Density training freezes the detector for the first three epochs and then fine-tunes the detector and density head jointly. Each stage selects `best.pt` by validation count MAE and writes per-image test results to `test_predictions.json`. The gate stores the identity of its density checkpoint. Use distinct output directories for separate runs.

## Count insects in an image

```bash
python infer.py --image frame.jpg --density runs/roi_42/best.pt \
  --gate runs/gate_roi_42/best.pt
```

The JSON output includes `box_count`, `density_count` and `fused_count`. Use `fused_count` for full RP-Den. Omit `--gate` to evaluate density integration alone. Density and fused counts are continuous estimates. Use trusted training checkpoints with this loader.

## Reproduce the ablations

Use the **same seed and detector checkpoint** for paired runs. The global head is trained with `--mode density --variant global`. The standard proposal-guided head uses `--variant roi`. Evaluate either head with density integration or train its own gate. For the following controls, add `--ablation` during density training.

| Density variant | Ablation | Change |
| --- | --- | --- |
| `global` | `no_p2` | Remove the direct P2 feature and retain P3. |
| `roi` | `roi_no_p2` | Remove the direct P2 feature and retain proposal write-back. |
| `global` / `roi` | `no_axismix` / `roi_no_axismix` | Bypass AxisMix on both scales. |
| `roi` | `geometry` | Replace every pooled RoI feature with ones before projection. |
| `roi` | `shuffle` | Reassign appearance descriptors among proposals in the same image. |
| `roi` | `grid` | Move proposals of matched sizes to a regular grid for sampling and write-back. |

```bash
python train.py --mode density --variant roi --ablation shuffle --seed 42 \
  --data data --init runs/detector_42/best.pt --out runs/shuffle_42
```

## Evaluate repeated runs

```bash
python metrics.py --key count_fused runs/gate_roi_42/test_predictions.json \
  runs/gate_roi_43/test_predictions.json runs/gate_roi_44/test_predictions.json
```

Use `count_box` for detector outputs and `count_den` for density-only outputs. The script computes MAE and RMSE per run on unrounded counts and reports the mean and sample SD over seeds. It reports overall results, results by image group, and low/high count strata. The low stratum includes images at or below their group's median annotated count. Each evaluation file must describe the same images and ground truth.

| Configuration | MAE (insects/image) | RMSE (insects/image) |
| --- | ---: | ---: |
| Two-stage global density head | 1.969 ± 0.075 | 3.385 ± 0.129 |
| Proposal-guided density head | 1.910 ± 0.053 | 3.209 ± 0.108 |
| Full RP-Den with spatial gating | 1.903 ± 0.059 | 3.220 ± 0.089 |

These manuscript results cover 281 test images and three seeds.
