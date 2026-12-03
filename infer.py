"""Count insects in one RGB image using a trained RP-Den density head and optional gate."""
import argparse
import json
from pathlib import Path

import cv2
import torch

from model_data import DetectorDensity, build_detector, prepare_image
from spatial_gate import Gate, box_mass

from train import file_sha256


def load_models(density_path, gate_path, device):
    # Archived training checkpoints include configuration objects as well as tensors.
    state = torch.load(density_path, map_location="cpu", weights_only=False)
    config = state["config"]
    variant = config.get("variant")
    if config.get("mode") != "density" or variant not in ("roi", "global"):
        raise ValueError("Expected a density-stage checkpoint trained with the roi or global head.")
    arm = config.get("ablation") or config.get("ablation_arm")
    detector = build_detector(pretrained=False)
    if arm:
        from ablations import build_ablation
        model = build_ablation(detector, arm)
    else:
        model = DetectorDensity(detector, variant)
    model.load_state_dict(state["model"])
    model.to(device).eval()
    if gate_path is None:
        return model, None
    if arm:
        raise ValueError("The output gate is trained on the standard roi or global density head.")
    gate_state = torch.load(gate_path, map_location="cpu", weights_only=False)
    gate_config = gate_state["config"]
    if gate_config.get("seed") != config["seed"] or gate_config.get("variant") != variant:
        raise ValueError("Gate and density checkpoints have different variants or seeds.")
    if gate_config.get("density_sha256") != file_sha256(density_path):
        raise ValueError("Supply the exact density checkpoint used to train this gate.")
    gate = Gate()
    gate.load_state_dict(gate_state["model"])
    return model, gate.to(device).eval()


@torch.inference_mode()
def predict(model, gate, image):
    _, density, detections = model([image])
    detection = detections[0]
    result = {
        "box_count": int((detection["scores"] >= 0.30).sum().item()),
        "density_count": density.sum().item(),
    }
    if gate is not None:
        box = torch.from_numpy(box_mass(detection)).to(image.device)
        inputs = torch.cat((density, box[None, None]), dim=1)
        # Reproduce the float16 map cache used during gate training and evaluation.
        fused, _ = gate(inputs.half().float())
        result["fused_count"] = fused.sum().item()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="RGB camera image")
    parser.add_argument("--density", type=Path, required=True, help="Trusted density checkpoint")
    parser.add_argument("--gate", type=Path, help="Matching trusted spatial gate checkpoint")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        help="PyTorch device such as cpu, cuda, or cuda:1")
    args = parser.parse_args()
    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image is None:
        parser.error(f"Could not read image: {args.image}")
    device = torch.device(args.device)
    tensor, _, _, _ = prepare_image(image)
    model, gate = load_models(args.density, args.gate, device)
    print(json.dumps(predict(model, gate, tensor.to(device)), indent=2))


if __name__ == "__main__":
    main()
