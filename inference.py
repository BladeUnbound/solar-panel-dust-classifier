"""
Classify a single solar panel image as Clean or Dusty.

Usage:
    python inference.py --image path/to/panel.jpg
    python inference.py --image path/to/panel.jpg --model outputs/models/best_model.pth
"""

import argparse
from pathlib import Path

import torch
from PIL import Image

from configs.config import get_config
from src.dataset import get_transforms
from src.model import build_model, load_checkpoint
from src.utils import get_device


def parse_args():
    cfg = get_config()
    parser = argparse.ArgumentParser(description="Classify a solar panel image")
    parser.add_argument("--image", required=True, help="Path to the input image")
    parser.add_argument("--model", default=cfg.model_save_path, help="Path to model checkpoint")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = get_config()

    img_path = Path(args.image)
    if not img_path.exists():
        print(f"ERROR: Image not found: {img_path}")
        raise SystemExit(1)

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"ERROR: Model checkpoint not found: {model_path}")
        print("Run `python train.py` first.")
        raise SystemExit(1)

    device = get_device()

    model = build_model(cfg)
    model = load_checkpoint(model, str(model_path), device)
    model = model.to(device)
    model.eval()

    transform = get_transforms("test", cfg.img_size)
    img = Image.open(img_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)  # (1, C, H, W)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]

    pred_idx = probs.argmax().item()
    pred_label = cfg.class_names[pred_idx]
    confidence = probs[pred_idx].item() * 100

    print(f"\nImage      : {img_path.name}")
    print(f"Prediction : {pred_label}")
    print(f"Confidence : {confidence:.1f}%")
    print()
    for i, name in enumerate(cfg.class_names):
        bar = "#" * int(probs[i].item() * 30)
        print(f"  {name:6s}  {probs[i].item()*100:5.1f}%  [{bar:<30}]")


if __name__ == "__main__":
    main()
