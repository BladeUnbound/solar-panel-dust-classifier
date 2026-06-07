"""
Train the solar panel dust classifier.

Usage:
    python train.py [--seed SEED] [--batch-size N] [--phase1-epochs N] [--phase2-epochs N]
"""

import argparse
import sys

from configs.config import get_config
from src.dataset import build_dataloaders
from src.model import build_model
from src.trainer import Trainer
from src.utils import set_seed, get_device, ensure_dirs


def parse_args():
    cfg = get_config()
    parser = argparse.ArgumentParser(description="Train solar panel dust classifier")
    parser.add_argument("--seed", type=int, default=cfg.seed)
    parser.add_argument("--batch-size", type=int, default=cfg.batch_size)
    parser.add_argument("--phase1-epochs", type=int, default=cfg.phase1_epochs)
    parser.add_argument("--phase2-epochs", type=int, default=cfg.phase2_epochs)
    parser.add_argument("--phase1-lr", type=float, default=cfg.phase1_lr)
    parser.add_argument("--phase2-lr", type=float, default=cfg.phase2_lr)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = get_config()
    cfg.seed = args.seed
    cfg.batch_size = args.batch_size
    cfg.phase1_epochs = args.phase1_epochs
    cfg.phase2_epochs = args.phase2_epochs
    cfg.max_epochs = args.phase1_epochs + args.phase2_epochs
    cfg.phase1_lr = args.phase1_lr
    cfg.phase2_lr = args.phase2_lr

    set_seed(cfg.seed)
    device = get_device()
    ensure_dirs(cfg.output_dir, "outputs/models", "outputs/logs", "outputs/plots")

    print(f"Device : {device}")
    print(f"Config : seed={cfg.seed}, batch={cfg.batch_size}, "
          f"phase1={cfg.phase1_epochs}ep@{cfg.phase1_lr}, "
          f"phase2={cfg.phase2_epochs}ep@{cfg.phase2_lr}")

    print("\nLoading dataset ...")
    train_loader, val_loader, test_loader, class_weights = build_dataloaders(cfg)
    print(f"Class weights: Clean={class_weights[0]:.3f}, Dusty={class_weights[1]:.3f}")

    print("\nBuilding model ...")
    model = build_model(cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {total:,} total, {trainable:,} trainable")

    trainer = Trainer(model, train_loader, val_loader, cfg, class_weights, device)
    trainer.fit()

    print(f"\nTraining complete. Best model saved to: {cfg.model_save_path}")
    print("Run `python evaluate.py` to see test-set metrics and plots.")


if __name__ == "__main__":
    main()
