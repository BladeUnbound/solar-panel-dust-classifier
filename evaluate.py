"""
Evaluate the trained model on the test set and generate plots.

Usage:
    python evaluate.py [--model PATH]
"""

import argparse
import csv
from pathlib import Path

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score,
)

from configs.config import get_config
from src.dataset import build_dataloaders
from src.model import build_model, load_checkpoint
from src.utils import set_seed, get_device


def parse_args():
    cfg = get_config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=cfg.model_save_path)
    return parser.parse_args()


def collect_predictions(model, loader, device):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            logits = model(imgs)
            probs = torch.softmax(logits, dim=1)
            preds = probs.argmax(dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.tolist())
            all_probs.extend(probs.cpu().tolist())
    return all_labels, all_preds, all_probs


def plot_confusion_matrix(y_true, y_pred, class_names, save_path):
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(6, 5))
    labels = [[f"{cm[i,j]}\n({cm_norm[i,j]:.1%})" for j in range(len(class_names))]
              for i in range(len(class_names))]
    sns.heatmap(
        cm_norm, annot=labels, fmt="", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        ax=ax, cbar=True, linewidths=0.5,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix (normalised)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved confusion matrix → {save_path}")


def plot_training_curves(log_path: str, save_path: str):
    if not Path(log_path).exists():
        print(f"Training log not found at {log_path}, skipping curves plot.")
        return

    epochs, tr_loss, vl_loss, tr_acc, vl_acc = [], [], [], [], []
    with open(log_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            epochs.append(int(row.get("epoch", len(epochs) + 1)))
            tr_loss.append(float(row["train_loss"]))
            vl_loss.append(float(row["val_loss"]))
            tr_acc.append(float(row["train_acc"]))
            vl_acc.append(float(row["val_acc"]))

    # If no epoch column, use index
    if not epochs:
        return
    x = list(range(1, len(tr_loss) + 1))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(x, tr_loss, label="Train", marker="o", markersize=3)
    ax1.plot(x, vl_loss, label="Val",   marker="o", markersize=3)
    ax1.set_title("Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(x, [a * 100 for a in tr_acc], label="Train", marker="o", markersize=3)
    ax2.plot(x, [a * 100 for a in vl_acc], label="Val",   marker="o", markersize=3)
    ax2.set_title("Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.suptitle("Training Curves — Solar Panel Dust Classifier", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved training curves → {save_path}")


def main():
    args = parse_args()
    cfg = get_config()

    set_seed(cfg.seed)
    device = get_device()
    print(f"Device: {device}")

    print("Loading dataset (test split) ...")
    _, _, test_loader, _ = build_dataloaders(cfg)

    print(f"Loading model from {args.model} ...")
    model = build_model(cfg)
    model = load_checkpoint(model, args.model, device)
    model = model.to(device)

    print("Running inference on test set ...")
    y_true, y_pred, y_probs = collect_predictions(model, test_loader, device)

    print("\n" + "=" * 50)
    print("TEST SET RESULTS")
    print("=" * 50)
    print(classification_report(y_true, y_pred, target_names=cfg.class_names, digits=4))

    acc = accuracy_score(y_true, y_pred)
    f1  = f1_score(y_true, y_pred, average="macro")
    print(f"Overall accuracy : {acc:.4f} ({acc*100:.2f}%)")
    print(f"Macro F1         : {f1:.4f}")

    Path(cfg.plots_dir).mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(
        y_true, y_pred, cfg.class_names,
        save_path=f"{cfg.plots_dir}/confusion_matrix.png",
    )
    plot_training_curves(
        log_path=cfg.log_path,
        save_path=f"{cfg.plots_dir}/training_curves.png",
    )


if __name__ == "__main__":
    main()
