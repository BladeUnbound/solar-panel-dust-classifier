from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from configs.config import Config
from src.model import unfreeze_top_blocks
from src.utils import save_training_log


class EarlyStopping:
    def __init__(self, patience: int, save_path: str):
        self.patience = patience
        self.save_path = save_path
        self.best_loss = float("inf")
        self.counter = 0
        self.stopped = False

    def step(self, val_loss: float, model: nn.Module) -> bool:
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.counter = 0
            Path(self.save_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), self.save_path)
            return False  # keep going
        self.counter += 1
        if self.counter >= self.patience:
            self.stopped = True
            return True  # stop
        return False


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        cfg: Config,
        class_weights: torch.Tensor,
        device: torch.device,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = cfg
        self.device = device
        self.criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
        self.early_stopping = EarlyStopping(cfg.patience, cfg.model_save_path)
        self.history: Dict[str, List[float]] = {
            "train_loss": [], "train_acc": [],
            "val_loss": [], "val_acc": [], "lr": [],
        }

    def _make_optimizer(self, lr: float) -> torch.optim.Optimizer:
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        return torch.optim.AdamW(trainable, lr=lr, weight_decay=self.cfg.weight_decay)

    def _run_epoch(self, loader: DataLoader, train: bool):
        self.model.train(train)
        total_loss, correct, total = 0.0, 0, 0

        ctx = torch.enable_grad() if train else torch.no_grad()
        with ctx:
            for imgs, labels in loader:
                imgs, labels = imgs.to(self.device), labels.to(self.device)
                if train:
                    self.optimizer.zero_grad()
                logits = self.model(imgs)
                loss = self.criterion(logits, labels)
                if train:
                    loss.backward()
                    self.optimizer.step()
                total_loss += loss.item() * imgs.size(0)
                correct += (logits.argmax(1) == labels).sum().item()
                total += imgs.size(0)

        return total_loss / total, correct / total

    def fit(self):
        cfg = self.cfg
        print("\n=== Phase 1: Training classifier head (backbone frozen) ===")
        self.optimizer = self._make_optimizer(cfg.phase1_lr)

        for epoch in range(1, cfg.phase1_epochs + 1):
            tr_loss, tr_acc = self._run_epoch(self.train_loader, train=True)
            vl_loss, vl_acc = self._run_epoch(self.val_loader, train=False)
            lr_now = self.optimizer.param_groups[0]["lr"]
            self._log(epoch, tr_loss, tr_acc, vl_loss, vl_acc, lr_now)
            # Track best checkpoint during phase 1 but don't early stop
            self.early_stopping.step(vl_loss, self.model)

        print("\n=== Phase 2: Fine-tuning top backbone blocks ===")
        unfreeze_top_blocks(self.model, num_blocks=2)
        self.optimizer = self._make_optimizer(cfg.phase2_lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=cfg.phase2_epochs, eta_min=cfg.eta_min
        )
        self.early_stopping.counter = 0  # reset patience for phase 2

        for epoch in range(cfg.phase1_epochs + 1, cfg.max_epochs + 1):
            tr_loss, tr_acc = self._run_epoch(self.train_loader, train=True)
            vl_loss, vl_acc = self._run_epoch(self.val_loader, train=False)
            scheduler.step()
            lr_now = self.optimizer.param_groups[0]["lr"]
            self._log(epoch, tr_loss, tr_acc, vl_loss, vl_acc, lr_now)
            if self.early_stopping.step(vl_loss, self.model):
                print(f"  Early stopping at epoch {epoch}")
                break

        save_training_log(self.history, cfg.log_path)
        return self.history

    def _log(self, epoch, tr_loss, tr_acc, vl_loss, vl_acc, lr):
        self.history["train_loss"].append(tr_loss)
        self.history["train_acc"].append(tr_acc)
        self.history["val_loss"].append(vl_loss)
        self.history["val_acc"].append(vl_acc)
        self.history["lr"].append(lr)
        print(
            f"  Epoch {epoch:3d} | "
            f"train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
            f"val loss {vl_loss:.4f} acc {vl_acc:.4f} | "
            f"lr {lr:.2e}"
        )
