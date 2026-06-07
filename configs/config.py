from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    # Paths
    data_dir: str = "data/solar_panels"
    output_dir: str = "outputs"
    model_save_path: str = "outputs/models/best_model.pth"
    log_path: str = "outputs/logs/training_log.csv"
    plots_dir: str = "outputs/plots"

    # Dataset
    img_size: int = 224
    batch_size: int = 32
    num_workers: int = 4
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    seed: int = 42

    # Model
    backbone: str = "efficientnet_b0"
    num_classes: int = 2
    dropout1: float = 0.4
    hidden_dim: int = 256
    dropout2: float = 0.3

    # Training phases
    phase1_epochs: int = 10   # frozen backbone
    phase2_epochs: int = 20   # partial unfreeze
    max_epochs: int = 30

    # Optimiser
    phase1_lr: float = 1e-3
    phase2_lr: float = 1e-4
    weight_decay: float = 1e-4

    # LR scheduler (cosine annealing for phase 2)
    eta_min: float = 1e-6

    # Early stopping
    patience: int = 7

    # Class names (index order matches folder sort)
    class_names: list = field(default_factory=lambda: ["Clean", "Dusty"])


def get_config() -> Config:
    return Config()
