from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import EfficientNet_B0_Weights

from configs.config import Config


def build_model(cfg: Config) -> nn.Module:
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1
    model = models.efficientnet_b0(weights=weights)

    # Freeze entire backbone for phase 1
    for param in model.features.parameters():
        param.requires_grad = False

    # Replace the classifier head
    in_features = model.classifier[1].in_features  # 1280 for B0
    model.classifier = nn.Sequential(
        nn.Dropout(p=cfg.dropout1),
        nn.Linear(in_features, cfg.hidden_dim),
        nn.ReLU(inplace=True),
        nn.BatchNorm1d(cfg.hidden_dim),
        nn.Dropout(p=cfg.dropout2),
        nn.Linear(cfg.hidden_dim, cfg.num_classes),
    )

    return model


def unfreeze_top_blocks(model: nn.Module, num_blocks: int = 2):
    """Unfreeze the last `num_blocks` MBConv blocks of the EfficientNet backbone."""
    feature_blocks = list(model.features.children())
    blocks_to_unfreeze = feature_blocks[-num_blocks:]
    for block in blocks_to_unfreeze:
        for param in block.parameters():
            param.requires_grad = True


def load_checkpoint(model: nn.Module, path: str, device: torch.device) -> nn.Module:
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model
