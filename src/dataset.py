from pathlib import Path
from typing import Tuple, List

import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import train_test_split

from configs.config import Config


class SolarPanelDataset(Dataset):
    def __init__(self, image_paths: List[Path], labels: List[int], transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]


def get_transforms(split: str, img_size: int = 224):
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    if split == "train":
        return transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
            transforms.RandomGrayscale(p=0.05),
            transforms.GaussianBlur(kernel_size=3),
            transforms.RandomRotation(degrees=15),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    else:
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])


def load_all_samples(data_dir: str, class_names: List[str]) -> Tuple[List[Path], List[int]]:
    data_path = Path(data_dir)
    all_paths, all_labels = [], []

    for label_idx, class_name in enumerate(class_names):
        class_dir = data_path / class_name
        if not class_dir.exists():
            raise FileNotFoundError(
                f"Class folder not found: {class_dir}\n"
                f"Run `python download_data.py` first."
            )
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
            for img_path in class_dir.glob(ext):
                all_paths.append(img_path)
                all_labels.append(label_idx)

    return all_paths, all_labels


def compute_class_weights(labels: List[int], num_classes: int) -> torch.Tensor:
    counts = torch.zeros(num_classes)
    for lbl in labels:
        counts[lbl] += 1
    total = counts.sum()
    weights = total / (num_classes * counts)
    return weights


def build_dataloaders(cfg: Config) -> Tuple[DataLoader, DataLoader, DataLoader, torch.Tensor]:
    all_paths, all_labels = load_all_samples(cfg.data_dir, cfg.class_names)

    # Stratified 70/15/15 split
    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        all_paths, all_labels,
        test_size=(1.0 - cfg.train_ratio),
        stratify=all_labels,
        random_state=cfg.seed,
    )
    relative_val = cfg.val_ratio / (cfg.val_ratio + cfg.test_ratio)
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths, temp_labels,
        test_size=(1.0 - relative_val),
        stratify=temp_labels,
        random_state=cfg.seed,
    )

    print(f"  Train : {len(train_paths)} images")
    print(f"  Val   : {len(val_paths)} images")
    print(f"  Test  : {len(test_paths)} images")

    class_weights = compute_class_weights(train_labels, cfg.num_classes)

    train_ds = SolarPanelDataset(train_paths, train_labels, get_transforms("train", cfg.img_size))
    val_ds   = SolarPanelDataset(val_paths,   val_labels,   get_transforms("val",   cfg.img_size))
    test_ds  = SolarPanelDataset(test_paths,  test_labels,  get_transforms("test",  cfg.img_size))

    pin = torch.cuda.is_available()  # only useful for CUDA

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=cfg.num_workers, pin_memory=pin, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=cfg.batch_size, shuffle=False,
                              num_workers=cfg.num_workers, pin_memory=pin)
    test_loader  = DataLoader(test_ds,  batch_size=cfg.batch_size, shuffle=False,
                              num_workers=cfg.num_workers, pin_memory=pin)

    return train_loader, val_loader, test_loader, class_weights
