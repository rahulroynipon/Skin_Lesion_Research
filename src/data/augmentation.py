"""Step 6: Dynamic Data Augmentation & PyTorch Dataset for Skin Lesion Images.

Applies stochastic transformations (rotation, horizontal/vertical flips,
brightness/contrast/saturation jitter) ONLY to training images dynamically at
load time. Validation, internal test, and external test sets remain untouched
and use deterministic ImageNet normalization only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from src.data.preprocessing import IMAGENET_MEAN, IMAGENET_STD, TARGET_SIZE


def get_train_transforms() -> transforms.Compose:
    """Return dynamic augmentation pipeline for training images only."""
    return transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=180),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_eval_transforms() -> transforms.Compose:
    """Return deterministic transform pipeline for validation and test images."""
    return transforms.Compose([
        transforms.Resize(TARGET_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class SkinLesionDataset(Dataset):
    """PyTorch Dataset backed by a split CSV with dynamic transform support."""

    def __init__(
        self,
        csv_path: Path,
        project_root: Path,
        is_train: bool = False,
        transform: Callable | None = None,
    ) -> None:
        self.df = pd.read_csv(csv_path).reset_index(drop=True)
        self.project_root = Path(project_root)
        self.is_train = is_train
        self.transform = transform if transform is not None else (
            get_train_transforms() if is_train else get_eval_transforms()
        )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        img_path = self.project_root / str(row["processed_image_path"])
        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
            tensor = self.transform(rgb)
        label_idx = int(row["label_idx"])
        return tensor, label_idx
