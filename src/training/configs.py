"""Reproducible experiment configurations and DataLoader factory for Steps 6 & 7."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.augmentation import SkinLesionDataset
from src.training.imbalance import (
    VALID_STRATEGIES,
    analyze_training_imbalance,
    build_criterion,
    build_weighted_sampler,
)


@dataclass(frozen=True)
class ExperimentConfig:
    """Reproducible configuration for a single model + imbalance experiment."""

    model_name: str  # "efficientnet_b0" or "resnet50"
    strategy: str    # one of VALID_STRATEGIES
    seed: int = 42
    batch_size: int = 32
    num_workers: int = 0
    num_classes: int = 7
    focal_gamma: float = 2.0

    def __post_init__(self) -> None:
        if self.strategy not in VALID_STRATEGIES:
            raise ValueError(f"Invalid strategy: {self.strategy}")


def set_global_seed(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_experiment_components(config: ExperimentConfig, project_root: Path) -> dict:
    """Build DataLoaders (train/val/test/external) and loss criterion without leakage."""
    set_global_seed(config.seed)
    splits_dir = project_root / "datasets" / "splits"

    train_csv = splits_dir / "ham10000_train.csv"
    val_csv = splits_dir / "ham10000_validation.csv"
    test_csv = splits_dir / "ham10000_test.csv"
    ext_csv = splits_dir / "bcn20000_external_test.csv"

    train_ds = SkinLesionDataset(train_csv, project_root=project_root, is_train=True)
    val_ds = SkinLesionDataset(val_csv, project_root=project_root, is_train=False)
    test_ds = SkinLesionDataset(test_csv, project_root=project_root, is_train=False)
    ext_ds = SkinLesionDataset(ext_csv, project_root=project_root, is_train=False)

    imbalance_stats = analyze_training_imbalance(train_csv)
    class_weights = torch.tensor(imbalance_stats["balanced_weights_tensor"], dtype=torch.float32)

    if config.strategy == "weighted_random_sampling":
        sampler = build_weighted_sampler(pd.read_csv(train_csv))
        train_loader = DataLoader(
            train_ds,
            batch_size=config.batch_size,
            sampler=sampler,
            num_workers=config.num_workers,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
        )

    val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False, num_workers=config.num_workers)
    test_loader = DataLoader(test_ds, batch_size=config.batch_size, shuffle=False, num_workers=config.num_workers)
    ext_loader = DataLoader(ext_ds, batch_size=config.batch_size, shuffle=False, num_workers=config.num_workers)

    criterion = build_criterion(
        strategy=config.strategy,
        class_weights=class_weights,
        focal_gamma=config.focal_gamma,
    )

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "ext_loader": ext_loader,
        "criterion": criterion,
        "class_weights": class_weights,
        "imbalance_stats": imbalance_stats,
    }
