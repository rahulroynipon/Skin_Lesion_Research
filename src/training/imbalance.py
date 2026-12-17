"""Step 7: Class Imbalance Handling Strategies (Training-Split Only).

Computes all class statistics strictly from ham10000_train.csv to prevent data
leakage, and implements four comparable experimental strategies:
1. baseline: Standard CrossEntropyLoss + uniform shuffling
2. class_weighted_loss: Inverse-frequency balanced weights in CrossEntropyLoss
3. weighted_random_sampling: WeightedRandomSampler with 1/count sample weights
4. focal_loss: Multi-class Focal Loss (gamma=2.0, alpha=balanced weights)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import WeightedRandomSampler

from src.data.label_mapping import CANONICAL_CLASSES, CLASS_TO_IDX

VALID_STRATEGIES = (
    "baseline",
    "class_weighted_loss",
    "weighted_random_sampling",
    "focal_loss",
)


def analyze_training_imbalance(train_csv_path: Path) -> dict[str, Any]:
    """Compute class counts, proportions, and imbalance ratios from training CSV only."""
    df = pd.read_csv(train_csv_path)
    counts = (
        df["label"]
        .value_counts()
        .reindex(CANONICAL_CLASSES, fill_value=0)
    )
    total = int(counts.sum())
    max_count = int(counts.max())
    min_count = int(counts.min())

    classes = np.arange(len(CANONICAL_CLASSES))
    balanced_weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=df["label_idx"].to_numpy(),
    )

    per_class = []
    for cls_name in CANONICAL_CLASSES:
        idx = CLASS_TO_IDX[cls_name]
        cnt = int(counts[cls_name])
        per_class.append({
            "label": cls_name,
            "label_idx": idx,
            "count": cnt,
            "percentage": round(cnt / total * 100.0, 2) if total else 0.0,
            "balanced_weight": round(float(balanced_weights[idx]), 4),
        })

    return {
        "total_train_samples": total,
        "max_class_count": max_count,
        "min_class_count": min_count,
        "imbalance_ratio_max_to_min": round(max_count / min_count, 2) if min_count else None,
        "per_class": per_class,
        "balanced_weights_tensor": balanced_weights.tolist(),
    }


class FocalLoss(nn.Module):
    """Multi-class Focal Loss: FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)."""

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: torch.Tensor | None = None,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        if alpha is not None:
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)

        targets_long = targets.long()
        log_pt = log_probs.gather(1, targets_long.unsqueeze(1)).squeeze(1)
        pt = probs.gather(1, targets_long.unsqueeze(1)).squeeze(1)

        focal_factor = (1.0 - pt) ** self.gamma
        loss = -focal_factor * log_pt

        if self.alpha is not None:
            alpha_t = self.alpha.gather(0, targets_long)
            loss = alpha_t * loss

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def build_weighted_sampler(train_df: pd.DataFrame) -> WeightedRandomSampler:
    """Create WeightedRandomSampler with per-sample weight 1 / class_count."""
    counts = train_df["label_idx"].value_counts().to_dict()
    sample_weights = train_df["label_idx"].map(lambda c: 1.0 / counts[int(c)]).to_numpy(dtype=np.float64)
    return WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights),
        num_samples=len(train_df),
        replacement=True,
    )


def build_criterion(
    strategy: str,
    class_weights: torch.Tensor | None = None,
    focal_gamma: float = 2.0,
) -> nn.Module:
    """Return loss function matching the selected imbalance strategy."""
    if strategy not in VALID_STRATEGIES:
        raise ValueError(f"Unknown strategy {strategy!r}; expected one of {VALID_STRATEGIES}")

    if strategy in ("baseline", "weighted_random_sampling"):
        return nn.CrossEntropyLoss()
    if strategy == "class_weighted_loss":
        if class_weights is None:
            raise ValueError("class_weights is required for class_weighted_loss")
        return nn.CrossEntropyLoss(weight=class_weights.float())
    # focal_loss
    return FocalLoss(gamma=focal_gamma, alpha=class_weights)
