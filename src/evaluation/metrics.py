"""Step 9: Evaluation inference, metrics (including macro OvR ROC-AUC), and confusion matrices."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from src.data.label_mapping import CANONICAL_CLASSES


def run_inference(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run deterministic inference (eval mode, no_grad) and return (y_true, y_pred, probs)."""
    model.eval()
    all_targets: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device, non_blocking=False)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            all_probs.append(probs.detach().cpu().numpy())
            all_targets.append(targets.numpy())

    probs_arr = np.concatenate(all_probs, axis=0)
    y_true = np.concatenate(all_targets, axis=0).astype(int)
    y_pred = np.argmax(probs_arr, axis=1).astype(int)
    return y_true, y_pred, probs_arr


def compute_full_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    class_names: tuple[str, ...] = CANONICAL_CLASSES,
) -> dict[str, Any]:
    """Compute overall, per-class, macro OvR ROC-AUC, and confusion matrix metrics."""
    num_classes = len(class_names)
    labels = list(range(num_classes))

    prec_arr, rec_arr, f1_arr, supp_arr = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )

    per_class: dict[str, dict[str, Any]] = {}
    defined_aucs: list[float] = []
    for idx, cls_name in enumerate(class_names):
        y_bin = (y_true == idx).astype(int)
        if len(np.unique(y_bin)) == 2:
            cls_auc: float | None = float(roc_auc_score(y_bin, probs[:, idx]))
            defined_aucs.append(cls_auc)
        else:
            cls_auc = None

        per_class[cls_name] = {
            "precision": float(prec_arr[idx]),
            "recall": float(rec_arr[idx]),
            "f1": float(f1_arr[idx]),
            "support": int(supp_arr[idx]),
            "roc_auc_ovr": cls_auc,
        }

    macro_roc_auc = float(np.mean(defined_aucs)) if defined_aucs else None
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_roc_auc_ovr": macro_roc_auc,
        "roc_auc_defined_classes": len(defined_aucs),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def plot_confusion_matrix(
    cm: list[list[int]] | np.ndarray,
    class_names: tuple[str, ...],
    title: str,
    output_path: Path,
) -> Path:
    """Save an annotated confusion matrix heatmap PNG."""
    cm_arr = np.asarray(cm, dtype=int)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(cm_arr, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=30, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)

    thresh = cm_arr.max() / 2.0 if cm_arr.size else 0.0
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            val = cm_arr[i, j]
            ax.text(
                j,
                i,
                f"{val}",
                ha="center",
                va="center",
                color="white" if val > thresh else "black",
                fontsize=9,
            )

    plt.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path
