"""Training curve and experiment comparison plotting utilities."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_experiment_curves(history_csv: Path, out_dir: Path, exp_id: str) -> list[Path]:
    """Generate loss, accuracy, macro F1, and learning-rate curves for one experiment."""
    df = pd.read_csv(history_csv)
    out_dir.mkdir(parents=True, exist_ok=True)
    epochs = df["epoch"]
    saved: list[Path] = []

    # 1. Loss curve
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, df["train_loss"], marker="o", markersize=3, label="Train Loss")
    ax.plot(epochs, df["val_loss"], marker="s", markersize=3, label="Validation Loss")
    ax.set_title(f"{exp_id}: Training vs Validation Loss", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    p = out_dir / "loss_curve.png"
    plt.tight_layout()
    fig.savefig(p, dpi=180)
    plt.close(fig)
    saved.append(p)

    # 2. Accuracy curve
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, df["train_accuracy"], marker="o", markersize=3, label="Train Accuracy")
    ax.plot(epochs, df["val_accuracy"], marker="s", markersize=3, label="Validation Accuracy")
    ax.set_title(f"{exp_id}: Training vs Validation Accuracy", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    p = out_dir / "accuracy_curve.png"
    plt.tight_layout()
    fig.savefig(p, dpi=180)
    plt.close(fig)
    saved.append(p)

    # 3. Macro F1 curve
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, df["train_macro_f1"], marker="o", markersize=3, label="Train Macro F1")
    ax.plot(epochs, df["val_macro_f1"], marker="s", markersize=3, label="Validation Macro F1")
    ax.set_title(f"{exp_id}: Training vs Validation Macro F1", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Macro F1")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    p = out_dir / "macro_f1_curve.png"
    plt.tight_layout()
    fig.savefig(p, dpi=180)
    plt.close(fig)
    saved.append(p)

    # 4. Learning rate curve
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, df["learning_rate"], marker="o", markersize=3, color="#805ad5")
    ax.set_title(f"{exp_id}: Learning Rate Schedule", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning Rate")
    ax.set_yscale("log")
    ax.grid(True, linestyle="--", alpha=0.4)
    p = out_dir / "lr_curve.png"
    plt.tight_layout()
    fig.savefig(p, dpi=180)
    plt.close(fig)
    saved.append(p)

    return saved


def plot_overall_comparison(comp_df: pd.DataFrame, out_path: Path) -> Path:
    """Plot Macro F1, Balanced Accuracy, and Accuracy across all 8 experiments."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(comp_df))
    w = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - w, comp_df["best_val_macro_f1"], w, label="Val Macro F1", color="#2b6cb0")
    ax.bar(x, comp_df["best_val_balanced_accuracy"], w, label="Val Balanced Acc", color="#38a169")
    ax.bar(x + w, comp_df["best_val_accuracy"], w, label="Val Accuracy", color="#dd6b20")

    labels = [f"{r['experiment_id']}\n({r['model_name'][:6]}+{r['imbalance_strategy'][:8]})" for _, r in comp_df.iterrows()]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("HAM10000 Validation Comparison Across EXP-01 to EXP-08", fontweight="bold")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path
