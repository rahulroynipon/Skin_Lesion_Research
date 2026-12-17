"""Visualization utilities for dataset inspection and class distribution plots."""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_class_distribution(
    counts: pd.Series,
    title: str,
    xlabel: str,
    output_path: Path,
    rotate_xticks: int = 30,
) -> Path:
    """Save a clean bar chart of class counts with value annotations."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    labels = [str(idx) for idx in counts.index]
    values = counts.values

    bars = ax.bar(labels, values, color="#2b6cb0", edgecolor="#1a365d", linewidth=0.6)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel("Image Count", fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    total = values.sum()
    for bar, val in zip(bars, values):
        pct = (val / total * 100.0) if total else 0.0
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(values) * 0.01,
            f"{int(val):,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    ax.set_ylim(0, max(values) * 1.18 if len(values) else 1)
    plt.xticks(rotation=rotate_xticks, ha="right" if rotate_xticks else "center")
    plt.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path
