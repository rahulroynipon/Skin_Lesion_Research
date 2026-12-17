"""Step 5: Dataset Splitting for HAM10000 and BCN20000.

Splits HAM10000 into 70% train / 15% validation / 15% internal test using
lesion_id grouping (StratifiedGroupKFold) to prevent lesion leakage, and
exports BCN20000 separately for external evaluation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.data.label_mapping import CANONICAL_CLASSES


def split_ham10000_grouped(
    df: pd.DataFrame,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split HAM10000 ~70/15/15 stratified by label and grouped by lesion_id."""
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=random_state)
    y = df["label_idx"].to_numpy()
    groups = df["lesion_id"].astype(str).to_numpy()

    fold_assignments = np.empty(len(df), dtype=int)
    for fold_idx, (_, test_idx) in enumerate(sgkf.split(df, y, groups)):
        fold_assignments[test_idx] = fold_idx

    # 14 folds (~70%) train, 3 folds (~15%) validation, 3 folds (~15%) test
    train_df = df[fold_assignments < 14].copy().reset_index(drop=True)
    val_df = df[(fold_assignments >= 14) & (fold_assignments < 17)].copy().reset_index(drop=True)
    test_df = df[fold_assignments >= 17].copy().reset_index(drop=True)
    return train_df, val_df, test_df


def verify_no_lesion_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, int]:
    """Verify zero lesion_id and image_id overlap across all HAM10000 splits."""
    tr_l = set(train_df["lesion_id"].astype(str))
    va_l = set(val_df["lesion_id"].astype(str))
    te_l = set(test_df["lesion_id"].astype(str))

    tr_i = set(train_df["image_id"].astype(str))
    va_i = set(val_df["image_id"].astype(str))
    te_i = set(test_df["image_id"].astype(str))

    return {
        "lesion_overlap_train_val": len(tr_l & va_l),
        "lesion_overlap_train_test": len(tr_l & te_l),
        "lesion_overlap_val_test": len(va_l & te_l),
        "image_overlap_train_val": len(tr_i & va_i),
        "image_overlap_train_test": len(tr_i & te_i),
        "image_overlap_val_test": len(va_i & te_i),
    }


def plot_split_distribution(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Save grouped bar chart of class proportions across HAM10000 splits."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tr_pct = train_df["label"].value_counts(normalize=True).reindex(CANONICAL_CLASSES, fill_value=0) * 100
    va_pct = val_df["label"].value_counts(normalize=True).reindex(CANONICAL_CLASSES, fill_value=0) * 100
    te_pct = test_df["label"].value_counts(normalize=True).reindex(CANONICAL_CLASSES, fill_value=0) * 100

    x = np.arange(len(CANONICAL_CLASSES))
    width = 0.26

    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    ax.bar(x - width, tr_pct.values, width, label=f"Train (n={len(train_df):,})", color="#2b6cb0")
    ax.bar(x, va_pct.values, width, label=f"Validation (n={len(val_df):,})", color="#38a169")
    ax.bar(x + width, te_pct.values, width, label=f"Internal Test (n={len(test_df):,})", color="#dd6b20")

    ax.set_title("HAM10000 Class Proportions Across Splits (lesion_id-grouped)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Canonical Class", fontsize=11)
    ax.set_ylabel("Percentage (%)", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(CANONICAL_CLASSES)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    plt.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def run_splitting(project_root: Path) -> dict[str, Any]:
    """Run Step 5 splitting and export split CSVs and verification summary."""
    ham_meta_dir = project_root / "datasets" / "processed" / "HAM10000" / "metadata"
    bcn_meta_dir = project_root / "datasets" / "processed" / "BCN20000" / "metadata"
    splits_dir = project_root / "datasets" / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    ham_df = pd.read_csv(ham_meta_dir / "ham10000_preprocessed.csv")
    bcn_df = pd.read_csv(bcn_meta_dir / "bcn20000_preprocessed.csv")

    train_df, val_df, test_df = split_ham10000_grouped(ham_df, random_state=42)
    leakage = verify_no_lesion_leakage(train_df, val_df, test_df)

    if any(v != 0 for v in leakage.values()):
        raise RuntimeError(f"Data leakage detected: {leakage}")

    train_path = splits_dir / "ham10000_train.csv"
    val_path = splits_dir / "ham10000_validation.csv"
    test_path = splits_dir / "ham10000_test.csv"
    bcn_ext_path = splits_dir / "bcn20000_external_test.csv"

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)
    bcn_df.to_csv(bcn_ext_path, index=False)

    plot_split_distribution(
        train_df,
        val_df,
        test_df,
        project_root / "results" / "class_distribution" / "ham10000_split_distribution.png",
    )

    return {
        "train_count": len(train_df),
        "val_count": len(val_df),
        "test_count": len(test_df),
        "bcn_external_count": len(bcn_df),
        "leakage": leakage,
        "train_dist": train_df["label"].value_counts().reindex(CANONICAL_CLASSES, fill_value=0).to_dict(),
        "val_dist": val_df["label"].value_counts().reindex(CANONICAL_CLASSES, fill_value=0).to_dict(),
        "test_dist": test_df["label"].value_counts().reindex(CANONICAL_CLASSES, fill_value=0).to_dict(),
        "bcn_dist": bcn_df["label"].value_counts().reindex(CANONICAL_CLASSES, fill_value=0).to_dict(),
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    res = run_splitting(root)
    print(
        f"Splitting complete: train={res['train_count']}, val={res['val_count']}, "
        f"test={res['test_count']}, bcn_external={res['bcn_external_count']}, "
        f"leakage={res['leakage']}"
    )
