"""Step 12: Lesion-Cluster Stratified Bootstrap & Paired Permutation Analysis.

Implements cluster-aware statistical inference without modifying model
checkpoints, predictions, or existing evaluation metrics:
- Stratified lesion-cluster bootstrap (B=2000, seed=42, 95% CIs)
- Explicit tracking of undefined metrics / replicates (no silent zero-filling)
- Paired lesion-cluster permutation tests (5000 permutations) + Holm-Bonferroni
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.data.label_mapping import CANONICAL_CLASSES


def build_lesion_clusters(
    df: pd.DataFrame,
    cluster_col: str,
    label_col: str = "true_label_idx",
) -> dict[str, Any]:
    """Group row indices by lesion cluster and verify 1 unique label per cluster."""
    cluster_indices: list[np.ndarray] = []
    cluster_labels: list[int] = []

    for _cid, grp in df.groupby(cluster_col, sort=True):
        labels = grp[label_col].unique()
        if len(labels) != 1:
            raise ValueError(f"Cluster {_cid!r} has multiple true labels: {labels}")
        cluster_indices.append(grp.index.to_numpy(dtype=np.int64))
        cluster_labels.append(int(labels[0]))

    cluster_labels_arr = np.asarray(cluster_labels, dtype=np.int64)
    class_to_clusters: dict[int, np.ndarray] = {}
    for c_idx in range(len(CANONICAL_CLASSES)):
        class_to_clusters[c_idx] = np.where(cluster_labels_arr == c_idx)[0]

    return {
        "n_clusters": len(cluster_indices),
        "cluster_indices": cluster_indices,
        "cluster_labels": cluster_labels_arr,
        "class_to_clusters": class_to_clusters,
    }


def generate_stratified_cluster_samples(
    clusters: dict[str, Any],
    n_boot: int = 2000,
    seed: int = 42,
) -> list[np.ndarray]:
    """Pre-generate B stratified lesion-cluster bootstrap row-index arrays."""
    rng = np.random.default_rng(seed)
    cluster_indices = clusters["cluster_indices"]
    class_to_clusters = clusters["class_to_clusters"]

    boot_row_indices: list[np.ndarray] = []
    for _ in range(n_boot):
        sampled_clusters: list[np.ndarray] = []
        for c_idx, c_ids in class_to_clusters.items():
            if len(c_ids) == 0:
                continue
            chosen = rng.choice(c_ids, size=len(c_ids), replace=True)
            for cid in chosen:
                sampled_clusters.append(cluster_indices[int(cid)])
        boot_row_indices.append(np.concatenate(sampled_clusters))
    return boot_row_indices


def compute_metrics_from_arrays(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    num_classes: int = 7,
    compute_auc: bool = True,
) -> dict[str, Any]:
    """Compute overall and per-class metrics with NaN for undefined values."""
    cm = np.bincount(
        y_true * num_classes + y_pred,
        minlength=num_classes * num_classes,
    ).reshape(num_classes, num_classes)

    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    support = cm.sum(axis=1).astype(np.int64)

    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where((tp + fp) > 0, tp / (tp + fp), np.nan)
        rec = np.where((tp + fn) > 0, tp / (tp + fn), np.nan)
        f1 = np.where((2 * tp + fp + fn) > 0, (2 * tp) / (2 * tp + fp + fn), np.nan)

    acc = float(tp.sum() / max(len(y_true), 1))
    prec_macro = float(np.nanmean(prec)) if not np.all(np.isnan(prec)) else float("nan")
    rec_macro = float(np.nanmean(rec)) if not np.all(np.isnan(rec)) else float("nan")
    macro_f1 = float(np.nanmean(f1)) if not np.all(np.isnan(f1)) else float("nan")
    bal_acc = rec_macro  # balanced accuracy is mean per-class recall over present classes

    cls_auc = np.full(num_classes, np.nan, dtype=np.float64)
    if compute_auc:
        for c in range(num_classes):
            y_bin = (y_true == c)
            n_pos = int(y_bin.sum())
            if 0 < n_pos < len(y_true):
                cls_auc[c] = float(roc_auc_score(y_bin, probs[:, c]))
    macro_auc = float(np.nanmean(cls_auc)) if not np.all(np.isnan(cls_auc)) else float("nan")

    return {
        "accuracy": acc,
        "precision_macro": prec_macro,
        "recall_macro": rec_macro,
        "macro_f1": macro_f1,
        "balanced_accuracy": bal_acc,
        "macro_roc_auc_ovr": macro_auc,
        "per_class_precision": prec,
        "per_class_recall": rec,
        "per_class_f1": f1,
        "per_class_auc": cls_auc,
        "per_class_support": support,
    }


def _summarize_boot_array(vals: np.ndarray, point: float) -> dict[str, Any]:
    valid = vals[~np.isnan(vals)]
    n_undef = int(np.isnan(vals).sum())
    if len(valid) == 0:
        return {
            "point_estimate": None if np.isnan(point) else float(point),
            "ci_lower": None,
            "ci_upper": None,
            "std_error": None,
            "valid_replicates": 0,
            "undefined_replicates": n_undef,
        }
    lo, hi = np.percentile(valid, [2.5, 97.5])
    return {
        "point_estimate": None if np.isnan(point) else float(point),
        "ci_lower": float(lo),
        "ci_upper": float(hi),
        "std_error": float(np.std(valid, ddof=1)),
        "valid_replicates": int(len(valid)),
        "undefined_replicates": n_undef,
    }


def run_cluster_bootstrap_for_model(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    boot_row_indices: list[np.ndarray],
    compute_classwise: bool = True,
) -> dict[str, Any]:
    """Compute point estimates and 95% cluster-bootstrap CIs for one model."""
    point = compute_metrics_from_arrays(y_true, y_pred, probs, compute_auc=True)
    n_boot = len(boot_row_indices)
    num_classes = len(CANONICAL_CLASSES)

    overall_keys = (
        "accuracy",
        "precision_macro",
        "recall_macro",
        "macro_f1",
        "balanced_accuracy",
        "macro_roc_auc_ovr",
    )
    boot_overall = {k: np.empty(n_boot, dtype=np.float64) for k in overall_keys}
    boot_cls_prec = np.empty((n_boot, num_classes), dtype=np.float64)
    boot_cls_rec = np.empty((n_boot, num_classes), dtype=np.float64)
    boot_cls_f1 = np.empty((n_boot, num_classes), dtype=np.float64)
    boot_cls_auc = np.empty((n_boot, num_classes), dtype=np.float64)

    for b, idx in enumerate(boot_row_indices):
        m = compute_metrics_from_arrays(
            y_true[idx], y_pred[idx], probs[idx], compute_auc=True
        )
        for k in overall_keys:
            boot_overall[k][b] = m[k]
        if compute_classwise:
            boot_cls_prec[b] = m["per_class_precision"]
            boot_cls_rec[b] = m["per_class_recall"]
            boot_cls_f1[b] = m["per_class_f1"]
            boot_cls_auc[b] = m["per_class_auc"]

    overall_summary = {
        k: _summarize_boot_array(boot_overall[k], point[k]) for k in overall_keys
    }

    classwise_summary: dict[str, dict[str, Any]] = {}
    if compute_classwise:
        for c_idx, c_name in enumerate(CANONICAL_CLASSES):
            classwise_summary[c_name] = {
                "support": int(point["per_class_support"][c_idx]),
                "precision": _summarize_boot_array(
                    boot_cls_prec[:, c_idx], float(point["per_class_precision"][c_idx])
                ),
                "recall": _summarize_boot_array(
                    boot_cls_rec[:, c_idx], float(point["per_class_recall"][c_idx])
                ),
                "f1": _summarize_boot_array(
                    boot_cls_f1[:, c_idx], float(point["per_class_f1"][c_idx])
                ),
                "roc_auc_ovr": _summarize_boot_array(
                    boot_cls_auc[:, c_idx], float(point["per_class_auc"][c_idx])
                ),
            }

    return {
        "overall": overall_summary,
        "classwise": classwise_summary,
        "boot_arrays": boot_overall,
    }


def paired_cluster_comparison(
    y_true: np.ndarray,
    y_pred_a: np.ndarray,
    probs_a: np.ndarray,
    y_pred_b: np.ndarray,
    probs_b: np.ndarray,
    clusters: dict[str, Any],
    boot_row_indices: list[np.ndarray],
    n_perm: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired cluster-bootstrap diff CIs and cluster-level permutation p-values."""
    obs_a = compute_metrics_from_arrays(y_true, y_pred_a, probs_a, compute_auc=False)
    obs_b = compute_metrics_from_arrays(y_true, y_pred_b, probs_b, compute_auc=False)
    metrics_to_compare = ("accuracy", "macro_f1", "balanced_accuracy")

    obs_diff = {k: float(obs_a[k] - obs_b[k]) for k in metrics_to_compare}

    # Paired cluster-bootstrap CIs using identical lesion-cluster samples
    n_boot = len(boot_row_indices)
    boot_diffs = {k: np.empty(n_boot, dtype=np.float64) for k in metrics_to_compare}
    for b, idx in enumerate(boot_row_indices):
        ma = compute_metrics_from_arrays(y_true[idx], y_pred_a[idx], probs_a[idx], compute_auc=False)
        mb = compute_metrics_from_arrays(y_true[idx], y_pred_b[idx], probs_b[idx], compute_auc=False)
        for k in metrics_to_compare:
            boot_diffs[k][b] = ma[k] - mb[k]

    # Paired cluster-level permutation test: randomly swap Model A and Model B
    # predictions for each lesion cluster independently (preserving cluster structure)
    rng = np.random.default_rng(seed)
    n_clusters = clusters["n_clusters"]
    cluster_indices = clusters["cluster_indices"]
    cluster_masks = np.empty((n_clusters, len(y_true)), dtype=bool)
    # Build compact index mapping from cluster -> row indices
    row_to_cluster = np.empty(len(y_true), dtype=np.int64)
    for cid, rows in enumerate(cluster_indices):
        row_to_cluster[rows] = cid

    perm_ge_counts = {k: 0 for k in metrics_to_compare}
    for _ in range(n_perm):
        swap_cluster = rng.random(n_clusters) < 0.5
        swap_row = swap_cluster[row_to_cluster]
        perm_pred_a = np.where(swap_row, y_pred_b, y_pred_a)
        perm_pred_b = np.where(swap_row, y_pred_a, y_pred_b)
        pa = compute_metrics_from_arrays(y_true, perm_pred_a, probs_a, compute_auc=False)
        pb = compute_metrics_from_arrays(y_true, perm_pred_b, probs_b, compute_auc=False)
        for k in metrics_to_compare:
            if abs(pa[k] - pb[k]) >= abs(obs_diff[k]) - 1e-12:
                perm_ge_counts[k] += 1

    out: dict[str, Any] = {}
    for k in metrics_to_compare:
        diff_summary = _summarize_boot_array(boot_diffs[k], obs_diff[k])
        p_val = float((perm_ge_counts[k] + 1) / (n_perm + 1))
        out[k] = {
            **diff_summary,
            "p_value_raw": p_val,
            "n_permutations": n_perm,
        }
    return out


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Apply Holm-Bonferroni step-down multiple-comparison adjustment."""
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted
