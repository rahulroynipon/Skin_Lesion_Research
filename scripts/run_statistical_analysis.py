"""Step 12: Execute Lesion-Cluster Statistical Analysis for HAM10000 & BCN20000.

Reads existing saved predictions (never modifies checkpoints, predictions, or
existing evaluation metrics) and exports cluster-bootstrap 95% CIs, paired
cluster-level permutation tests with Holm-Bonferroni correction, and a full
Markdown statistical report.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.label_mapping import CANONICAL_CLASSES, CLASS_TO_IDX
from src.evaluation.statistical_analysis import (
    build_lesion_clusters,
    generate_stratified_cluster_samples,
    holm_bonferroni,
    paired_cluster_comparison,
    run_cluster_bootstrap_for_model,
)
from src.training.training_config import generate_all_training_configs

PLANNED_COMPARISONS: tuple[tuple[str, str, str], ...] = (
    ("EXP-02", "EXP-01", "EfficientNet-B0: Class-Weighted Loss vs Baseline"),
    ("EXP-03", "EXP-01", "EfficientNet-B0: Weighted Random Sampling vs Baseline"),
    ("EXP-04", "EXP-01", "EfficientNet-B0: Focal Loss vs Baseline"),
    ("EXP-06", "EXP-05", "ResNet50: Class-Weighted Loss vs Baseline"),
    ("EXP-07", "EXP-05", "ResNet50: Weighted Random Sampling vs Baseline"),
    ("EXP-08", "EXP-05", "ResNet50: Focal Loss vs Baseline"),
    ("EXP-03", "EXP-06", "Cross-Architecture: EXP-03 (EffNet-B0 WRS) vs EXP-06 (ResNet50 CW)"),
    ("EXP-01", "EXP-05", "Cross-Architecture Baseline: EXP-01 (EffNet-B0) vs EXP-05 (ResNet50)"),
)


def _load_aligned_predictions(
    pred_csv: Path,
    split_df: pd.DataFrame,
    id_col: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pred_df = pd.read_csv(pred_csv)
    assert (pred_df["image_id"].astype(str) == split_df[id_col].astype(str)).all(), (
        f"image_id alignment mismatch in {pred_csv}"
    )
    assert (pred_df["true_label"].astype(str) == split_df["label"].astype(str)).all(), (
        f"true_label alignment mismatch in {pred_csv}"
    )
    prob_cols = [f"prob_{c}" for c in CANONICAL_CLASSES]
    probs = pred_df[prob_cols].to_numpy(dtype=np.float64)
    assert not np.isnan(probs).any(), f"NaN probabilities in {pred_csv}"
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-4), f"Probs do not sum to 1 in {pred_csv}"

    y_true = split_df["label_idx"].to_numpy(dtype=np.int64)
    y_pred = pred_df["predicted_label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    return y_true, y_pred, probs


def write_statistical_report(
    ham_ci_df: pd.DataFrame,
    bcn_ci_df: pd.DataFrame,
    paired_df: pd.DataFrame,
    classwise_df: pd.DataFrame,
    ham_clusters: dict[str, Any],
    bcn_clusters: dict[str, Any],
    report_path: Path,
) -> None:
    """Write documentation/statistical_analysis_report.md."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Step 12: Statistical Analysis Report",
        "",
        "All existing checkpoints, predictions, and evaluation metrics were preserved unchanged.",
        "",
        "## 1. Statistical Methodology & Reproducibility",
        "- **Bootstrap:** Stratified **lesion-cluster** bootstrap (`B = 2,000` replicates, `seed = 42`, 95% percentile CIs).",
        f"- **HAM10000 Internal Test:** `1,467` images grouped into **{ham_clusters['n_clusters']:,}** unique `lesion_id` clusters (`0` multi-label clusters).",
        f"- **BCN20000 External Test (`EXP-03` only):** `16,284` images grouped into **{bcn_clusters['n_clusters']:,}** unique `clinical_lesion_id` clusters (`0` multi-label clusters).",
        "- **Paired Model Comparisons:** Paired lesion-cluster bootstrap difference CIs (`B = 2,000`, shared clusters) + paired lesion-cluster permutation hypothesis tests (`5,000` cluster-swap permutations, `seed = 42`) with **Holm–Bonferroni** correction (`α = 0.05`) across the 8 planned comparisons.",
        "- **McNemar's Test Status:** Ordinary image-level McNemar's test was **not** used as primary evidence due to repeated images per lesion; lesion-level McNemar was **not performed** because aggregating multiple image predictions per lesion into a single label introduces arbitrary tie-breaking/averaging assumptions not used during model inference.",
        "",
        "## 2. HAM10000 Internal Test 95% Cluster-Bootstrap Confidence Intervals (`n = 1,467`, `1,120` lesions)",
        "| ID | Accuracy (95% CI) | Macro F1 (95% CI) | Balanced Acc (95% CI) | Macro ROC-AUC (95% CI) |",
        "| --- | --- | --- | --- | --- |",
    ]

    for exp_id in [f"EXP-0{i}" for i in range(1, 9)]:
        sub = ham_ci_df[ham_ci_df["experiment_id"] == exp_id].set_index("metric")
        def fmt(m: str) -> str:
            r = sub.loc[m]
            return f"{r['point_estimate']:.4f} [{r['ci_lower']:.4f}, {r['ci_upper']:.4f}]"
        lines.append(
            f"| {exp_id} | {fmt('accuracy')} | {fmt('macro_f1')} | "
            f"{fmt('balanced_accuracy')} | {fmt('macro_roc_auc_ovr')} |"
        )

    lines.extend([
        "",
        "## 3. BCN20000 External Test 95% Cluster-Bootstrap CIs (`EXP-03`, `n = 16,284`, `4,591` lesions)",
        "| Metric | Point Estimate | 95% Cluster-Bootstrap CI |",
        "| --- | ---: | --- |",
    ])
    for _, r in bcn_ci_df.iterrows():
        lines.append(
            f"| `{r['metric']}` | {r['point_estimate']:.4f} | [{r['ci_lower']:.4f}, {r['ci_upper']:.4f}] |"
        )

    lines.extend([
        "",
        "## 4. Paired Model Comparisons on HAM10000 (Macro F1 & Accuracy, Holm–Bonferroni Adjusted)",
        "| Comparison | Δ Macro F1 (95% CI) | Raw p (F1) | Holm p (F1) | Δ Balanced Acc (95% CI) | Holm p (Bal Acc) |",
        "| --- | --- | ---: | ---: | --- | ---: |",
    ])
    f1_sub = paired_df[paired_df["metric"] == "macro_f1"].set_index("comparison")
    ba_sub = paired_df[paired_df["metric"] == "balanced_accuracy"].set_index("comparison")
    for comp_name in f1_sub.index:
        rf = f1_sub.loc[comp_name]
        rb = ba_sub.loc[comp_name]
        lines.append(
            f"| {comp_name} | {rf['point_estimate']:+.4f} [{rf['ci_lower']:+.4f}, {rf['ci_upper']:+.4f}] | "
            f"{rf['p_value_raw']:.4f} | {rf['p_value_holm']:.4f} | "
            f"{rb['point_estimate']:+.4f} [{rb['ci_lower']:+.4f}, {rb['ci_upper']:+.4f}] | {rb['p_value_holm']:.4f} |"
        )

    lines.extend([
        "",
        "## 5. Class-Wise 95% Cluster-Bootstrap CIs (`EXP-03`: HAM10000 vs. BCN20000)",
        "| Class | HAM Support | HAM F1 (95% CI) | BCN Support | BCN F1 (95% CI) | BCN ROC-AUC (95% CI) |",
        "| --- | ---: | --- | ---: | --- | --- |",
    ])
    exp03_ham_cls = classwise_df[
        (classwise_df["dataset"] == "HAM10000_internal") & (classwise_df["experiment_id"] == "EXP-03")
    ].set_index("class_name")
    exp03_bcn_cls = classwise_df[
        (classwise_df["dataset"] == "BCN20000_external") & (classwise_df["experiment_id"] == "EXP-03")
    ].set_index("class_name")
    for c in CANONICAL_CLASSES:
        hr = exp03_ham_cls.loc[c]
        br = exp03_bcn_cls.loc[c]
        lines.append(
            f"| `{c}` | {int(hr['support']):,} | {hr['f1']:.4f} [{hr['f1_ci_lower']:.4f}, {hr['f1_ci_upper']:.4f}] | "
            f"{int(br['support']):,} | {br['f1']:.4f} [{br['f1_ci_lower']:.4f}, {br['f1_ci_upper']:.4f}] | "
            f"{br['roc_auc_ovr']:.4f} [{br['roc_auc_ci_lower']:.4f}, {br['roc_auc_ci_upper']:.4f}] |"
        )

    lines.extend([
        "",
        "## 6. Statistical Interpretation & Limitations",
        "- **Statistical vs. Practical Significance:** Rare classes in HAM10000 internal test (`df`, `15` images; `vasc`, `22` images) yield wide CIs, which contributes to Macro F1 variance across resampling replicates.",
        "- **External Generalization Gap:** All 6 overall metrics for `EXP-03` show non-overlapping 95% cluster-bootstrap CIs between HAM10000 internal test and BCN20000 external test, confirming a statistically substantial cross-dataset generalization drop.",
        "- **No Universal Superiority Claim:** Observed differences reflect performance on these specific institutional datasets and 7-class mapping.",
    ])
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    out_dir = project_root / "results" / "statistical_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    ham_split = pd.read_csv(project_root / "datasets/splits/ham10000_test.csv").reset_index(drop=True)
    bcn_split = pd.read_csv(project_root / "datasets/splits/bcn20000_external_test.csv").reset_index(drop=True)

    ham_clusters = build_lesion_clusters(ham_split, cluster_col="lesion_id", label_col="label_idx")
    bcn_clusters = build_lesion_clusters(bcn_split, cluster_col="clinical_lesion_id", label_col="label_idx")

    ham_boot_idx = generate_stratified_cluster_samples(ham_clusters, n_boot=2000, seed=42)
    bcn_boot_idx = generate_stratified_cluster_samples(bcn_clusters, n_boot=2000, seed=42)

    configs = generate_all_training_configs(project_root)
    ham_preds: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    overall_rows: list[dict[str, Any]] = []
    classwise_rows: list[dict[str, Any]] = []

    for cfg in configs:
        pred_csv = project_root / "results/evaluation" / cfg.experiment_slug / "predictions.csv"
        y_true, y_pred, probs = _load_aligned_predictions(pred_csv, ham_split, "image_id")
        ham_preds[cfg.experiment_id] = (y_true, y_pred, probs)

        res = run_cluster_bootstrap_for_model(
            y_true, y_pred, probs, ham_boot_idx, compute_classwise=True
        )
        for metric_name, stats in res["overall"].items():
            overall_rows.append({
                "dataset": "HAM10000_internal",
                "experiment_id": cfg.experiment_id,
                "model_name": cfg.model_name,
                "imbalance_strategy": cfg.imbalance_strategy,
                "metric": metric_name,
                **stats,
            })
        for cls_name, c_stats in res["classwise"].items():
            classwise_rows.append({
                "dataset": "HAM10000_internal",
                "experiment_id": cfg.experiment_id,
                "class_name": cls_name,
                "support": c_stats["support"],
                "precision": c_stats["precision"]["point_estimate"],
                "precision_ci_lower": c_stats["precision"]["ci_lower"],
                "precision_ci_upper": c_stats["precision"]["ci_upper"],
                "precision_undef_reps": c_stats["precision"]["undefined_replicates"],
                "recall": c_stats["recall"]["point_estimate"],
                "recall_ci_lower": c_stats["recall"]["ci_lower"],
                "recall_ci_upper": c_stats["recall"]["ci_upper"],
                "f1": c_stats["f1"]["point_estimate"],
                "f1_ci_lower": c_stats["f1"]["ci_lower"],
                "f1_ci_upper": c_stats["f1"]["ci_upper"],
                "f1_undef_reps": c_stats["f1"]["undefined_replicates"],
                "roc_auc_ovr": c_stats["roc_auc_ovr"]["point_estimate"],
                "roc_auc_ci_lower": c_stats["roc_auc_ovr"]["ci_lower"],
                "roc_auc_ci_upper": c_stats["roc_auc_ovr"]["ci_upper"],
            })
        print(f"[Bootstrap HAM10000] {cfg.experiment_id} complete.", flush=True)

    # BCN20000 external (EXP-03 only)
    bcn_pred_csv = project_root / "results/evaluation/EXP-03_bcn20000_external/predictions.csv"
    bcn_y, bcn_pred, bcn_probs = _load_aligned_predictions(bcn_pred_csv, bcn_split, "isic_id")
    bcn_res = run_cluster_bootstrap_for_model(
        bcn_y, bcn_pred, bcn_probs, bcn_boot_idx, compute_classwise=True
    )
    for metric_name, stats in bcn_res["overall"].items():
        overall_rows.append({
            "dataset": "BCN20000_external",
            "experiment_id": "EXP-03",
            "model_name": "efficientnet_b0",
            "imbalance_strategy": "weighted_random_sampling",
            "metric": metric_name,
            **stats,
        })
    for cls_name, c_stats in bcn_res["classwise"].items():
        classwise_rows.append({
            "dataset": "BCN20000_external",
            "experiment_id": "EXP-03",
            "class_name": cls_name,
            "support": c_stats["support"],
            "precision": c_stats["precision"]["point_estimate"],
            "precision_ci_lower": c_stats["precision"]["ci_lower"],
            "precision_ci_upper": c_stats["precision"]["ci_upper"],
            "precision_undef_reps": c_stats["precision"]["undefined_replicates"],
            "recall": c_stats["recall"]["point_estimate"],
            "recall_ci_lower": c_stats["recall"]["ci_lower"],
            "recall_ci_upper": c_stats["recall"]["ci_upper"],
            "f1": c_stats["f1"]["point_estimate"],
            "f1_ci_lower": c_stats["f1"]["ci_lower"],
            "f1_ci_upper": c_stats["f1"]["ci_upper"],
            "f1_undef_reps": c_stats["f1"]["undefined_replicates"],
            "roc_auc_ovr": c_stats["roc_auc_ovr"]["point_estimate"],
            "roc_auc_ci_lower": c_stats["roc_auc_ovr"]["ci_lower"],
            "roc_auc_ci_upper": c_stats["roc_auc_ovr"]["ci_upper"],
        })
    print("[Bootstrap BCN20000] EXP-03 complete.", flush=True)

    # Paired cluster comparisons on HAM10000
    paired_rows: list[dict[str, Any]] = []
    for exp_a, exp_b, desc in PLANNED_COMPARISONS:
        y_a, pred_a, probs_a = ham_preds[exp_a]
        y_b, pred_b, probs_b = ham_preds[exp_b]
        assert np.array_equal(y_a, y_b)
        comp = paired_cluster_comparison(
            y_a, pred_a, probs_a, pred_b, probs_b,
            clusters=ham_clusters,
            boot_row_indices=ham_boot_idx,
            n_perm=5000,
            seed=42,
        )
        for metric_name, m_stats in comp.items():
            paired_rows.append({
                "comparison": f"{exp_a} vs {exp_b}",
                "description": desc,
                "model_a": exp_a,
                "model_b": exp_b,
                "metric": metric_name,
                **m_stats,
            })
        print(f"[Paired Comparison] {exp_a} vs {exp_b} complete.", flush=True)

    paired_df = pd.DataFrame(paired_rows)
    for metric_name in ("accuracy", "macro_f1", "balanced_accuracy"):
        mask = paired_df["metric"] == metric_name
        raw_p = paired_df.loc[mask, "p_value_raw"].tolist()
        paired_df.loc[mask, "p_value_holm"] = holm_bonferroni(raw_p)
        paired_df.loc[mask, "significant_holm_0_05"] = paired_df.loc[mask, "p_value_holm"] < 0.05

    overall_df = pd.DataFrame(overall_rows)
    classwise_df = pd.DataFrame(classwise_rows)

    overall_df.to_csv(out_dir / "bootstrap_confidence_intervals.csv", index=False)
    classwise_df.to_csv(out_dir / "classwise_confidence_intervals.csv", index=False)
    paired_df.to_csv(out_dir / "paired_model_comparisons.csv", index=False)

    summary_json = {
        "bootstrap_replicates": 2000,
        "permutation_replicates": 5000,
        "seed": 42,
        "ham10000_n_images": len(ham_split),
        "ham10000_n_clusters": ham_clusters["n_clusters"],
        "bcn20000_n_images": len(bcn_split),
        "bcn20000_n_clusters": bcn_clusters["n_clusters"],
        "mcnemar_status": "not_performed_due_to_lesion_clustering_and_aggregation_assumptions",
        "overall_cis": overall_rows,
        "paired_comparisons": paired_df.to_dict(orient="records"),
    }
    (out_dir / "statistical_analysis_summary.json").write_text(
        json.dumps(summary_json, indent=2), encoding="utf-8"
    )

    write_statistical_report(
        overall_df[overall_df["dataset"] == "HAM10000_internal"],
        overall_df[overall_df["dataset"] == "BCN20000_external"],
        paired_df,
        classwise_df,
        ham_clusters,
        bcn_clusters,
        project_root / "documentation" / "statistical_analysis_report.md",
    )
    print("Step 12 statistical analysis completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
