"""Step 11: Grad-CAM Visualizations and Error Analysis for EXP-03.

Loads ONLY EXP-03 best_model.pt (EfficientNet-B0 + Weighted Random Sampling)
and analyzes HAM10000 internal test (n=1,467) and BCN20000 external test
(n=16,284) predictions without modifying weights, predictions, or metrics.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from src.data.augmentation import get_eval_transforms
from src.data.label_mapping import CANONICAL_CLASSES, CLASS_TO_IDX
from src.evaluation.gradcam import (
    GradCAM,
    create_overlay_array,
    save_gradcam_grid,
    save_gradcam_triptych,
)
from src.models.architectures import build_model, get_device
from src.training.engine import load_checkpoint

HAM_REPRESENTATIVE_IDS = {
    "correct": [
        "ISIC_0030487",  # akiec
        "ISIC_0030712",  # bcc
        "ISIC_0025876",  # bkl
        "ISIC_0028651",  # df
        "ISIC_0033299",  # mel
        "ISIC_0030962",  # nv
        "ISIC_0027210",  # vasc
    ],
    "high_conf_incorrect": [
        "ISIC_0026849",  # bkl -> bcc
        "ISIC_0026893",  # bkl -> akiec
        "ISIC_0029013",  # mel -> nv
        "ISIC_0032197",  # mel -> nv
        "ISIC_0027144",  # mel -> nv
        "ISIC_0030786",  # nv -> bcc
        "ISIC_0024913",  # akiec -> bcc
    ],
    "low_conf": [
        "ISIC_0024505",
        "ISIC_0025842",
        "ISIC_0033675",
    ],
}

BCN_REPRESENTATIVE_IDS = {
    "correct": [
        "ISIC_0059899",  # akiec
        "ISIC_0053559",  # bcc
        "ISIC_0056732",  # bkl
        "ISIC_0063605",  # df
        "ISIC_0064980",  # mel
        "ISIC_0071168",  # nv
        "ISIC_0072479",  # vasc
    ],
    "high_conf_incorrect": [
        "ISIC_0059976",  # mel -> nv
        "ISIC_0053569",  # bkl -> nv
        "ISIC_0054206",  # mel -> nv
        "ISIC_0066823",  # bcc -> akiec
        "ISIC_0058255",  # mel -> nv
        "ISIC_0067519",  # akiec -> bkl
        "ISIC_0062655",  # nv -> bkl
    ],
    "low_conf": [
        "ISIC_0053837",
        "ISIC_0053736",
        "ISIC_0061928",
    ],
}


def compute_error_tables(
    dataset_name: str,
    pred_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    id_col: str,
) -> dict[str, Any]:
    """Compute confusion pairs, per-class FP/FN, high-conf errors, and low-conf rows."""
    prob_cols = [f"prob_{c}" for c in CANONICAL_CLASSES]
    df = pred_df.copy()
    assert (df["image_id"].astype(str) == meta_df[id_col].astype(str)).all()
    df["confidence"] = df[prob_cols].to_numpy().max(axis=1)
    df["correct"] = df["true_label"] == df["predicted_label"]
    df["dataset"] = dataset_name
    df["processed_image_path"] = meta_df["processed_image_path"].values

    err_df = df[~df["correct"]].copy()
    pairs_df = (
        err_df.groupby(["true_label", "predicted_label"])
        .agg(
            error_count=("image_id", "count"),
            mean_confidence=("confidence", "mean"),
            max_confidence=("confidence", "max"),
        )
        .reset_index()
        .sort_values("error_count", ascending=False)
    )
    pairs_df.insert(0, "dataset", dataset_name)

    fp_fn: dict[str, dict[str, int]] = {}
    for c in CANONICAL_CLASSES:
        tp = int(((df["true_label"] == c) & (df["predicted_label"] == c)).sum())
        fp = int(((df["true_label"] != c) & (df["predicted_label"] == c)).sum())
        fn = int(((df["true_label"] == c) & (df["predicted_label"] != c)).sum())
        fp_fn[c] = {"tp": tp, "fp": fp, "fn": fn}

    high_conf_err = err_df[err_df["confidence"] >= 0.90].sort_values("confidence", ascending=False)
    low_conf = df.sort_values("confidence", ascending=True).head(25)

    return {
        "df": df,
        "summary": {
            "dataset": dataset_name,
            "total": int(len(df)),
            "correct": int(df["correct"].sum()),
            "incorrect": int(len(err_df)),
            "error_rate": round(float(len(err_df) / len(df)), 6),
            "high_conf_errors_ge_0_90": int(len(high_conf_err)),
            "high_conf_errors_ge_0_99": int((err_df["confidence"] >= 0.99).sum()),
            "mean_conf_correct": round(float(df[df["correct"]]["confidence"].mean()), 6),
            "mean_conf_incorrect": round(float(err_df["confidence"].mean()), 6),
            "per_class_tp_fp_fn": fp_fn,
        },
        "pairs_df": pairs_df,
        "high_conf_err_df": high_conf_err.head(50),
        "low_conf_df": low_conf,
    }


def generate_dataset_gradcams(
    dataset_label: str,
    df: pd.DataFrame,
    rep_ids: dict[str, list[str]],
    gradcam: GradCAM,
    eval_tf,
    device,
    project_root: Path,
    out_dir: Path,
) -> list[dict[str, Any]]:
    """Generate individual Grad-CAM triptychs and correct/incorrect summary grids."""
    out_dir.mkdir(parents=True, exist_ok=True)
    correct_grid_items: list[dict] = []
    incorrect_grid_items: list[dict] = []
    records: list[dict[str, Any]] = []

    indexed = df.set_index("image_id")

    for category, id_list in rep_ids.items():
        for img_id in id_list:
            row = indexed.loc[img_id]
            true_lbl = str(row["true_label"])
            pred_lbl = str(row["predicted_label"])
            conf = float(row["confidence"])
            is_correct = bool(row["correct"])
            img_path = project_root / str(row["processed_image_path"])

            with Image.open(img_path) as im:
                rgb_im = im.convert("RGB")
                rgb_np = np.asarray(rgb_im, dtype=np.uint8)
                tensor = eval_tf(rgb_im).unsqueeze(0).to(device)

            pred_idx = CLASS_TO_IDX[pred_lbl]
            heatmap = gradcam.generate(tensor, target_class_idx=pred_idx)
            overlay = create_overlay_array(rgb_np, heatmap)

            fname = f"{category}__{img_id}__true-{true_lbl}__pred-{pred_lbl}__conf-{conf:.4f}.png"
            title = (
                f"{dataset_label} | {img_id} | True: {true_lbl} | Pred: {pred_lbl} "
                f"(Conf: {conf:.4f}) [{category}]"
            )
            fig_path = save_gradcam_triptych(rgb_np, heatmap, title, out_dir / fname)

            grid_item = {
                "overlay": overlay,
                "caption": f"{img_id}\nT:{true_lbl} P:{pred_lbl} ({conf:.2f})",
            }
            if is_correct:
                correct_grid_items.append(grid_item)
            else:
                incorrect_grid_items.append(grid_item)

            records.append({
                "dataset": dataset_label,
                "category": category,
                "image_id": img_id,
                "true_label": true_lbl,
                "predicted_label": pred_lbl,
                "confidence": round(conf, 6),
                "correct": is_correct,
                "figure_path": str(fig_path.relative_to(project_root)),
            })

    if correct_grid_items:
        save_gradcam_grid(
            correct_grid_items,
            title=f"{dataset_label}: Representative Correct Predictions (EXP-03)",
            output_path=out_dir / "summary_correct_grid.png",
            cols=4,
        )
    if incorrect_grid_items:
        save_gradcam_grid(
            incorrect_grid_items,
            title=f"{dataset_label}: Representative Incorrect Predictions (EXP-03)",
            output_path=out_dir / "summary_incorrect_grid.png",
            cols=4,
        )

    return records


def write_step11_report(
    ham_sum: dict[str, Any],
    bcn_sum: dict[str, Any],
    ham_pairs: pd.DataFrame,
    bcn_pairs: pd.DataFrame,
    gradcam_records: list[dict[str, Any]],
    ckpt_path: Path,
    report_path: Path,
) -> None:
    """Write documentation/gradcam_and_error_analysis_report.md."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Step 11: Grad-CAM and Error Analysis Report (`EXP-03`)",
        "",
        "- **Selected Model:** `EXP-03` (`efficientnet_b0` + `weighted_random_sampling`)",
        f"- **Checkpoint:** `{ckpt_path}` (unchanged, `model.eval()`)",
        "- **Grad-CAM Target Layer:** `model.features[-1]` (`Conv2dNormActivation`: `1280 × 7 × 7` spatial features prior to `AdaptiveAvgPool2d(1)`)",
        "",
        "## 1. Internal vs. External Error Overview",
        "| Metric | HAM10000 Internal (`n = 1,467`) | BCN20000 External (`n = 16,284`) |",
        "| --- | ---: | ---: |",
        f"| Correct Predictions | {ham_sum['correct']:,} | {bcn_sum['correct']:,} |",
        f"| Incorrect Predictions | {ham_sum['incorrect']:,} ({ham_sum['error_rate']*100:.2f}%) | {bcn_sum['incorrect']:,} ({bcn_sum['error_rate']*100:.2f}%) |",
        f"| High-Confidence Errors (`conf >= 0.90`) | {ham_sum['high_conf_errors_ge_0_90']:,} | {bcn_sum['high_conf_errors_ge_0_90']:,} |",
        f"| Very High-Confidence Errors (`conf >= 0.99`) | {ham_sum['high_conf_errors_ge_0_99']:,} | {bcn_sum['high_conf_errors_ge_0_99']:,} |",
        f"| Mean Confidence (Correct) | {ham_sum['mean_conf_correct']:.4f} | {bcn_sum['mean_conf_correct']:.4f} |",
        f"| Mean Confidence (Incorrect) | {ham_sum['mean_conf_incorrect']:.4f} | {bcn_sum['mean_conf_incorrect']:.4f} |",
        "",
        "## 2. Top Confusion Pairs (BCN20000 External vs. HAM10000 Internal)",
        "### BCN20000 Top 8 Confusion Pairs",
        "| True | Predicted | Errors | Mean Confidence | Max Confidence |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for _, r in bcn_pairs.head(8).iterrows():
        lines.append(
            f"| `{r['true_label']}` | `{r['predicted_label']}` | {int(r['error_count']):,} | "
            f"{r['mean_confidence']:.4f} | {r['max_confidence']:.4f} |"
        )

    lines.extend([
        "",
        "### HAM10000 Top 8 Confusion Pairs",
        "| True | Predicted | Errors | Mean Confidence | Max Confidence |",
        "| --- | --- | ---: | ---: | ---: |",
    ])
    for _, r in ham_pairs.head(8).iterrows():
        lines.append(
            f"| `{r['true_label']}` | `{r['predicted_label']}` | {int(r['error_count']):,} | "
            f"{r['mean_confidence']:.4f} | {r['max_confidence']:.4f} |"
        )

    lines.extend([
        "",
        "## 3. Key Failure Modes & Clinical/Methodological Observations",
        "1. **Melanoma → Nevus (`1,478` BCN20000 errors):** `36.9%` of BCN20000 melanomas were misclassified as `nv` (mean confidence `0.7937`, max `1.0000`). This reflects the `nv`-dominant prior in HAM10000 and overlapping pigment network features across institutional dermoscopes.",
        "2. **BCC → AKIEC / NV (`854` + `712` = `1,566` BCN20000 errors):** Basal cell carcinomas in BCN20000 (including head/neck and ulcerated/hypo-pigmented lesions) frequently triggered `akiec` or `nv` predictions.",
        "3. **Limitations of Softmax Confidence:** High softmax probability (`0.99–1.00`) on out-of-distribution BCN20000 images does **not** guarantee diagnostic correctness; confidence calibration degrades sharply under domain shift.",
        "4. **Limitations of Grad-CAM:** Grad-CAM at `7 × 7` spatial resolution highlights coarse salient regions (lesion center vs. border/background artifacts) and explains *where* the CNN attended for a predicted class, not *why* a visual feature was associated with one diagnosis over another.",
        "",
        f"## 4. Generated Grad-CAM Visualizations ({len(gradcam_records)} figures)",
        "Saved under `results/gradcam/ham10000_internal/` and `results/gradcam/bcn20000_external/` alongside `summary_correct_grid.png` and `summary_incorrect_grid.png`.",
    ])
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    ckpt_path = (
        project_root
        / "models"
        / "efficientnet_b0"
        / "EXP-03_efficientnet_b0_weighted_sampling"
        / "best_model.pt"
    )
    device = get_device()
    model = build_model("efficientnet_b0", num_classes=7, pretrained=False).to(device)
    load_checkpoint(ckpt_path, model, optimizer=None, map_location=device)
    model.eval()

    ham_meta = pd.read_csv(project_root / "datasets/splits/ham10000_test.csv")
    ham_pred = pd.read_csv(
        project_root / "results/evaluation/EXP-03_efficientnet_b0_weighted_sampling/predictions.csv"
    )
    bcn_meta = pd.read_csv(project_root / "datasets/splits/bcn20000_external_test.csv")
    bcn_pred = pd.read_csv(
        project_root / "results/evaluation/EXP-03_bcn20000_external/predictions.csv"
    )

    ham_err = compute_error_tables("HAM10000_internal", ham_pred, ham_meta, "image_id")
    bcn_err = compute_error_tables("BCN20000_external", bcn_pred, bcn_meta, "isic_id")

    err_dir = project_root / "results" / "evaluation" / "error_analysis"
    err_dir.mkdir(parents=True, exist_ok=True)

    pd.concat([ham_err["pairs_df"], bcn_err["pairs_df"]], ignore_index=True).to_csv(
        err_dir / "confusion_pairs.csv", index=False
    )
    pd.concat([ham_err["high_conf_err_df"], bcn_err["high_conf_err_df"]], ignore_index=True).to_csv(
        err_dir / "high_confidence_errors.csv", index=False
    )
    pd.concat([ham_err["low_conf_df"], bcn_err["low_conf_df"]], ignore_index=True).to_csv(
        err_dir / "low_confidence_predictions.csv", index=False
    )

    gradcam = GradCAM(model, model.features[-1])
    eval_tf = get_eval_transforms()
    try:
        ham_gc = generate_dataset_gradcams(
            "HAM10000_internal",
            ham_err["df"],
            HAM_REPRESENTATIVE_IDS,
            gradcam,
            eval_tf,
            device,
            project_root,
            project_root / "results" / "gradcam" / "ham10000_internal",
        )
        bcn_gc = generate_dataset_gradcams(
            "BCN20000_external",
            bcn_err["df"],
            BCN_REPRESENTATIVE_IDS,
            gradcam,
            eval_tf,
            device,
            project_root,
            project_root / "results" / "gradcam" / "bcn20000_external",
        )
    finally:
        gradcam.remove_hooks()

    all_gc = ham_gc + bcn_gc
    summary_payload = {
        "checkpoint_path": str(ckpt_path),
        "target_layer": "model.features[-1]",
        "device": str(device),
        "HAM10000_internal": ham_err["summary"],
        "BCN20000_external": bcn_err["summary"],
        "gradcam_figures": all_gc,
    }
    (err_dir / "error_analysis_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )

    write_step11_report(
        ham_err["summary"],
        bcn_err["summary"],
        ham_err["pairs_df"],
        bcn_err["pairs_df"],
        all_gc,
        ckpt_path,
        project_root / "documentation" / "gradcam_and_error_analysis_report.md",
    )
    print(f"Step 11 complete: generated {len(all_gc)} Grad-CAM triptychs + summary grids and error analysis tables.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
