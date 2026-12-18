"""Step 10: External Evaluation of EXP-03 on BCN20000 (n = 16,284).

Evaluates ONLY the selected EXP-03 best_model.pt checkpoint
(EfficientNet-B0 + Weighted Random Sampling) on
datasets/splits/bcn20000_external_test.csv using deterministic preprocessing
and Apple Silicon MPS acceleration.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from src.data.augmentation import SkinLesionDataset
from src.data.label_mapping import CANONICAL_CLASSES
from src.evaluation.metrics import compute_full_metrics, plot_confusion_matrix, run_inference
from src.models.architectures import build_model, get_device
from src.training.engine import load_checkpoint


def write_external_report(
    ext_record: dict[str, Any],
    int_record: dict[str, Any],
    report_path: Path,
) -> None:
    """Write Step 10 external evaluation and cross-dataset generalization report."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Step 10: External Evaluation Report on BCN20000 (`EXP-03`)",
        "",
        "- **Selected Model:** `EXP-03` (`efficientnet_b0` + `weighted_random_sampling`)",
        f"- **Checkpoint:** `{ext_record['checkpoint_path']}` (epoch `{ext_record['checkpoint_epoch']}`)",
        "- **External Dataset:** `datasets/splits/bcn20000_external_test.csv` (`16,284` mapped images)",
        f"- **Device:** `{ext_record['device']}` | **Batch Size:** `16` | **Evaluated At (UTC):** `{ext_record['evaluated_at_utc']}`",
        "",
        "## 1. Cross-Dataset Generalization Summary (HAM10000 Internal Test vs. BCN20000 External Test)",
        "| Metric | HAM10000 Internal Test (`n = 1,467`) | BCN20000 External Test (`n = 16,284`) | Difference (Ext − Int) |",
        "| --- | ---: | ---: | ---: |",
    ]
    metric_keys = [
        ("Accuracy", "accuracy"),
        ("Macro F1", "macro_f1"),
        ("Balanced Accuracy", "balanced_accuracy"),
        ("Macro Precision", "precision_macro"),
        ("Macro Recall", "recall_macro"),
        ("Macro ROC-AUC (OvR)", "macro_roc_auc_ovr"),
    ]
    for label, key in metric_keys:
        v_int = float(int_record[key])
        v_ext = float(ext_record[key])
        diff = v_ext - v_int
        lines.append(f"| {label} | {v_int:.4f} | {v_ext:.4f} | {diff:+.4f} |")

    lines.extend([
        "",
        "## 2. Per-Class Performance Comparison",
        "| Class | HAM Support | HAM F1 | HAM Recall | BCN Support | BCN Prec | BCN Recall | BCN F1 | BCN ROC-AUC |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for cls_name in CANONICAL_CLASSES:
        hi = int_record["per_class"][cls_name]
        be = ext_record["per_class"][cls_name]
        auc_s = f"{be['roc_auc_ovr']:.4f}" if be["roc_auc_ovr"] is not None else "undefined"
        lines.append(
            f"| `{cls_name}` | {hi['support']:,} | {hi['f1']:.4f} | {hi['recall']:.4f} | "
            f"{be['support']:,} | {be['precision']:.4f} | {be['recall']:.4f} | "
            f"{be['f1']:.4f} | {auc_s} |"
        )

    lines.extend([
        "",
        "## 3. Domain Shift & Methodological Limitations",
        "1. **Class-Prior Shift:** HAM10000 training is dominated by `nv` (`67.55%`) with `10.88%` `mel` and `5.10%` `bcc`, whereas BCN20000 mapped external test has `34.68%` `nv` (`5,647`), `24.58%` `mel` (`4,003`), and `22.57%` `bcc` (`3,676`).",
        "2. **Acquisition & Institutional Shift:** HAM10000 (`600 × 450` native, Vienna/Queensland) vs. BCN20000 (`1024 × 1024` native, single-center Hospital Clínic Barcelona, including lesions exceeding the dermoscope aperture).",
        "3. **Anatomical-Site Shift:** BCN20000 includes `617` special-site lesions (`558` `acral palms or soles`, `59` `oral or genital`) and `4,148` `Head and neck` lesions.",
        "4. **BKL Label Mapping Limitation:** `bkl` (`1,551`) combines `Seborrheic keratosis` (`1,268`) and `Solar lentigo` (`283`) to match HAM10000's `bkl` definition (Tschandl et al., 2018).",
        "5. **Closed-Set Exclusions:** `1,156` unlabeled BCN20000 images and `1,506` out-of-taxonomy/metastatic images (`633` `Melanoma metastasis`, `559` `Squamous cell carcinoma, NOS`, `314` `Scar`) are excluded from 7-class evaluation.",
    ])
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    bcn_csv = project_root / "datasets" / "splits" / "bcn20000_external_test.csv"
    bcn_df = pd.read_csv(bcn_csv)
    assert len(bcn_df) == 16284, f"Expected 16284 rows, got {len(bcn_df)}"

    ckpt_path = (
        project_root
        / "models"
        / "efficientnet_b0"
        / "EXP-03_efficientnet_b0_weighted_sampling"
        / "best_model.pt"
    )
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing EXP-03 checkpoint: {ckpt_path}")

    device = get_device()
    ds = SkinLesionDataset(bcn_csv, project_root=project_root, is_train=False)
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)

    model = build_model("efficientnet_b0", num_classes=7, pretrained=False).to(device)
    ckpt_meta = load_checkpoint(ckpt_path, model, optimizer=None, map_location=device)

    y_true, y_pred, probs = run_inference(model, loader, device)

    assert len(y_true) == 16284 and len(y_pred) == 16284 and probs.shape == (16284, 7)
    assert np.array_equal(y_true, bcn_df["label_idx"].to_numpy(dtype=int)), "Order mismatch with BCN20000 CSV"
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-4), "Probabilities do not sum to 1"

    metrics = compute_full_metrics(y_true, y_pred, probs, class_names=CANONICAL_CLASSES)
    cm_total = sum(sum(row) for row in metrics["confusion_matrix"])
    assert cm_total == 16284, f"Confusion matrix total {cm_total} != 16284"
    assert metrics["roc_auc_defined_classes"] == 7, "Expected all 7 classes defined for ROC-AUC"

    out_dir = project_root / "results" / "evaluation" / "EXP-03_bcn20000_external"
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_df = pd.DataFrame({
        "image_id": bcn_df["isic_id"].astype(str),
        "true_label": [CANONICAL_CLASSES[i] for i in y_true],
        "predicted_label": [CANONICAL_CLASSES[i] for i in y_pred],
    })
    for idx, cls_name in enumerate(CANONICAL_CLASSES):
        pred_df[f"prob_{cls_name}"] = probs[:, idx]
    pred_df.to_csv(out_dir / "predictions.csv", index=False)

    evaluated_at = datetime.now(timezone.utc).isoformat()
    record = {
        "experiment_id": "EXP-03",
        "model_name": "efficientnet_b0",
        "imbalance_strategy": "weighted_random_sampling",
        "dataset": "BCN20000_external_test",
        "checkpoint_path": str(ckpt_path),
        "checkpoint_epoch": int(ckpt_meta.get("epoch", -1)),
        "class_order": list(CANONICAL_CLASSES),
        "sample_count": len(y_true),
        "device": str(device),
        "evaluated_at_utc": evaluated_at,
        **metrics,
    }
    (out_dir / "metrics.json").write_text(json.dumps(record, indent=2), encoding="utf-8")

    cm_title = "EXP-03 (efficientnet_b0 + weighted_random_sampling) - BCN20000 External"
    plot_confusion_matrix(
        metrics["confusion_matrix"],
        CANONICAL_CLASSES,
        title=cm_title,
        output_path=out_dir / "confusion_matrix.png",
    )
    plot_confusion_matrix(
        metrics["confusion_matrix"],
        CANONICAL_CLASSES,
        title=cm_title,
        output_path=project_root / "results" / "confusion_matrices" / "EXP-03_bcn20000_external.png",
    )

    int_metrics_path = (
        project_root
        / "results"
        / "evaluation"
        / "EXP-03_efficientnet_b0_weighted_sampling"
        / "metrics.json"
    )
    int_record = json.loads(int_metrics_path.read_text(encoding="utf-8"))
    write_external_report(
        record,
        int_record,
        project_root / "documentation" / "external_evaluation_report.md",
    )

    print(
        f"[EXP-03 BCN20000] n={len(y_true)} acc={metrics['accuracy']:.4f} "
        f"macro_f1={metrics['macro_f1']:.4f} bal_acc={metrics['balanced_accuracy']:.4f} "
        f"prec={metrics['precision_macro']:.4f} rec={metrics['recall_macro']:.4f} "
        f"roc_auc={metrics['macro_roc_auc_ovr']:.4f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
