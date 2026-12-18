"""Step 9: HAM10000 Internal Test Evaluation for EXP-01 through EXP-08.

Evaluates all eight best_model.pt checkpoints sequentially on
datasets/splits/ham10000_test.csv (n=1,467) using deterministic preprocessing
and Apple Silicon MPS acceleration. Never accesses BCN20000 or modifies
training checkpoints.
"""

from __future__ import annotations

import gc
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.augmentation import SkinLesionDataset
from src.data.label_mapping import CANONICAL_CLASSES
from src.evaluation.metrics import compute_full_metrics, plot_confusion_matrix, run_inference
from src.models.architectures import build_model, get_device
from src.training.engine import load_checkpoint
from src.training.training_config import generate_all_training_configs


def _clear_cache(device: torch.device) -> None:
    if device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def write_internal_eval_report(rows: list[dict[str, Any]], report_path: Path) -> None:
    """Write comprehensive Markdown report for HAM10000 internal test evaluation."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    sorted_rows = sorted(rows, key=lambda r: r["macro_f1"], reverse=True)
    best = sorted_rows[0]

    lines = [
        "# Step 9: HAM10000 Internal Test Evaluation Report",
        "",
        "- **Dataset:** `datasets/splits/ham10000_test.csv` (`1,467` unseen images, `0` lesion overlap with train/val)",
        "- **Canonical Classes (`0`–`6`):** `akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`",
        f"- **Device:** `{rows[0]['device']}` | **Batch Size:** `16` | **Evaluated At (UTC):** `{rows[0]['evaluated_at_utc']}`",
        "",
        "## 1. Overall Internal Test Comparison (Ranked by Macro F1)",
        "| Rank | ID | Model | Strategy | Accuracy | Macro F1 | Balanced Acc | Macro Prec | Macro Rec | Macro ROC-AUC |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, r in enumerate(sorted_rows, start=1):
        auc_str = f"{r['macro_roc_auc_ovr']:.4f}" if r["macro_roc_auc_ovr"] is not None else "undefined"
        lines.append(
            f"| {rank} | {r['experiment_id']} | {r['model_name']} | {r['imbalance_strategy']} | "
            f"{r['accuracy']:.4f} | {r['macro_f1']:.4f} | {r['balanced_accuracy']:.4f} | "
            f"{r['precision_macro']:.4f} | {r['recall_macro']:.4f} | {auc_str} |"
        )

    lines.extend([
        "",
        "## 2. Per-Class F1-Score Across Experiments",
        "| ID | `akiec` (44) | `bcc` (71) | `bkl` (172) | `df` (15) | `mel` (172) | `nv` (971) | `vasc` (22) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in sorted_rows:
        pc = r["per_class"]
        lines.append(
            f"| {r['experiment_id']} | "
            + " | ".join(f"{pc[c]['f1']:.4f}" for c in CANONICAL_CLASSES)
            + " |"
        )

    lines.extend([
        "",
        "## 3. Top Internal Test Model Summary",
        f"- **Top by Macro F1:** `{best['experiment_id']}` (`{best['model_name']}` + `{best['imbalance_strategy']}`)",
        f"- **Macro F1:** `{best['macro_f1']:.4f}` | **Balanced Accuracy:** `{best['balanced_accuracy']:.4f}` | "
        f"**Accuracy:** `{best['accuracy']:.4f}` | **Macro ROC-AUC:** `{best['macro_roc_auc_ovr']:.4f}`",
        f"- **Checkpoint:** `{best['checkpoint_path']}`",
    ])
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    test_csv = project_root / "datasets" / "splits" / "ham10000_test.csv"
    test_df = pd.read_csv(test_csv)
    assert len(test_df) == 1467, f"Expected 1467 test rows, got {len(test_df)}"
    assert int(test_df["processed_image_path"].str.contains("BCN20000", case=False).sum()) == 0

    device = get_device()
    test_ds = SkinLesionDataset(test_csv, project_root=project_root, is_train=False)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=0)

    configs = generate_all_training_configs(project_root)
    eval_root = project_root / "results" / "evaluation"
    cm_root = project_root / "results" / "confusion_matrices"
    eval_root.mkdir(parents=True, exist_ok=True)
    cm_root.mkdir(parents=True, exist_ok=True)

    comparison_rows: list[dict[str, Any]] = []
    full_records: list[dict[str, Any]] = []

    for cfg in configs:
        ckpt_path = cfg.checkpoint_dir / "best_model.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing best checkpoint: {ckpt_path}")

        model = build_model(cfg.model_name, num_classes=cfg.num_classes, pretrained=False).to(device)
        ckpt_meta = load_checkpoint(ckpt_path, model, optimizer=None, map_location=device)

        y_true, y_pred, probs = run_inference(model, test_loader, device)

        # Strict verification checks
        assert len(y_true) == 1467 and len(y_pred) == 1467 and probs.shape == (1467, 7)
        assert np.array_equal(y_true, test_df["label_idx"].to_numpy(dtype=int)), "Order mismatch with test CSV"
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-4), "Probabilities do not sum to 1"

        metrics = compute_full_metrics(y_true, y_pred, probs, class_names=CANONICAL_CLASSES)
        cm_total = sum(sum(row) for row in metrics["confusion_matrix"])
        assert cm_total == 1467, f"Confusion matrix total {cm_total} != 1467"

        exp_eval_dir = eval_root / cfg.experiment_slug
        exp_eval_dir.mkdir(parents=True, exist_ok=True)

        # Save predictions.csv
        pred_df = pd.DataFrame({
            "image_id": test_df["image_id"].astype(str),
            "true_label": [CANONICAL_CLASSES[i] for i in y_true],
            "true_label_idx": y_true,
            "predicted_label": [CANONICAL_CLASSES[i] for i in y_pred],
            "predicted_label_idx": y_pred,
        })
        for idx, cls_name in enumerate(CANONICAL_CLASSES):
            pred_df[f"prob_{cls_name}"] = probs[:, idx]
        pred_df.to_csv(exp_eval_dir / "predictions.csv", index=False)

        evaluated_at = datetime.now(timezone.utc).isoformat()
        record = {
            "experiment_id": cfg.experiment_id,
            "experiment_slug": cfg.experiment_slug,
            "model_name": cfg.model_name,
            "imbalance_strategy": cfg.imbalance_strategy,
            "checkpoint_path": str(ckpt_path),
            "checkpoint_epoch": int(ckpt_meta.get("epoch", -1)),
            "class_order": list(CANONICAL_CLASSES),
            "sample_count": len(y_true),
            "device": str(device),
            "evaluated_at_utc": evaluated_at,
            **metrics,
        }
        (exp_eval_dir / "metrics.json").write_text(json.dumps(record, indent=2), encoding="utf-8")

        cm_title = f"{cfg.experiment_id} ({cfg.model_name} + {cfg.imbalance_strategy}) - HAM10000 Test"
        plot_confusion_matrix(
            metrics["confusion_matrix"],
            CANONICAL_CLASSES,
            title=cm_title,
            output_path=exp_eval_dir / "confusion_matrix.png",
        )
        plot_confusion_matrix(
            metrics["confusion_matrix"],
            CANONICAL_CLASSES,
            title=cm_title,
            output_path=cm_root / f"{cfg.experiment_slug}_confusion_matrix.png",
        )

        full_records.append(record)
        comparison_rows.append({
            "experiment_id": cfg.experiment_id,
            "experiment_slug": cfg.experiment_slug,
            "model_name": cfg.model_name,
            "imbalance_strategy": cfg.imbalance_strategy,
            "checkpoint_epoch": record["checkpoint_epoch"],
            "sample_count": record["sample_count"],
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "precision_macro": metrics["precision_macro"],
            "recall_macro": metrics["recall_macro"],
            "macro_roc_auc_ovr": metrics["macro_roc_auc_ovr"],
            "checkpoint_path": str(ckpt_path),
            "device": str(device),
            "evaluated_at_utc": evaluated_at,
        })

        print(
            f"[{cfg.experiment_id}] acc={metrics['accuracy']:.4f} "
            f"macro_f1={metrics['macro_f1']:.4f} bal_acc={metrics['balanced_accuracy']:.4f} "
            f"roc_auc={metrics['macro_roc_auc_ovr']:.4f}",
            flush=True,
        )

        del model
        gc.collect()
        _clear_cache(device)

    comp_df = pd.DataFrame(comparison_rows)
    comp_df.to_csv(eval_root / "internal_test_comparison.csv", index=False)
    (eval_root / "internal_test_comparison.json").write_text(
        json.dumps(full_records, indent=2), encoding="utf-8"
    )
    write_internal_eval_report(
        full_records, project_root / "documentation" / "internal_test_evaluation_report.md"
    )
    print("Step 9 internal test evaluation completed for all 8 experiments.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
