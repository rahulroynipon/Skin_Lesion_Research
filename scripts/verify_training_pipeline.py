"""Step 8.4: Comprehensive Verification of All 8 Training Experiments.

Runs controlled 1-epoch mini-tests on small HAM10000 subsets for EXP-01..EXP-08
without modifying dataset splits or overwriting _smoke_test results.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

from src.data.augmentation import SkinLesionDataset
from src.models.architectures import build_model, get_device
from src.training.configs import build_experiment_components
from src.training.engine import load_checkpoint, train_model
from src.training.imbalance import FocalLoss
from src.training.training_config import TrainingConfig, generate_all_training_configs


def verify_split_integrity(project_root: Path) -> dict[str, Any]:
    """Confirm zero lesion_id leakage and zero BCN20000 contamination."""
    splits = project_root / "datasets" / "splits"
    tr = pd.read_csv(splits / "ham10000_train.csv")
    va = pd.read_csv(splits / "ham10000_validation.csv")
    te = pd.read_csv(splits / "ham10000_test.csv")

    tr_l = set(tr["lesion_id"].astype(str))
    va_l = set(va["lesion_id"].astype(str))
    te_l = set(te["lesion_id"].astype(str))

    return {
        "train_rows": len(tr),
        "val_rows": len(va),
        "test_rows": len(te),
        "lesion_overlap_train_val": len(tr_l & va_l),
        "lesion_overlap_train_test": len(tr_l & te_l),
        "lesion_overlap_val_test": len(va_l & te_l),
        "train_has_bcn": int(tr["processed_image_path"].str.contains("BCN20000", case=False).sum()),
        "val_has_bcn": int(va["processed_image_path"].str.contains("BCN20000", case=False).sum()),
    }


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    device = get_device()
    print(f"Active device: {device} (mps_built={torch.backends.mps.is_built()}, mps_avail={torch.backends.mps.is_available()})")

    integrity = verify_split_integrity(project_root)
    assert integrity["lesion_overlap_train_val"] == 0
    assert integrity["lesion_overlap_train_test"] == 0
    assert integrity["lesion_overlap_val_test"] == 0
    assert integrity["train_has_bcn"] == 0 and integrity["val_has_bcn"] == 0
    print("Split integrity verified:", integrity)

    configs = generate_all_training_configs(project_root)
    assert len(configs) == 8

    results: list[dict[str, Any]] = []
    for cfg in configs:
        # Use isolated _pipeline_verify directories so _smoke_test and real dirs stay untouched
        verify_cfg = TrainingConfig(
            experiment_id=cfg.experiment_id,
            experiment_slug=cfg.experiment_slug,
            model_name=cfg.model_name,
            imbalance_strategy=cfg.imbalance_strategy,
            image_size=cfg.image_size,
            num_classes=cfg.num_classes,
            batch_size=cfg.batch_size,
            epochs=cfg.epochs,
            optimizer_name=cfg.optimizer_name,
            learning_rate=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
            scheduler_name=cfg.scheduler_name,
            scheduler_mode=cfg.scheduler_mode,
            scheduler_monitor=cfg.scheduler_monitor,
            scheduler_factor=cfg.scheduler_factor,
            scheduler_patience=cfg.scheduler_patience,
            early_stopping_patience=cfg.early_stopping_patience,
            early_stopping_monitor=cfg.early_stopping_monitor,
            focal_gamma=cfg.focal_gamma,
            seed=cfg.seed,
            num_workers=cfg.num_workers,
            device=cfg.device,
            train_csv=cfg.train_csv,
            val_csv=cfg.val_csv,
            checkpoint_dir=cfg.checkpoint_dir / "_pipeline_verify",
            log_dir=cfg.log_dir / "_pipeline_verify",
        )

        comp = build_experiment_components(verify_cfg.to_experiment_config(), project_root)
        # Verify strategy isolation
        if cfg.imbalance_strategy == "weighted_random_sampling":
            assert isinstance(comp["train_loader"].sampler, WeightedRandomSampler)
            assert comp["criterion"].weight is None
        elif cfg.imbalance_strategy == "class_weighted_loss":
            assert comp["criterion"].weight is not None
        elif cfg.imbalance_strategy == "focal_loss":
            assert isinstance(comp["criterion"], FocalLoss)
        else:
            assert comp["criterion"].weight is None

        train_ds = SkinLesionDataset(cfg.train_csv, project_root=project_root, is_train=True)
        val_ds = SkinLesionDataset(cfg.val_csv, project_root=project_root, is_train=False)
        mini_train = DataLoader(Subset(train_ds, list(range(32))), batch_size=16, shuffle=True, num_workers=0)
        mini_val = DataLoader(Subset(val_ds, list(range(16))), batch_size=16, shuffle=False, num_workers=0)

        out = train_model(
            config=verify_cfg,
            project_root=project_root,
            train_loader=mini_train,
            val_loader=mini_val,
            criterion=comp["criterion"],
            max_epochs=1,
            smoke_test=False,
        )

        # Verify checkpoint save & resume load
        probe_model = build_model(cfg.model_name, num_classes=7, pretrained=False)
        probe_opt = torch.optim.AdamW(probe_model.parameters(), lr=cfg.learning_rate)
        ckpt = load_checkpoint(Path(out["last_checkpoint_path"]), probe_model, probe_opt, map_location="cpu")
        assert ckpt["experiment_id"] == cfg.experiment_id
        assert ckpt["model_name"] == cfg.model_name
        assert ckpt["imbalance_strategy"] == cfg.imbalance_strategy
        assert Path(out["best_checkpoint_path"]).exists()
        assert Path(out["history_csv_path"]).exists()

        mps_alloc_mb = (
            round(torch.mps.current_allocated_memory() / (1024 ** 2), 2)
            if device.type == "mps" and hasattr(torch.mps, "current_allocated_memory")
            else None
        )

        results.append({
            "experiment_id": cfg.experiment_id,
            "model_name": cfg.model_name,
            "imbalance_strategy": cfg.imbalance_strategy,
            "criterion": type(comp["criterion"]).__name__,
            "device": out["device"],
            "train_loss": out["history"][0]["train_loss"],
            "val_loss": out["history"][0]["val_loss"],
            "val_macro_f1": out["history"][0]["val_macro_f1"],
            "epoch_sec": out["history"][0]["epoch_duration_sec"],
            "mps_alloc_mb": mps_alloc_mb,
            "checkpoint_ok": True,
            "history_csv_ok": True,
        })

    out_json = project_root / "results" / "dataset_reports" / "pipeline_verification_summary.json"
    out_json.write_text(json.dumps({"integrity": integrity, "experiments": results}, indent=2), encoding="utf-8")
    print(f"Verified all {len(results)} experiments successfully. Summary saved to {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
