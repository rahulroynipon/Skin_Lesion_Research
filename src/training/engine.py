"""Step 8.3: Reusable PyTorch Training Engine for All 8 Experiments.

Supports EfficientNet-B0 and ResNet50 across all four imbalance strategies
(baseline, class_weighted_loss, weighted_random_sampling, focal_loss) with
Apple Silicon MPS / CPU fallback, ReduceLROnPlateau, early stopping, best/last
checkpointing, and epoch-wise CSV history logging.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from src.models.architectures import build_model, get_device
from src.training.configs import build_experiment_components, set_global_seed
from src.training.training_config import TrainingConfig


def calculate_classification_metrics(
    y_true: list[int],
    y_pred: list[int],
    num_classes: int = 7,
) -> dict[str, float]:
    """Compute multi-class accuracy, macro P/R/F1, and balanced accuracy."""
    labels = list(range(num_classes))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def _clear_device_cache(device: torch.device) -> None:
    if device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    num_classes: int = 7,
) -> dict[str, float]:
    """Run one training epoch and return loss + classification metrics."""
    model.train()
    running_loss = 0.0
    total_samples = 0
    all_targets: list[int] = []
    all_preds: list[int] = []

    for images, targets in loader:
        images = images.to(device, non_blocking=False)
        targets = targets.to(device, non_blocking=False)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        running_loss += float(loss.item()) * batch_size
        total_samples += batch_size

        preds = torch.argmax(logits, dim=1)
        all_targets.extend(targets.detach().cpu().tolist())
        all_preds.extend(preds.detach().cpu().tolist())

    _clear_device_cache(device)
    metrics = calculate_classification_metrics(all_targets, all_preds, num_classes=num_classes)
    metrics["loss"] = running_loss / max(total_samples, 1)
    return metrics


def validate_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int = 7,
) -> dict[str, float]:
    """Run one deterministic validation epoch and return loss + metrics."""
    model.eval()
    running_loss = 0.0
    total_samples = 0
    all_targets: list[int] = []
    all_preds: list[int] = []

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device, non_blocking=False)
            targets = targets.to(device, non_blocking=False)

            logits = model(images)
            loss = criterion(logits, targets)

            batch_size = targets.size(0)
            running_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            preds = torch.argmax(logits, dim=1)
            all_targets.extend(targets.detach().cpu().tolist())
            all_preds.extend(preds.detach().cpu().tolist())

    _clear_device_cache(device)
    metrics = calculate_classification_metrics(all_targets, all_preds, num_classes=num_classes)
    metrics["loss"] = running_loss / max(total_samples, 1)
    return metrics


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_val_macro_f1: float,
    config: TrainingConfig,
) -> Path:
    """Save model/optimizer state and full experiment provenance."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "best_val_macro_f1": float(best_val_macro_f1),
        "experiment_id": config.experiment_id,
        "model_name": config.model_name,
        "imbalance_strategy": config.imbalance_strategy,
        "seed": config.seed,
        "training_config": config.to_serializable_dict(),
    }
    torch.save(payload, path)
    return path


def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str | torch.device | None = None,
) -> dict[str, Any]:
    """Load checkpoint into model (and optionally optimizer) and return metadata."""
    checkpoint = torch.load(path, map_location=map_location or "cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint


def train_model(
    config: TrainingConfig,
    project_root: Path,
    train_loader: DataLoader | None = None,
    val_loader: DataLoader | None = None,
    criterion: nn.Module | None = None,
    max_epochs: int | None = None,
    smoke_test: bool = False,
    resume: bool = True,
) -> dict[str, Any]:
    """Execute training + validation loop with early stopping, resume, and ReduceLROnPlateau."""
    set_global_seed(config.seed)
    device = get_device()
    if str(device) != config.device:
        raise RuntimeError(
            f"Device mismatch for {config.experiment_id}: expected {config.device!r}, got {str(device)!r}. "
            "Refusing to silently switch devices."
        )

    if train_loader is None or val_loader is None or criterion is None:
        comp = build_experiment_components(config.to_experiment_config(), project_root)
        train_loader = comp["train_loader"]
        val_loader = comp["val_loader"]
        criterion = comp["criterion"]

    criterion = criterion.to(device)
    model = build_model(
        config.model_name,
        num_classes=config.num_classes,
        pretrained=True,
    ).to(device)

    optimizer = AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode=config.scheduler_mode,
        factor=config.scheduler_factor,
        patience=config.scheduler_patience,
    )

    ckpt_dir = config.checkpoint_dir / "_smoke_test" if smoke_test else config.checkpoint_dir
    log_dir = config.log_dir / "_smoke_test" if smoke_test else config.log_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    best_ckpt_path = ckpt_dir / "best_model.pt"
    last_ckpt_path = ckpt_dir / "last_checkpoint.pt"
    history_csv_path = log_dir / "training_history.csv"
    summary_json_path = log_dir / "experiment_summary.json"

    epochs_to_run = max_epochs if max_epochs is not None else config.epochs
    best_val_macro_f1 = -1.0
    best_epoch = 0
    start_epoch = 1
    epochs_without_improvement = 0
    stopped_early = False
    history_rows: list[dict[str, Any]] = []

    if resume and not smoke_test and last_ckpt_path.exists() and history_csv_path.exists():
        ckpt = load_checkpoint(last_ckpt_path, model, optimizer, map_location=device)
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_macro_f1 = float(ckpt["best_val_macro_f1"])
        history_rows = pd.read_csv(history_csv_path).to_dict(orient="records")
        for r in history_rows:
            if r.get("is_best"):
                best_epoch = int(r["epoch"])
        epochs_without_improvement = max(0, (start_epoch - 1) - best_epoch)
        for r in history_rows:
            scheduler.step(float(r["val_macro_f1"]))
        print(
            f"[{config.experiment_id}] Resuming from epoch {start_epoch} "
            f"(best_epoch={best_epoch}, best_val_macro_f1={best_val_macro_f1:.4f}).",
            flush=True,
        )

    exp_start_time = time.time()
    try:
        for epoch in range(start_epoch, epochs_to_run + 1):
            t0 = time.time()
            train_metrics = train_one_epoch(
                model, train_loader, criterion, optimizer, device, num_classes=config.num_classes
            )
            val_metrics = validate_one_epoch(
                model, val_loader, criterion, device, num_classes=config.num_classes
            )
            epoch_duration = time.time() - t0
            current_lr = float(optimizer.param_groups[0]["lr"])

            scheduler.step(val_metrics["macro_f1"])

            improved = val_metrics["macro_f1"] > best_val_macro_f1
            if improved:
                best_val_macro_f1 = val_metrics["macro_f1"]
                best_epoch = epoch
                epochs_without_improvement = 0
                save_checkpoint(best_ckpt_path, model, optimizer, epoch, best_val_macro_f1, config)
            else:
                epochs_without_improvement += 1

            save_checkpoint(last_ckpt_path, model, optimizer, epoch, best_val_macro_f1, config)

            row = {
                "epoch": epoch,
                "train_loss": round(train_metrics["loss"], 6),
                "val_loss": round(val_metrics["loss"], 6),
                "train_accuracy": round(train_metrics["accuracy"], 6),
                "val_accuracy": round(val_metrics["accuracy"], 6),
                "train_macro_f1": round(train_metrics["macro_f1"], 6),
                "val_macro_f1": round(val_metrics["macro_f1"], 6),
                "train_precision_macro": round(train_metrics["precision_macro"], 6),
                "val_precision_macro": round(val_metrics["precision_macro"], 6),
                "train_recall_macro": round(train_metrics["recall_macro"], 6),
                "val_recall_macro": round(val_metrics["recall_macro"], 6),
                "train_balanced_accuracy": round(train_metrics["balanced_accuracy"], 6),
                "val_balanced_accuracy": round(val_metrics["balanced_accuracy"], 6),
                "learning_rate": current_lr,
                "epoch_duration_sec": round(epoch_duration, 3),
                "is_best": improved,
            }
            history_rows.append(row)
            pd.DataFrame(history_rows).to_csv(history_csv_path, index=False)

            print(
                f"[{config.experiment_id}{'|SMOKE' if smoke_test else ''}] "
                f"Epoch {epoch}/{epochs_to_run} | "
                f"train_loss={row['train_loss']:.4f} val_loss={row['val_loss']:.4f} "
                f"val_macro_f1={row['val_macro_f1']:.4f} lr={current_lr:.2e} "
                f"({epoch_duration:.1f}s)",
                flush=True,
            )

            if epochs_without_improvement >= config.early_stopping_patience:
                stopped_early = True
                print(
                    f"[{config.experiment_id}] Early stopping triggered at epoch {epoch} "
                    f"(patience={config.early_stopping_patience}).",
                    flush=True,
                )
                break
    except RuntimeError as exc:
        if "MPS" in str(exc) or "out of memory" in str(exc).lower():
            _clear_device_cache(device)
            gc.collect()
            raise RuntimeError(
                f"Memory error on device={device} during {config.experiment_id}: {exc}"
            ) from exc
        raise

    total_duration_sec = round(sum(float(r["epoch_duration_sec"]) for r in history_rows), 3)
    best_row = next((r for r in history_rows if int(r["epoch"]) == best_epoch), history_rows[-1] if history_rows else {})
    summary = {
        "experiment_id": config.experiment_id,
        "experiment_slug": config.experiment_slug,
        "model_name": config.model_name,
        "imbalance_strategy": config.imbalance_strategy,
        "device": str(device),
        "smoke_test": smoke_test,
        "status": "completed",
        "epochs_completed": len(history_rows),
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(float(best_val_macro_f1), 6),
        "best_val_accuracy": best_row.get("val_accuracy"),
        "best_val_precision_macro": best_row.get("val_precision_macro"),
        "best_val_recall_macro": best_row.get("val_recall_macro"),
        "best_val_balanced_accuracy": best_row.get("val_balanced_accuracy"),
        "total_duration_sec": total_duration_sec,
        "stopped_early": stopped_early,
        "best_checkpoint_path": str(best_ckpt_path),
        "last_checkpoint_path": str(last_ckpt_path),
        "history_csv_path": str(history_csv_path),
    }
    if not smoke_test:
        summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return {**summary, "history": history_rows}
