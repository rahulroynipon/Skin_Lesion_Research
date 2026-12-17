# Step 8.3: PyTorch Training Engine Report

**Implementation:** `src/training/engine.py`  
**Reused Modules:** `src/models/architectures.py`, `src/training/training_config.py`, `src/training/configs.py`, `src/training/imbalance.py`, `src/data/augmentation.py`

---

## 1. Training Engine Architecture & Workflow

`src/training/engine.py` provides one unified, config-driven training engine for all 8 experiments (`EXP-01` through `EXP-08`):
- `calculate_classification_metrics(y_true, y_pred, num_classes=7)`: Computes `accuracy`, `precision_macro`, `recall_macro`, `macro_f1`, and `balanced_accuracy` across all 7 classes with `zero_division=0`.
- `train_one_epoch(...)`: Runs `model.train()`, moves batches to device, performs `optimizer.zero_grad(set_to_none=True)`, forward pass, loss, backward pass, and `optimizer.step()`, then clears MPS/CUDA cache.
- `validate_one_epoch(...)`: Runs `model.eval()` under `torch.no_grad()` on deterministic validation transforms.
- `save_checkpoint(...)` & `load_checkpoint(...)`: Saves/restores `model_state_dict`, `optimizer_state_dict`, `epoch`, `best_val_macro_f1`, `experiment_id`, `model_name`, `imbalance_strategy`, `seed`, and serialized `TrainingConfig`.
- `train_model(...)`: Orchestrates `AdamW`, `ReduceLROnPlateau` (`mode="max"`, `factor=0.5`, `patience=3`, monitoring `val_macro_f1`), early stopping (`patience=7`), `best_model.pt` + `last_checkpoint.pt` saving, and epoch-wise `training_history.csv` logging.

---

## 2. Pipeline Verification Smoke Test (Non-Research Verification Run)

> **Note:** This 1-epoch smoke test is strictly a pipeline verification test on a small subset, **not** a research experiment.

- **Configuration:** `EXP-01` (`efficientnet_b0`, `baseline`), `64` HAM10000 training samples, `32` HAM10000 validation samples, `batch_size=16`, `max_epochs=1`, `device=mps`.
- **Execution & Timing:** Completed in `11.0s` on `mps` with exit code `0`.
- **Observed Smoke-Test Output:**
  - `train_loss=1.9138`, `val_loss=2.0029`, `val_macro_f1=0.0657`, `lr=1.00e-04`
  - `best_model.pt` and `last_checkpoint.pt` saved under `models/efficientnet_b0/EXP-01_efficientnet_b0_baseline/_smoke_test/` and verified via `load_checkpoint()` round-trip.
  - `training_history.csv` generated with all 16 columns (`epoch`, `train_loss`, `val_loss`, `train_accuracy`, `val_accuracy`, `train_macro_f1`, `val_macro_f1`, `train_precision_macro`, `val_precision_macro`, `train_recall_macro`, `val_recall_macro`, `train_balanced_accuracy`, `val_balanced_accuracy`, `learning_rate`, `epoch_duration_sec`, `is_best`).
- **Data Integrity:** Only `ham10000_train.csv` and `ham10000_validation.csv` were accessed; zero BCN20000 or internal test data was touched.
- **Observed Warnings / Limitations:** `sklearn.metrics.balanced_accuracy_score` emits a `UserWarning: y_pred contains classes not in y_true` when a tiny 32-sample subset does not contain all 7 classes; this does not occur on the full 1,542-sample validation set.
