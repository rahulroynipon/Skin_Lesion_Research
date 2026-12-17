# Step 8.2: Training Pipeline Configuration Report

**Implementation:** `src/training/training_config.py` (reusing `src/models/architectures.py`, `src/training/imbalance.py`, `src/training/configs.py`, and `src/data/augmentation.py`).

---

## 1. Hardware Configuration

- **Target Machine:** MacBook Air M4 (10-core CPU, 10-core GPU, 16 GB unified memory)
- **Device Selection:** `get_device()` from `src/models/architectures.py` -> verified **`mps`** (Apple Silicon Metal Performance Shaders) with automatic `cuda` and `cpu` fallbacks.
- **Memory-Conscious Settings:** `batch_size=16`, `num_workers=0` (macOS MPS compatibility), and sequential execution (one experiment at a time).

---

## 2. Initial Training Hyperparameters (Configurable Defaults)

| Parameter | Default Value |
| --- | --- |
| Image Size | `224 × 224` |
| Number of Classes | `7` |
| Batch Size | `16` |
| Max Epochs | `30` |
| Optimizer | `AdamW` |
| Initial Learning Rate | `0.0001` (`1e-4`) |
| Weight Decay | `0.0001` (`1e-4`) |
| LR Scheduler | `ReduceLROnPlateau` (`mode="max"`, `factor=0.5`, `patience=3`) |
| Scheduler Monitor | `val_macro_f1` (Validation Macro F1) |
| Early Stopping Patience | `7` epochs (monitoring `val_macro_f1`) |
| Focal Loss Gamma | `2.0` |
| Random Seed | `42` |
| DataLoader `num_workers` | `0` |

---

## 3. All Eight Experiment Configurations

| Experiment | Model | Imbalance Strategy | Criterion | Log Directory (`results/training/...`) | Checkpoint Directory (`models/...`) |
| --- | --- | --- | --- | --- | --- |
| `EXP-01` | `efficientnet_b0` | `baseline` | `CrossEntropyLoss` | `EXP-01_efficientnet_b0_baseline/` | `efficientnet_b0/EXP-01_efficientnet_b0_baseline/` |
| `EXP-02` | `efficientnet_b0` | `class_weighted_loss` | `CrossEntropyLoss(weight=...)` | `EXP-02_efficientnet_b0_class_weighted/` | `efficientnet_b0/EXP-02_efficientnet_b0_class_weighted/` |
| `EXP-03` | `efficientnet_b0` | `weighted_random_sampling` | `CrossEntropyLoss` + `WeightedRandomSampler` | `EXP-03_efficientnet_b0_weighted_sampling/` | `efficientnet_b0/EXP-03_efficientnet_b0_weighted_sampling/` |
| `EXP-04` | `efficientnet_b0` | `focal_loss` | `FocalLoss(gamma=2.0, alpha=...)` | `EXP-04_efficientnet_b0_focal_loss/` | `efficientnet_b0/EXP-04_efficientnet_b0_focal_loss/` |
| `EXP-05` | `resnet50` | `baseline` | `CrossEntropyLoss` | `EXP-05_resnet50_baseline/` | `resnet50/EXP-05_resnet50_baseline/` |
| `EXP-06` | `resnet50` | `class_weighted_loss` | `CrossEntropyLoss(weight=...)` | `EXP-06_resnet50_class_weighted/` | `resnet50/EXP-06_resnet50_class_weighted/` |
| `EXP-07` | `resnet50` | `weighted_random_sampling` | `CrossEntropyLoss` + `WeightedRandomSampler` | `EXP-07_resnet50_weighted_sampling/` | `resnet50/EXP-07_resnet50_weighted_sampling/` |
| `EXP-08` | `resnet50` | `focal_loss` | `FocalLoss(gamma=2.0, alpha=...)` | `EXP-08_resnet50_focal_loss/` | `resnet50/EXP-08_resnet50_focal_loss/` |

---

## 4. Verification Results

- **Config Count:** `8` independent `TrainingConfig` instances generated and verified.
- **Data Integrity:** `train_csv` = `ham10000_train.csv` (`438` batches @ `batch_size=16`), `val_csv` = `ham10000_validation.csv` (`97` batches @ `batch_size=16`). Zero BCN20000 or internal test data referenced.
- **Output Directories:** All 8 `results/training/EXP-*` and `models/{efficientnet_b0,resnet50}/EXP-*` directories created without overwriting any files.
- **Device & Seed:** `device=mps`, `seed=42` verified.
- **Errors / Limitations:** None. Initial hyperparameters are starting defaults and may be tuned in subsequent steps if validation metrics indicate under/overfitting.
