# Step 8.1: CNN Model Architecture Report

**Research Paper Title:** Cross-Dataset Generalization of EfficientNet-B0 and ResNet50 for Multi-Class Skin Lesion Classification  
**Implementation:** `src/models/architectures.py`, `src/models/__init__.py`

---

## 1. Complete 8-Experiment Research Plan

| Experiment | Model | Imbalance Strategy | Dataset Split |
| --- | --- | --- | --- |
| `EXP-01` | EfficientNet-B0 | Baseline | HAM10000 Train / Val / Test + BCN20000 Ext |
| `EXP-02` | EfficientNet-B0 | Class-Weighted Loss | HAM10000 Train / Val / Test + BCN20000 Ext |
| `EXP-03` | EfficientNet-B0 | Weighted Random Sampling | HAM10000 Train / Val / Test + BCN20000 Ext |
| `EXP-04` | EfficientNet-B0 | Focal Loss | HAM10000 Train / Val / Test + BCN20000 Ext |
| `EXP-05` | ResNet50 | Baseline | HAM10000 Train / Val / Test + BCN20000 Ext |
| `EXP-06` | ResNet50 | Class-Weighted Loss | HAM10000 Train / Val / Test + BCN20000 Ext |
| `EXP-07` | ResNet50 | Weighted Random Sampling | HAM10000 Train / Val / Test + BCN20000 Ext |
| `EXP-08` | ResNet50 | Focal Loss | HAM10000 Train / Val / Test + BCN20000 Ext |

All 8 experiments share identical `lesion_id`-grouped splits, `224 × 224` RGB inputs, training-only augmentation, and deterministic evaluation.

---

## 2. Implemented Architectures

| Property | EfficientNet-B0 (Primary) | ResNet50 (Comparison) |
| --- | --- | --- |
| Pretrained Weights | `EfficientNet_B0_Weights.IMAGENET1K_V1` | `ResNet50_Weights.IMAGENET1K_V2` |
| Original Head | `classifier`: `Dropout(0.2)` → `Linear(1280, 1000)` | `fc`: `Linear(2048, 1000)` |
| Modified Head (`num_classes` configurable, default `7`) | `Dropout(0.2)` → `Linear(1280, num_classes)` | `Dropout(0.3)` → `Linear(2048, num_classes)` |
| Total Parameters | 4,016,515 | 23,522,375 |
| Trainable Parameters | 4,016,515 | 23,522,375 |
| Non-Trainable Parameters | 0 | 0 |

---

## 3. Hardware & Verification Results

- **Device Detection (`get_device()`):** Automatically selects `mps` (Apple Silicon Metal Performance Shaders) when available, with `cuda` and `cpu` fallbacks.
- **Hardware Verified:** `torch.backends.mps.is_built() == True`, `torch.backends.mps.is_available() == True`, selected device = `mps`.
- **Forward-Pass Verification (on `mps`, dummy input `(2, 3, 224, 224)`):**
  - `efficientnet_b0`: output shape `(2, 7)` — passed.
  - `resnet50`: output shape `(2, 7)` — passed.
- **Errors:** None. (Note: macOS CommandLineTools Python 3.9 requires `SSL_CERT_FILE` pointing to `certifi` when downloading `torchvision` weights for the first time; weights are now cached locally in `~/.cache/torch/hub/checkpoints/`.)
