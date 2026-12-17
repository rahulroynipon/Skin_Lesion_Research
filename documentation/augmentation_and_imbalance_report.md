# Steps 6 & 7: Data Augmentation and Class Imbalance Handling Report

All processed images on disk remain unchanged; augmentation is applied dynamically at training time only.

---

## 1. Step 6: Dynamic Data Augmentation (`src/data/augmentation.py`)

### Training-Only Transforms (`is_train=True`)
Applied dynamically per batch when loading from `ham10000_train.csv`:
- `RandomHorizontalFlip(p=0.5)`
- `RandomVerticalFlip(p=0.5)`
- `RandomRotation(degrees=180)` (valid for dermoscopic lesions with no canonical orientation)
- `ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02)` (moderate photometric jitter preserving lesion pigmentation cues)
- `ToTensor()` + `Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))`

### Evaluation Transforms (`is_train=False`)
Applied deterministically to `ham10000_validation.csv`, `ham10000_test.csv`, and `bcn20000_external_test.csv`:
- `Resize((224, 224))` + `ToTensor()` + `Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))`

**Verification:** Repeated reads of the same sample produced distinct tensors under `train_transform` and identical tensors under `eval_transform`.

---

## 2. Step 7: Training-Set Class Imbalance Analysis (`src/training/imbalance.py`)

All class statistics and weights are computed **strictly from `ham10000_train.csv`** (`n = 7,004`, max-to-min imbalance ratio = **62.25:1**) to prevent data leakage:

| Index | Class | Train Count | Train % | Balanced Weight |
| ---: | --- | ---: | ---: | ---: |
| 0 | `akiec` | 239 | 3.41% | 4.1865 |
| 1 | `bcc` | 357 | 5.10% | 2.8027 |
| 2 | `bkl` | 732 | 10.45% | 1.3669 |
| 3 | `df` | 76 | 1.09% | 13.1654 |
| 4 | `mel` | 762 | 10.88% | 1.3131 |
| 5 | `nv` | 4,731 | 67.55% | 0.2115 |
| 6 | `vasc` | 107 | 1.53% | 9.3511 |

### Four Experimental Strategies (`src/training/configs.py`)
All experiments share `ExperimentConfig(seed=42, batch_size=32, num_classes=7)`:
1. **`baseline`**: Standard `CrossEntropyLoss()` + uniform shuffling (`shuffle=True`).
2. **`class_weighted_loss`**: `CrossEntropyLoss(weight=balanced_weights)`.
3. **`weighted_random_sampling`**: `WeightedRandomSampler` (`1 / class_count` per sample, `replacement=True`) + `CrossEntropyLoss()`. Verified simulated epoch counts: `akiec=1,042`, `bcc=994`, `bkl=995`, `df=990`, `mel=1,002`, `nv=999`, `vasc=982`.
4. **`focal_loss`**: Multi-class `FocalLoss(gamma=2.0, alpha=balanced_weights)`.
