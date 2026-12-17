# Steps 4 & 5: Image Preprocessing and Dataset Splitting Report

All raw datasets in `datasets/raw/` remain completely unchanged.

---

## 1. Step 4: Image Preprocessing (`src/data/preprocessing.py`)

- **Color space conversion:** All retained images converted to `RGB`.
- **Resizing:** Resized to `224 × 224` pixels using `PIL.Image.Resampling.LANCZOS` for high-quality downsampling (from `600 × 450` in HAM10000 and `1024 × 1024` in BCN20000) to match standard EfficientNet-B0 and ResNet50 input dimensions.
- **ImageNet-compatible normalization:** Defined in `normalize_imagenet()` (`mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`) for tensor conversion during model input preparation, while saving processed `uint8` RGB images separately on disk.

### Processed Image Verification
| Dataset | Processed Directory | Image Count | Non-RGB or Wrong Size |
| --- | --- | ---: | ---: |
| HAM10000 | `datasets/processed/HAM10000/images/` | 10,013 | 0 |
| BCN20000 | `datasets/processed/BCN20000/images/` | 16,284 | 0 |

---

## 2. Step 5: Dataset Splitting (`src/data/splitting.py`)

- **Strategy:** `StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)` grouped by `lesion_id` and stratified by `label_idx` (14 folds train, 3 folds validation, 3 folds internal test).
- **Leakage Verification:**
  - `lesion_id` overlap (train ↔ val / train ↔ test / val ↔ test): **0 / 0 / 0**
  - `image_id` overlap (train ↔ val / train ↔ test / val ↔ test): **0 / 0 / 0**
- **External Evaluation:** BCN20000 (`16,284` mapped images) is kept completely separate in `datasets/splits/bcn20000_external_test.csv`.

### Split Counts and Class Distribution
| Split CSV | Total | `akiec` | `bcc` | `bkl` | `df` | `mel` | `nv` | `vasc` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ham10000_train.csv` (69.95%) | 7,004 | 239 | 357 | 732 | 76 | 762 | 4,731 | 107 |
| `ham10000_validation.csv` (15.40%) | 1,542 | 44 | 86 | 195 | 24 | 179 | 1,001 | 13 |
| `ham10000_test.csv` (14.65%) | 1,467 | 44 | 71 | 172 | 15 | 172 | 971 | 22 |
| `bcn20000_external_test.csv` | 16,284 | 1,088 | 3,676 | 1,551 | 168 | 4,003 | 5,647 | 151 |
