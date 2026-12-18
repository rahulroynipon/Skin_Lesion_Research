# Skin_Lesion_Research

**Thesis Title:** AI-Based Skin Disease Detection from Skin Images  
**Research Paper Title:** Cross-Dataset Generalization of EfficientNet-B0 and ResNet50 for Multi-Class Skin Lesion Classification  

> **Status:** Experimental pipeline completed through **Step 12 (Statistical Analysis)**. **Research Paper Preparation (Phase 6)** is pending/drafting, and **Model Deployment & Flutter Mobile Prototype (Phase 7)** is planned future work (research prototype only, not a clinical diagnostic device).

---

## 1. Project Overview

Multi-class dermoscopic skin lesion classification models often achieve high accuracy on their source dataset yet degrade sharply when deployed across different clinical centers, acquisition devices, and patient populations. This repository implements a reproducible, leakage-free PyTorch pipeline that trains and evaluates **EfficientNet-B0** and **ResNet50** across four class-imbalance strategies on **HAM10000**, selects the top-performing model on an untouched **HAM10000** internal test split, and evaluates its cross-dataset generalization on the independent **BCN20000** cohort with **Grad-CAM** explainability, **error analysis**, and **lesion-cluster statistical inference**.

---

## 2. Research Objectives

1. **CNN Architecture Comparison:** Benchmark **EfficientNet-B0** (4.02M parameters) against **ResNet50** (23.52M parameters) using ImageNet-pretrained transfer learning for 7-class skin lesion classification.
2. **Class Imbalance Handling:** Evaluate four controlled strategies (`Baseline`, `Class-Weighted Loss`, `Weighted Random Sampling`, and `Focal Loss`) on severe class imbalance (62.25:1 max-to-min ratio in HAM10000 training).
3. **Cross-Dataset Generalization:** Measure performance retention when transferring the selected model from HAM10000 (`1,467` internal test images) to the independent BCN20000 cohort (`16,284` mapped external images).
4. **Explainability, Error & Statistical Rigor:** Inspect failure modes via Grad-CAM (`model.features[-1]`), analyze high-confidence domain-shift errors, and quantify uncertainty with stratified lesion-cluster bootstrap confidence intervals and paired cluster-level permutation tests.

---

## 3. Datasets

| Dataset | Role | Raw Images | Retained / Mapped | Key Characteristics |
| --- | --- | ---: | ---: | --- |
| **HAM10000** | Training, Validation, Internal Test | 10,015 | 10,013 | Multi-source (Vienna & Queensland), `600 × 450` RGB, 7 canonical classes (`nv` 67.55% in train). 2 exact SHA-256 duplicates removed. |
| **BCN20000** | External Evaluation Only | 18,946 | 16,284 | Single-center (Hospital Clínic Barcelona), `1024 × 1024` RGB, higher malignancy prevalence (`mel` 24.58%, `bcc` 22.57%). `1,156` unlabeled and `1,506` out-of-taxonomy/metastatic images excluded. |

**Canonical 7-Class Taxonomy (`0`–`6`):** `akiec` (0), `bcc` (1), `bkl` (2), `df` (3), `mel` (4), `nv` (5), `vasc` (6).

---

## 4. Research Workflow

The research follows a structured machine learning pipeline consisting of dataset preparation, model development, evaluation, statistical analysis, and explainability.

### Phase 1: Dataset Preparation (Completed)
1. **Dataset Inspection** (`src/data/inspection.py`)
   - Verified metadata columns, image availability, dimensions, color modes, and SHA-256 duplicate hashes without modifying raw files.
2. **Data Cleaning** (`src/data/cleaning.py`)
   - Removed 2 exact SHA-256 duplicates in HAM10000 (`10,013` retained) and excluded `1,156` unlabeled BCN20000 records (`17,790` labeled retained, including `151` vascular lesions).
3. **Label Mapping** (`src/data/label_mapping.py`)
   - Mapped both datasets into the 7 canonical classes (`10,013` HAM10000; `16,284` BCN20000). Combined `Seborrheic keratosis` (`1,268`) and `Solar lentigo` (`283`) into `bkl` (`1,551`) per Tschandl et al. (2018); documented `1,506` closed-set exclusions (`Melanoma metastasis`, `Squamous cell carcinoma, NOS`, `Scar`).
4. **Image Preprocessing** (`src/data/preprocessing.py`)
   - Converted all retained images to RGB, resized to `224 × 224` (`LANCZOS`), saved separately, and applied ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`) at tensor conversion.
5. **Dataset Splitting** (`src/data/splitting.py`)
   - Split HAM10000 via `StratifiedGroupKFold(n_splits=20)` grouped by `lesion_id` with **0** lesion or image overlap across splits; reserved BCN20000 exclusively for external evaluation.
6. **Data Augmentation** (`src/data/augmentation.py`)
   - Applied dynamic `RandomHorizontalFlip`, `RandomVerticalFlip`, `RandomRotation(180)`, and `ColorJitter` **only during training**; validation and test sets use deterministic evaluation transforms.

### Phase 2: Model Development and Training (Completed)
7. **Model Architecture Implementation** (`src/models/architectures.py`)
   - EfficientNet-B0 (`IMAGENET1K_V1`, `4,016,515` params) and ResNet50 (`IMAGENET1K_V2`, `23,522,375` params) with 7-class classification heads and Apple Silicon `mps` support.
8. **Experimental Design and Training** (`src/training/training_config.py`, `src/training/engine.py`, `scripts/run_experiments.py`)
   - Executed 8 independent experiments sequentially on `mps` across `Baseline`, `Class-Weighted Loss`, `Weighted Random Sampling`, and `Focal Loss`.

### Phase 3: Model Evaluation (Completed)
9. **Internal Evaluation** (`src/evaluation/metrics.py`, `scripts/evaluate_internal_test.py`)
   - Evaluated all 8 `best_model.pt` checkpoints on `ham10000_test.csv` (`n = 1,467`), exporting predictions, probabilities, confusion matrices, and macro OvR ROC-AUC.
10. **External Evaluation** (`scripts/evaluate_external_bcn20000.py`)
    - Evaluated the selected `EXP-03` checkpoint on `bcn20000_external_test.csv` (`n = 16,284`) to quantify cross-dataset generalization.

### Phase 4: Explainability and Error Analysis (Completed)
11. **Grad-CAM and Error Analysis** (`src/evaluation/gradcam.py`, `scripts/run_gradcam_and_error_analysis.py`)
    - Generated 34 Grad-CAM triptychs and 4 summary grids using `model.features[-1]`, and analyzed high-confidence misclassifications and confusion pairs.

### Phase 5: Statistical Analysis (Completed)
12. **Statistical Analysis** (`src/evaluation/statistical_analysis.py`, `scripts/run_statistical_analysis.py`)
    - Computed stratified lesion-cluster bootstrap 95% CIs (`B = 2,000`, `seed = 42`), paired cluster-level permutation tests (`5,000` replicates) with Holm–Bonferroni correction, and class-wise CIs.

### Phase 6: Research Documentation (In Progress / Pending)
13. **Research Paper Preparation** — Draft manuscript synthesizing methodology, results, statistical findings, and limitations.
14. **Research Review and Finalization** — Verify all claims, tables, figures, and citations prior to submission.

### Phase 7: Future Development (Planned)
15. **Model Deployment and Mobile Demonstration** — Build an inference API and Flutter prototype demonstrating 7-class classification (strictly a research prototype, not a clinical diagnostic tool).

---

## 5. Dataset Splitting Summary (`0` Lesion Leakage)

| Split CSV | Images | Unique Lesions | Share |
| --- | ---: | ---: | ---: |
| `datasets/splits/ham10000_train.csv` | 7,004 | — | 69.95% |
| `datasets/splits/ham10000_validation.csv` | 1,542 | — | 15.40% |
| `datasets/splits/ham10000_test.csv` | 1,467 | 1,120 | 14.65% |
| `datasets/splits/bcn20000_external_test.csv` | 16,284 | 4,591 | External Only |

---

## 6. Model Architectures & 7. Experimental Design

| Experiment | Architecture | Imbalance Strategy | Best Epoch (Val) | Val Macro F1 |
| --- | --- | --- | ---: | ---: |
| `EXP-01` | EfficientNet-B0 | Baseline (`CrossEntropyLoss`) | 9 / 16 | 0.6843 |
| `EXP-02` | EfficientNet-B0 | Class-Weighted Loss | 20 / 27 | 0.6821 |
| `EXP-03` | EfficientNet-B0 | Weighted Random Sampling | 20 / 27 | **0.6996** |
| `EXP-04` | EfficientNet-B0 | Focal Loss (`γ = 2.0`) | 23 / 30 | 0.6704 |
| `EXP-05` | ResNet50 | Baseline (`CrossEntropyLoss`) | 15 / 22 | 0.6912 |
| `EXP-06` | ResNet50 | Class-Weighted Loss | 24 / 30 | 0.6851 |
| `EXP-07` | ResNet50 | Weighted Random Sampling | 19 / 26 | 0.6839 |
| `EXP-08` | ResNet50 | Focal Loss (`γ = 2.0`) | 14 / 21 | 0.6442 |

---

## 8. Training Configuration

- **Hardware:** MacBook Air M4 (10-core CPU, 10-core GPU, 16 GB unified memory), Apple Silicon `mps` acceleration.
- **Hyperparameters:** `image_size = 224 × 224`, `batch_size = 16`, `max_epochs = 30`, `AdamW(lr=1e-4, weight_decay=1e-4)`, `ReduceLROnPlateau(mode="max", factor=0.5, patience=3)` monitoring `val_macro_f1`, `early_stopping_patience = 7`, `seed = 42`, `num_workers = 0`.
- **Total Training Time:** `702.61` minutes (`42,156.8s`) across all 8 sequential experiments.

---

## 9. Internal Evaluation (HAM10000, `n = 1,467`)

| Rank | ID | Architecture | Strategy | Accuracy | Macro F1 | Balanced Acc | Macro ROC-AUC |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| 1 | `EXP-03` | EfficientNet-B0 | Weighted Random Sampling | **84.53%** | **0.7600** | 0.7475 | 0.9719 |
| 2 | `EXP-06` | ResNet50 | Class-Weighted Loss | 84.39% | 0.7385 | **0.7667** | **0.9729** |
| 3 | `EXP-01` | EfficientNet-B0 | Baseline | 83.71% | 0.7168 | 0.7155 | 0.9647 |
| 4 | `EXP-05` | ResNet50 | Baseline | 83.84% | 0.7127 | 0.7054 | 0.9666 |
| 5 | `EXP-07` | ResNet50 | Weighted Random Sampling | 83.84% | 0.7109 | 0.6936 | 0.9618 |
| 6 | `EXP-02` | EfficientNet-B0 | Class-Weighted Loss | 81.32% | 0.7058 | 0.7472 | 0.9627 |
| 7 | `EXP-04` | EfficientNet-B0 | Focal Loss | 81.53% | 0.7003 | 0.7363 | 0.9611 |
| 8 | `EXP-08` | ResNet50 | Focal Loss | 81.25% | 0.6930 | 0.7115 | 0.9628 |

---

## 10. External Evaluation (`EXP-03` on BCN20000, `n = 16,284`)

| Metric | HAM10000 Internal (`n = 1,467`) | BCN20000 External (`n = 16,284`) | Change |
| --- | ---: | ---: | ---: |
| Accuracy | 84.53% | 54.10% | -30.42 pp |
| Macro F1 | 76.00% | 40.61% | -35.39 pp |
| Balanced Accuracy | 74.75% | 42.10% | -32.65 pp |
| Macro ROC-AUC | 97.19% | 83.41% | -13.78 pp |

`EXP-03` retains moderate-to-strong ranking discrimination (`Macro ROC-AUC = 0.8341`), but threshold-dependent classification drops substantially under cross-dataset shift.

---

## 11. Statistical Analysis

- **Stratified Lesion-Cluster Bootstrap (`B = 2,000`, `seed = 42`):**
  - `EXP-03` HAM10000 Macro F1: `0.7600 [0.7038, 0.8066]`; BCN20000 Macro F1: `0.4061 [0.3823, 0.4298]`.
  - Non-overlapping 95% cluster-bootstrap CIs across all 6 overall metrics and all 7 class-wise F1 scores provide strong descriptive evidence of a cross-dataset generalization gap.
- **Paired Lesion-Cluster Permutation Tests (`5,000` replicates, Holm–Bonferroni per metric family, `m = 8`):**
  - None of the 8 planned paired comparisons reached statistical significance at `α = 0.05` after Holm–Bonferroni correction (`EXP-03` vs `EXP-01` Macro F1: `Δ = +0.0432 [-0.0009, +0.0945]`, raw `p = 0.0626`, Holm `p = 0.5007`; `EXP-06` vs `EXP-05` Balanced Accuracy: `Δ = +0.0613 [+0.0209, +0.1110]`, raw `p = 0.0074`, Holm `p = 0.0592`).
  - McNemar's test was omitted rather than treating correlated same-lesion images as independent or introducing arbitrary multi-image aggregation rules.

---

## 12. Explainability (Grad-CAM) & 13. Error Analysis

- **Grad-CAM (`model.features[-1]`):** Generated `34` side-by-side triptychs (`Original | Heatmap | Overlay`) and `4` summary grids (`results/gradcam/ham10000_internal/` and `results/gradcam/bcn20000_external/`).
- **Error Analysis (`results/evaluation/error_analysis/`):**
  - **HAM10000 Internal:** `227 / 1,467` errors (`15.47%`); `53` with `conf ≥ 0.90`. Top pairs: `mel → nv` (`47`), `nv → mel` (`43`).
  - **BCN20000 External:** `7,474 / 16,284` errors (`45.90%`); `2,759` with `conf ≥ 0.90` (`935` with `conf ≥ 0.99`). Top pairs: `mel → nv` (`1,478`, `36.9%` of BCN melanomas), `bcc → akiec` (`854`), `bcc → nv` (`712`), `mel → bkl` (`703`). Softmax confidence is uncalibrated under domain shift.

---

## 14. Project Structure

```text
Skin_Lesion_Research/
├── datasets/
│   ├── raw/                        # Untouched HAM10000 & BCN20000 (gitignored)
│   ├── processed/                  # Cleaned/mapped metadata CSVs & 224x224 RGB images (images gitignored)
│   └── splits/                     # ham10000_{train,validation,test}.csv & bcn20000_external_test.csv
├── src/
│   ├── data/                       # inspection, cleaning, label_mapping, preprocessing, splitting, augmentation
│   ├── models/                     # architectures.py (EfficientNet-B0, ResNet50, MPS device detection)
│   ├── training/                   # imbalance.py, configs.py, training_config.py, engine.py
│   ├── evaluation/                 # metrics.py, gradcam.py, statistical_analysis.py
│   └── utils/                      # visualization.py, training_plots.py
├── scripts/                        # verify_training_pipeline, run_experiments, evaluate_*, run_gradcam_*, run_statistical_analysis
├── models/                         # best_model.pt & last_checkpoint.pt per experiment (gitignored)
├── results/
│   ├── dataset_reports/            # Inspection, cleaning, and verification summaries
│   ├── class_distribution/         # Raw, mapped, split, and imbalance plots
│   ├── training/                   # Per-experiment histories, curves, & experiment_comparison.{csv,json}
│   ├── evaluation/                 # Per-experiment predictions.csv, metrics.json, & error_analysis/
│   ├── confusion_matrices/         # Annotated 7x7 confusion matrix PNGs
│   ├── gradcam/                    # HAM10000 & BCN20000 Grad-CAM triptychs & summary grids
│   └── statistical_analysis/       # Cluster-bootstrap CIs, class-wise CIs, & paired permutation CSV/JSON
├── documentation/                  # Step-by-step technical reports (Steps 1–12)
├── notebooks/                      # Reserved for exploratory notebooks
├── requirements.txt
└── README.md
```

---

## 15. Installation & 16. Reproducibility

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r Skin_Lesion_Research/requirements.txt
```

All training, evaluation, Grad-CAM, and statistical scripts fix `seed = 42` across Python, NumPy, and PyTorch (`configs.py`, `training_config.py`, `statistical_analysis.py`) and preserve raw/processed images and split CSVs unchanged.

---

## 17. Limitations

1. **Class-Prior & Institutional Domain Shift:** HAM10000 (`67.55%` `nv` in train, `600 × 450`, Vienna/Queensland) differs substantially from BCN20000 (`34.68%` `nv`, `24.58%` `mel`, `22.57%` `bcc`, `1024 × 1024`, Hospital Clínic Barcelona, including `617` acral/oral/genital lesions).
2. **BKL & Closed-Set Label Mapping:** `bkl` merges `Seborrheic keratosis` + `Solar lentigo`; `1,156` unlabeled and `1,506` out-of-taxonomy/metastatic BCN20000 images (`SCC`, `Scar`, `Melanoma metastasis`) are excluded.
3. **Statistical Power on Rare Classes:** `df` (`15` images) and `vasc` (`22` images) in HAM10000 test produce wide CIs.
4. **Uncalibrated Softmax & Grad-CAM Resolution:** Softmax probabilities are overconfident on external errors; `7 × 7` Grad-CAM localizes coarse attention regions rather than causal diagnostic reasoning.

---

## 18. Research Paper & Documentation

Detailed step-by-step reports are available in `documentation/`, including `preprocessing_report.md`, `label_mapping_report.md`, `model_architecture_report.md`, `training_configuration_report.md`, `full_training_experiment_report.md`, `internal_test_evaluation_report.md`, `external_evaluation_report.md`, `gradcam_and_error_analysis_report.md`, `statistical_analysis_audit.md`, and `statistical_analysis_report.md`. Manuscript preparation is pending.

---

## 19. Future Work

- Probability calibration (e.g., temperature scaling) and domain adaptation / multi-source training to mitigate cross-dataset shift.
- Open-set / out-of-distribution rejection for unseen diagnoses (`SCC`, `Scar`, metastases).
- Inference API and Flutter mobile demonstration prototype (strictly for research demonstration, not clinical diagnosis).
