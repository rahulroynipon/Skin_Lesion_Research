# Cross-Dataset Generalization of EfficientNet-B0 and ResNet50 for Multi-Class Skin Lesion Classification

**Draft Status:** First academic draft for review (not final publication version). All quantitative results are derived directly from repository outputs (`Steps 1–12`), and all cited references (`[1]`–`[8]`) have been verified.

---

## Abstract

Automated multi-class skin lesion classification using convolutional neural networks (CNNs) has demonstrated strong performance on benchmark dermoscopic datasets; however, clinical reliability depends on generalization across independent institutions, acquisition devices, and class distributions. This study systematically investigates the classification performance, class-imbalance sensitivity, and cross-dataset generalization of two ImageNet-pretrained CNN architectures—**EfficientNet-B0** (4,016,515 parameters) and **ResNet50** (23,522,375 parameters)—across four class-imbalance handling strategies: (1) unweighted baseline cross-entropy, (2) inverse-frequency class-weighted cross-entropy loss, (3) weighted random sampling (WRS), and (4) focal loss ($\gamma = 2.0$). Eight independent experiments (`EXP-01` through `EXP-08`) were trained on the **HAM10000** dataset (`7,004` training and `1,542` validation images) using lesion-grouped stratified splitting (`lesion_id`) to prevent lesion-level leakage, and evaluated on an untouched HAM10000 internal test split (`1,467` images across `1,120` unique lesions). On internal testing, **EXP-03** (`EfficientNet-B0 + Weighted Random Sampling`) achieved the highest Macro F1-score (`0.7600`, 95% cluster-bootstrap CI `[0.7038, 0.8066]`) and accuracy (`84.53%`), while **EXP-06** (`ResNet50 + Class-Weighted Loss`) achieved the highest balanced accuracy (`0.7667`, 95% CI `[0.7107, 0.8226]`) and macro one-vs-rest ROC-AUC (`0.9729`, 95% CI `[0.9666, 0.9793]`). Paired lesion-cluster permutation tests (`5,000` replicates) with Holm–Bonferroni correction ($\alpha = 0.05$) revealed no statistically significant differences among the eight planned comparisons on the internal test set (`EXP-03` vs. `EXP-01` Macro F1: $\Delta = +0.0432$, raw $p = 0.0626$, Holm-adjusted $p = 0.5007$). Independent external evaluation of the selected `EXP-03` model on **BCN20000** (`16,284` mapped images across `4,591` unique lesions) demonstrated a substantial cross-dataset generalization drop: accuracy decreased to `54.10%` (`-30.42` percentage points), Macro F1 to `0.4061` (95% CI `[0.3823, 0.4298]`), and balanced accuracy to `0.4210` (95% CI `[0.3958, 0.4479]`), whereas macro ROC-AUC remained moderate-to-strong at `0.8341` (95% CI `[0.8232, 0.8453]`). Error analysis and Grad-CAM visualizations (`model.features[-1]`) identified severe melanoma-to-nevus misclassification (`1,478` cases, `36.9%` of BCN20000 melanomas) and `2,759` high-confidence external errors ($\text{confidence} \ge 0.90$, including `935` at $\ge 0.99$), underscoring that uncalibrated softmax confidence and strong internal benchmark scores do not guarantee cross-institutional clinical reliability.

**Keywords:** Skin lesion classification, deep learning, EfficientNet-B0, ResNet50, HAM10000, BCN20000, class imbalance, cross-dataset generalization, Grad-CAM.

---

## 1. Introduction

Dermoscopic image analysis plays a central role in the early triage and diagnosis of cutaneous malignancies, particularly melanoma (`mel`) and basal cell carcinoma (`bcc`), alongside benign mimickers such as melanocytic nevi (`nv`), benign keratosis-like lesions (`bkl`), dermatofibroma (`df`), and vascular lesions (`vasc`) [1]. Deep convolutional neural networks (CNNs) have been widely adopted to automate multi-class skin lesion classification, often reporting high accuracy on curated single-source or benchmark datasets.

Despite encouraging benchmark results, deploying automated skin lesion classifiers in real-world clinical settings remains challenging for three primary reasons:
1. **Severe Class Imbalance:** Routine dermoscopic archives are heavily skewed toward benign melanocytic nevi. In the HAM10000 training split used in this study, `nv` accounts for `67.55%` (`4,731 / 7,004`) of samples, whereas `df` accounts for only `1.09%` (`76 / 7,004`), yielding a `62.25:1` class-imbalance ratio. Standard cross-entropy training under such skew biases decision boundaries toward majority classes, degrading minority-class recall.
2. **Evaluation Leakage Risks:** Dermoscopic datasets frequently contain multiple images of the same physical lesion. Random image-level splitting allows near-identical views of the same lesion to appear in both training and test sets, artificially inflating internal accuracy.
3. **Cross-Dataset Domain Shift:** Institutional cohorts differ in dermoscopy hardware, illumination, native image resolution, anatomical-site distribution (e.g., acral, mucosal, and head/neck lesions), diagnostic confirmation protocols, and underlying disease prevalence [1, 2]. Consequently, high internal test performance does not guarantee external generalization.

To address these gaps, this study conducts a controlled, leakage-free evaluation of **EfficientNet-B0** [3] and **ResNet50** [4] across four class-imbalance strategies on **HAM10000** (`10,013` cleaned images) and evaluates the selected model on the independent **BCN20000** cohort (`16,284` mapped images) [2], supported by lesion-cluster statistical inference, error analysis, and Grad-CAM explainability [5].

---

## 2. Related Work

Deep learning has been extensively applied to dermoscopic lesion classification using architectures such as ResNet [4], EfficientNet [3], and ensemble models, primarily benchmarked on the International Skin Imaging Collaboration (ISIC) challenges and HAM10000 [1]. Prior studies have explored cost-sensitive losses, focal loss [6], and resampling strategies to counter class imbalance.

A recent study by Shahzad et al. (2024) [7] reported an overall classification accuracy of `99.35%` on HAM10000 after balancing the dataset with SMOTEENN (Synthetic Minority Over-sampling Technique combined with Edited Nearest Neighbors) prior to CNN classification. Similarly, Samsudin et al. (2022) [8] combined Chan-Vese active contour segmentation, Multi-Resolution Empirical Mode Decomposition (MREMD), Local Binary Pattern (LBP) texture features, and an artificial neural network (ANN) on HAM10000, reporting `98.9%` accuracy. However, direct numerical comparison between such reported accuracies and the results of the present study is not methodologically valid due to key protocol differences: Shahzad et al. [7] evaluated on a SMOTEENN-resampled dataset without external cohort validation, and Samsudin et al. [8] evaluated on a balanced `805`-image subset of HAM10000 (`115` images per class: `490` training, `315` testing) without `lesion_id`-grouped splitting or external dataset validation. Because accuracy on imbalanced dermatology datasets is dominated by the majority `nv` class, high accuracy on resampled or small randomly split subsets can obscure minority-class failures, intra-lesion leakage, or cross-dataset fragility.

In contrast to single-dataset evaluations, the **BCN20000** dataset descriptor [2] specifically highlights dermoscopic lesions acquired under challenging clinical conditions—including lesions on nails, mucosa, and acral sites, as well as lesions exceeding the dermoscope aperture. Evaluating models trained on HAM10000 against BCN20000 provides a rigorous, realistic test of cross-institutional generalization.

---

## 3. Research Objectives and Contributions

This study addresses the following research objectives:
1. **Architecture Comparison:** Compare a lightweight mobile-friendly architecture (**EfficientNet-B0**) against a deeper residual architecture (**ResNet50**) under identical training, augmentation, and lesion-grouped splitting protocols.
2. **Imbalance Strategy Evaluation:** Systematically benchmark `Baseline`, `Class-Weighted Loss`, `Weighted Random Sampling`, and `Focal Loss` across `8` independent experiments (`EXP-01`–`EXP-08`).
3. **Leakage-Free Internal Evaluation:** Enforce strict `lesion_id`-grouped splitting on HAM10000 and evaluate all eight models on an untouched internal test set (`n = 1,467`) using Macro F1, balanced accuracy, and macro OvR ROC-AUC.
4. **Independent External Validation:** Evaluate the selected top internal model (`EXP-03`) on `16,284` mapped BCN20000 images without retraining, fine-tuning, or threshold calibration.
5. **Cluster-Aware Statistical Inference & Explainability:** Apply stratified lesion-cluster bootstrap confidence intervals (`B = 2,000`), paired cluster-level permutation tests (`5,000` replicates) with Holm–Bonferroni correction, Grad-CAM visualizations, and high-confidence error analysis.

---

## 4. Dataset Description

### 4.1 HAM10000 (Internal Training, Validation, and Test)

The raw **HAM10000** dataset [1] contains `10,015` RGB dermoscopic images (`600 × 450` pixels) across `7,470` unique `lesion_id` values and seven diagnostic classes: `akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, and `vasc`. Step 1 inspection (`src/data/inspection.py`) verified `0` corrupted or missing images and `0` missing `dx` labels (only `age` had `57` missing values), but identified **2 pairs of exact SHA-256 duplicate image files** (`ISIC_0029861` duplicating `ISIC_0024366` under `HAM_0002300`, `nv`; and `ISIC_0029938` duplicating `ISIC_0024777` under `HAM_0001895`, `nv`). Removing these 2 duplicates during Step 2 cleaning (`src/data/cleaning.py`) while preserving raw files unchanged yielded **`10,013`** retained images.

### 4.2 BCN20000 (Independent External Evaluation)

The publicly available **BCN20000** collection [2] retrieved from the ISIC Archive (Collection `249`) comprises `18,946` RGB dermoscopic images (`1024 × 1024` pixels) across `5,440` unique `clinical_lesion_id` values (`0` corrupted images, `0` SHA-256 duplicates). Step 2 cleaning excluded `1,156` completely unlabeled images (`clinical_diagnosis_1/2/3` all `NaN`), retaining `17,790` labeled records, including `151` vascular lesions labeled at `clinical_diagnosis_2` (`Benign soft tissue proliferations - Vascular`, with `clinical_diagnosis_3 = NaN`).

Step 3 label mapping (`src/data/label_mapping.py`) aligned `16,284` BCN20000 images (`4,591` unique `clinical_lesion_id` clusters) to HAM10000's seven canonical classes:
- `Solar or actinic keratosis` → `akiec` (`1,088`)
- `Basal cell carcinoma` → `bcc` (`3,676`)
- `Seborrheic keratosis` (`1,268`) + `Solar lentigo` (`283`) → `bkl` (`1,551`)
- `Dermatofibroma` → `df` (`168`)
- `Melanoma, NOS` → `mel` (`4,003`)
- `Nevus` → `nv` (`5,647`)
- `Benign soft tissue proliferations - Vascular` → `vasc` (`151`)

**BKL Mapping Justification and Closed-Set Exclusions:** In HAM10000 [1], `bkl` explicitly groups seborrheic keratoses, solar lentigines, and lichen planus-like keratoses (LPLK) as related benign keratinocytic/epidermal lesions; combining `Seborrheic keratosis` and `Solar lentigo` in BCN20000 restores semantic equivalence, though LPLK is not separately represented in BCN20000. A total of `1,506` labeled BCN20000 images were excluded from closed-set 7-class evaluation: `633` `Melanoma metastasis` (non-primary lesions), `559` `Squamous cell carcinoma, NOS` (invasive SCC, distinct from HAM10000's intraepithelial `akiec`), and `314` `Scar` (not in HAM10000's taxonomy).

**Table 1: Dataset Summary**
| Dataset | Role | Raw Images | Unlabeled / Duplicate Excluded | Out-of-Taxonomy Excluded | Final Retained | Unique Lesions | Native Resolution |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| HAM10000 | Train / Val / Internal Test | 10,015 | 2 (SHA-256 duplicates) | 0 | 10,013 | 7,470 | `600 × 450` |
| BCN20000 | External Evaluation Only | 18,946 | 1,156 (unlabeled) | 1,506 (`mel` met., `SCC`, `Scar`) | 16,284 | 4,591 | `1024 × 1024` |

**Table 2: Seven-Class Distribution Across HAM10000 and BCN20000**
| Index | Class | Description | HAM10000 Cleaned (`n = 10,013`) | HAM10000 % | BCN20000 Mapped (`n = 16,284`) | BCN20000 % |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 0 | `akiec` | Actinic keratoses / intraepithelial carcinoma | 327 | 3.27% | 1,088 | 6.68% |
| 1 | `bcc` | Basal cell carcinoma | 514 | 5.13% | 3,676 | 22.57% |
| 2 | `bkl` | Benign keratosis-like lesions | 1,099 | 10.98% | 1,551 | 9.52% |
| 3 | `df` | Dermatofibroma | 115 | 1.15% | 168 | 1.03% |
| 4 | `mel` | Melanoma | 1,113 | 11.12% | 4,003 | 24.58% |
| 5 | `nv` | Melanocytic nevus | 6,703 | 66.94% | 5,647 | 34.68% |
| 6 | `vasc` | Vascular lesion | 142 | 1.42% | 151 | 0.93% |

---

## 5. Data Preprocessing and Experimental Methodology

All retained images (`10,013` HAM10000 and `16,284` BCN20000) were converted to `RGB` and resized to `224 × 224` pixels using `PIL.Image.Resampling.LANCZOS` (`src/data/preprocessing.py`), with ImageNet normalization (`mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`) applied dynamically during tensor conversion.

**Lesion-Grouped Splitting and Leakage Prevention:** HAM10000 (`10,013` images) was partitioned into training (`7,004`, `69.95%`), validation (`1,542`, `15.40%`), and internal test (`1,467`, `14.65%`) splits using `StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)` grouped by `lesion_id` (`src/data/splitting.py`). Verification confirmed `0` `lesion_id` overlap and `0` `image_id` overlap across all three splits. Because HAM10000 metadata does not provide patient-level identifiers, splitting was performed strictly at the `lesion_id` level rather than the patient level. BCN20000 was completely isolated from training, validation, and model selection.

**Training-Only Dynamic Augmentation:** During training (`src/data/augmentation.py`), images underwent stochastic `RandomHorizontalFlip(p=0.5)`, `RandomVerticalFlip(p=0.5)`, `RandomRotation(degrees=180)`, and `ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02)`. Validation, internal test, and external test sets used deterministic resizing and ImageNet normalization only.

**Table 3: Dataset Split Summary**
| Split CSV | Total | `akiec` | `bcc` | `bkl` | `df` | `mel` | `nv` | `vasc` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ham10000_train.csv` | 7,004 | 239 | 357 | 732 | 76 | 762 | 4,731 | 107 |
| `ham10000_validation.csv` | 1,542 | 44 | 86 | 195 | 24 | 179 | 1,001 | 13 |
| `ham10000_test.csv` | 1,467 | 44 | 71 | 172 | 15 | 172 | 971 | 22 |
| `bcn20000_external_test.csv` | 16,284 | 1,088 | 3,676 | 1,551 | 168 | 4,003 | 5,647 | 151 |

---

## 6. Model Architectures

Two ImageNet-pretrained CNN architectures were implemented in PyTorch (`src/models/architectures.py`):
1. **EfficientNet-B0 (Primary):** Initialized with `EfficientNet_B0_Weights.IMAGENET1K_V1`; the classifier head was replaced with `Dropout(p=0.2)` followed by `Linear(1280, 7)`, yielding `4,016,515` trainable parameters (`0` non-trainable).
2. **ResNet50 (Comparison):** Initialized with `ResNet50_Weights.IMAGENET1K_V2`; the `fc` layer was replaced with `Dropout(p=0.3)` followed by `Linear(2048, 7)`, yielding `23,522,375` trainable parameters (`0` non-trainable).

**Table 4: Model Architecture Comparison**
| Architecture | Pretrained Weights | Modified Classification Head | Total Parameters | Trainable Parameters |
| --- | --- | --- | ---: | ---: |
| EfficientNet-B0 | `EfficientNet_B0_Weights.IMAGENET1K_V1` | `Dropout(0.2) → Linear(1280, 7)` | 4,016,515 | 4,016,515 |
| ResNet50 | `ResNet50_Weights.IMAGENET1K_V2` | `Dropout(0.3) → Linear(2048, 7)` | 23,522,375 | 23,522,375 |

---

## 7. Experimental Design and Training

Eight independent experiments (`EXP-01`–`EXP-08`) were executed sequentially on an Apple MacBook Air M4 (10-core CPU, 10-core GPU, 16 GB unified memory) using Apple Silicon `mps` acceleration (`src/training/training_config.py`, `src/training/engine.py`, `scripts/run_experiments.py`). All imbalance statistics were computed strictly from `ham10000_train.csv` (`n = 7,004`):
- **Baseline:** Standard `CrossEntropyLoss()` with uniform shuffling.
- **Class-Weighted Loss:** `CrossEntropyLoss(weight=w)` with `sklearn` balanced weights (`akiec: 4.1865`, `bcc: 2.8027`, `bkl: 1.3669`, `df: 13.1654`, `mel: 1.3131`, `nv: 0.2115`, `vasc: 9.3511`).
- **Weighted Random Sampling (WRS):** `WeightedRandomSampler` with per-sample weight $1 / n_c$ and unweighted `CrossEntropyLoss()`.
- **Focal Loss:** Multi-class $\text{FL}(p_t) = -\alpha_t (1 - p_t)^\gamma \log(p_t)$ with $\gamma = 2.0$ and balanced $\alpha_t$ [6].

All runs shared `image_size = 224 × 224`, `batch_size = 16`, `max_epochs = 30`, `AdamW(lr = 1e-4, weight_decay = 1e-4)`, `ReduceLROnPlateau(mode="max", factor=0.5, patience=3)` monitoring validation Macro F1, `early_stopping_patience = 7`, `seed = 42`, and `num_workers = 0`. Best checkpoints (`best_model.pt`) were selected strictly by validation Macro F1.

**Table 5: Eight-Experiment Configuration and Training Summary**
| ID | Architecture | Imbalance Strategy | Epochs Run | Best Epoch | Best Val Macro F1 | Duration (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `EXP-01` | EfficientNet-B0 | Baseline | 16 | 9 | 0.6843 | 3,154.4 |
| `EXP-02` | EfficientNet-B0 | Class-Weighted Loss | 27 | 20 | 0.6821 | 4,389.0 |
| `EXP-03` | EfficientNet-B0 | Weighted Random Sampling | 27 | 20 | **0.6996** | 4,671.6 |
| `EXP-04` | EfficientNet-B0 | Focal Loss | 30 | 23 | 0.6704 | 4,405.4 |
| `EXP-05` | ResNet50 | Baseline | 22 | 15 | 0.6912 | 5,498.5 |
| `EXP-06` | ResNet50 | Class-Weighted Loss | 30 | 24 | 0.6851 | 7,814.2 |
| `EXP-07` | ResNet50 | Weighted Random Sampling | 26 | 19 | 0.6839 | 6,804.0 |
| `EXP-08` | ResNet50 | Focal Loss | 21 | 14 | 0.6442 | 5,419.7 |

---

## 8. Evaluation Metrics

Evaluation (`src/evaluation/metrics.py`) used **Accuracy**, **Macro Precision**, **Macro Recall**, **Macro F1-score**, **Balanced Accuracy** (equal to macro recall across all seven classes), **Macro One-vs-Rest (OvR) ROC-AUC**, and $7 \times 7$ confusion matrices. Unlike micro-averaged or support-weighted metrics (which are dominated by `nv`), **macro-averaged metrics** assign equal weight (`1/7`) to each diagnostic class, directly reflecting minority-class performance.

---

## 9. Internal Evaluation Results (HAM10000 Test Set, `n = 1,467`)

All eight `best_model.pt` checkpoints were evaluated on `ham10000_test.csv` (`scripts/evaluate_internal_test.py`).

**Table 6: HAM10000 Internal Test Evaluation (`n = 1,467`, Ranked by Macro F1)**
| Rank | ID | Architecture | Strategy | Accuracy | Macro Prec | Macro Rec | Macro F1 | Balanced Acc | Macro ROC-AUC |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `EXP-03` | EfficientNet-B0 | Weighted Random Sampling | **0.8453** | **0.7841** | 0.7475 | **0.7600** | 0.7475 | 0.9719 |
| 2 | `EXP-06` | ResNet50 | Class-Weighted Loss | 0.8439 | 0.7282 | **0.7667** | 0.7385 | **0.7667** | **0.9729** |
| 3 | `EXP-01` | EfficientNet-B0 | Baseline | 0.8371 | 0.7519 | 0.7155 | 0.7168 | 0.7155 | 0.9647 |
| 4 | `EXP-05` | ResNet50 | Baseline | 0.8384 | 0.7475 | 0.7054 | 0.7127 | 0.7054 | 0.9666 |
| 5 | `EXP-07` | ResNet50 | Weighted Random Sampling | 0.8384 | 0.7400 | 0.6936 | 0.7109 | 0.6936 | 0.9618 |
| 6 | `EXP-02` | EfficientNet-B0 | Class-Weighted Loss | 0.8132 | 0.6783 | 0.7472 | 0.7058 | 0.7472 | 0.9627 |
| 7 | `EXP-04` | EfficientNet-B0 | Focal Loss | 0.8153 | 0.6756 | 0.7363 | 0.7003 | 0.7363 | 0.9611 |
| 8 | `EXP-08` | ResNet50 | Focal Loss | 0.8125 | 0.6974 | 0.7115 | 0.6930 | 0.7115 | 0.9628 |

`EXP-03` achieved the highest Macro F1 (`0.7600`) and accuracy (`0.8453`), while `EXP-06` achieved the highest balanced accuracy (`0.7667`) and macro ROC-AUC (`0.9729`). Based on the pre-specified primary criterion (validation and internal test Macro F1), `EXP-03` was selected for independent external evaluation.

---

## 10. External Evaluation and Cross-Dataset Generalization (`EXP-03` on BCN20000)

Evaluating `EXP-03` unchanged on `bcn20000_external_test.csv` (`n = 16,284`, `scripts/evaluate_external_bcn20000.py`) revealed a marked generalization gap between internal and external cohorts.

**Table 7: BCN20000 External Evaluation (`EXP-03`, `n = 16,284`)**
| Metric | Value |
| --- | ---: |
| Accuracy | 0.5410 |
| Macro Precision | 0.4438 |
| Macro Recall | 0.4210 |
| Macro F1 | 0.4061 |
| Balanced Accuracy | 0.4210 |
| Macro ROC-AUC (OvR) | 0.8341 |

**Table 8: Cross-Dataset Performance Comparison (`EXP-03`: HAM10000 Internal vs. BCN20000 External)**
| Metric | HAM10000 Internal (`n = 1,467`) | BCN20000 External (`n = 16,284`) | Difference (Ext − Int) |
| --- | ---: | ---: | ---: |
| Accuracy | 0.8453 | 0.5410 | -0.3042 |
| Macro F1 | 0.7600 | 0.4061 | -0.3539 |
| Balanced Accuracy | 0.7475 | 0.4210 | -0.3265 |
| Macro Precision | 0.7841 | 0.4438 | -0.3403 |
| Macro Recall | 0.7475 | 0.4210 | -0.3265 |
| Macro ROC-AUC (OvR) | 0.9719 | 0.8341 | -0.1378 |

While thresholded classification metrics dropped by `30.42` to `35.39` percentage points, macro OvR ROC-AUC remained `0.8341`, indicating partial preservation of ranking discrimination despite severe calibration and decision-boundary degradation under class-prior shift (`nv`: `67.55%` in HAM10000 train vs. `34.68%` in BCN20000; `mel`: `10.88%` vs. `24.58%`; `bcc`: `5.10%` vs. `22.57%`) and institutional/anatomical differences (`617` acral/mucosal lesions and `4,148` head/neck lesions in BCN20000).

---

## 11. Statistical Analysis

Because multiple images can belong to the same physical lesion (`1,467` HAM10000 test images across `1,120` `lesion_id` clusters; `16,284` BCN20000 images across `4,591` `clinical_lesion_id` clusters; `0` multi-label clusters), statistical inference was conducted using **stratified lesion-cluster bootstrap** (`B = 2,000` replicates, `seed = 42`, `src/evaluation/statistical_analysis.py`), where lesion clusters are the resampling units and metrics are computed over all images belonging to the sampled clusters. Undefined per-class replicates (observed in `2 / 2,000` replicates for `df` precision in `EXP-05` and `EXP-08`) were preserved as `NaN` rather than zero-filled.

For paired model comparisons on HAM10000, we used **paired lesion-cluster permutation tests** (`5,000` replicates, `seed = 42`, randomly swapping Model A and Model B predictions per lesion cluster with probability `0.5`, $p = (\text{count}(|\Delta_{\text{perm}}| \ge |\Delta_{\text{obs}}|) + 1) / 5001$), with **Holm–Bonferroni** correction ($\alpha = 0.05$) applied separately per metric family (`m = 8` comparisons). Ordinary image-level McNemar testing was omitted due to intra-lesion dependence, and lesion-level McNemar was omitted to avoid arbitrary multi-image label aggregation assumptions.

**Table 9: 95% Lesion-Cluster Bootstrap Confidence Intervals**
| Dataset | ID | Accuracy (95% CI) | Macro F1 (95% CI) | Balanced Acc (95% CI) | Macro ROC-AUC (95% CI) |
| --- | --- | --- | --- | --- | --- |
| HAM10000 | `EXP-01` | 0.8371 [0.8159, 0.8572] | 0.7168 [0.6629, 0.7625] | 0.7155 [0.6604, 0.7669] | 0.9647 [0.9527, 0.9736] |
| HAM10000 | `EXP-02` | 0.8132 [0.7920, 0.8370] | 0.7058 [0.6530, 0.7567] | 0.7472 [0.6891, 0.8062] | 0.9627 [0.9523, 0.9723] |
| HAM10000 | `EXP-03` | 0.8453 [0.8255, 0.8657] | 0.7600 [0.7038, 0.8066] | 0.7475 [0.6880, 0.8044] | 0.9719 [0.9655, 0.9782] |
| HAM10000 | `EXP-04` | 0.8153 [0.7939, 0.8373] | 0.7003 [0.6499, 0.7475] | 0.7363 [0.6765, 0.7957] | 0.9611 [0.9473, 0.9727] |
| HAM10000 | `EXP-05` | 0.8384 [0.8181, 0.8592] | 0.7127 [0.6503, 0.7655] | 0.7054 [0.6477, 0.7641] | 0.9666 [0.9574, 0.9748] |
| HAM10000 | `EXP-06` | 0.8439 [0.8224, 0.8651] | 0.7385 [0.6831, 0.7898] | 0.7667 [0.7107, 0.8226] | 0.9729 [0.9666, 0.9793] |
| HAM10000 | `EXP-07` | 0.8384 [0.8182, 0.8593] | 0.7109 [0.6513, 0.7616] | 0.6936 [0.6345, 0.7522] | 0.9618 [0.9512, 0.9711] |
| HAM10000 | `EXP-08` | 0.8125 [0.7906, 0.8354] | 0.6930 [0.6313, 0.7517] | 0.7115 [0.6552, 0.7693] | 0.9628 [0.9548, 0.9709] |
| BCN20000 | `EXP-03` | 0.5410 [0.5287, 0.5532] | 0.4061 [0.3823, 0.4298] | 0.4210 [0.3958, 0.4479] | 0.8341 [0.8232, 0.8453] |

**Table 10: Paired Model Comparison Results on HAM10000 (Holm–Bonferroni Per Metric Family, `m = 8`)**
| Comparison | Δ Macro F1 (95% CI) | Raw p (F1) | Holm p (F1) | Δ Balanced Acc (95% CI) | Holm p (Bal Acc) | Δ Accuracy (95% CI) | Holm p (Acc) |
| --- | --- | ---: | ---: | --- | ---: | --- | ---: |
| `EXP-02` vs `EXP-01` | -0.0110 [-0.0481, +0.0358] | 0.6321 | 1.0000 | +0.0317 [-0.0100, +0.0830] | 1.0000 | -0.0239 [-0.0434, -0.0048] | 0.1648 |
| `EXP-03` vs `EXP-01` | +0.0432 [-0.0009, +0.0945] | 0.0626 | 0.5007 | +0.0320 [-0.0094, +0.0842] | 1.0000 | +0.0082 [-0.0088, +0.0261] | 1.0000 |
| `EXP-04` vs `EXP-01` | -0.0166 [-0.0603, +0.0384] | 0.5289 | 1.0000 | +0.0208 [-0.0269, +0.0806] | 1.0000 | -0.0218 [-0.0408, -0.0027] | 0.1648 |
| `EXP-06` vs `EXP-05` | +0.0258 [-0.0155, +0.0749] | 0.2917 | 1.0000 | +0.0613 [+0.0209, +0.1110] | 0.0592 | +0.0055 [-0.0138, +0.0248] | 1.0000 |
| `EXP-07` vs `EXP-05` | -0.0018 [-0.0369, +0.0370] | 0.9200 | 1.0000 | -0.0118 [-0.0458, +0.0243] | 1.0000 | +0.0000 [-0.0206, +0.0192] | 1.0000 |
| `EXP-08` vs `EXP-05` | -0.0197 [-0.0523, +0.0142] | 0.2747 | 1.0000 | +0.0061 [-0.0280, +0.0408] | 1.0000 | -0.0259 [-0.0471, -0.0049] | 0.1648 |
| `EXP-03` vs `EXP-06` | +0.0215 [-0.0201, +0.0646] | 0.3137 | 1.0000 | -0.0192 [-0.0648, +0.0290] | 1.0000 | +0.0014 [-0.0170, +0.0216] | 1.0000 |
| `EXP-01` vs `EXP-05` | +0.0041 [-0.0494, +0.0608] | 0.8886 | 1.0000 | +0.0101 [-0.0427, +0.0618] | 1.0000 | -0.0014 [-0.0226, +0.0193] | 1.0000 |

**Table 11: Class-Wise Performance with 95% Cluster-Bootstrap CIs (`EXP-03`)**
| Class | HAM Support | HAM Precision (95% CI) | HAM Recall (95% CI) | HAM F1 (95% CI) | BCN Support | BCN Precision (95% CI) | BCN Recall (95% CI) | BCN F1 (95% CI) | BCN ROC-AUC (95% CI) |
| --- | ---: | --- | --- | --- | ---: | --- | --- | --- | --- |
| `akiec` | 44 | 0.6957 [0.5778, 0.8223] | 0.7273 [0.5945, 0.8685] | 0.7111 [0.6023, 0.8132] | 1,088 | 0.2031 [0.1724, 0.2350] | 0.3162 [0.2707, 0.3610] | 0.2473 [0.2118, 0.2818] | 0.7798 [0.7581, 0.8005] |
| `bcc` | 71 | 0.7059 [0.6118, 0.8046] | 0.8451 [0.7538, 0.9254] | 0.7692 [0.6923, 0.8391] | 3,676 | 0.7578 [0.7285, 0.7862] | 0.3874 [0.3638, 0.4119] | 0.5127 [0.4880, 0.5378] | 0.8608 [0.8492, 0.8716] |
| `bkl` | 172 | 0.7600 [0.6943, 0.8296] | 0.6628 [0.5815, 0.7423] | 0.7081 [0.6469, 0.7688] | 1,551 | 0.2858 [0.2565, 0.3163] | 0.4384 [0.3978, 0.4792] | 0.3461 [0.3144, 0.3797] | 0.7745 [0.7529, 0.7938] |
| `df` | 15 | 0.9000 [0.7000, 1.0000] | 0.6000 [0.3076, 0.9231] | 0.7200 [0.4348, 0.9286] | 168 | 0.1053 [0.0716, 0.1415] | 0.2143 [0.1421, 0.2937] | 0.1412 [0.0969, 0.1886] | 0.8856 [0.8452, 0.9205] |
| `mel` | 172 | 0.6047 [0.5268, 0.6821] | 0.6047 [0.5079, 0.7024] | 0.6047 [0.5267, 0.6796] | 4,003 | 0.6913 [0.6561, 0.7259] | 0.3530 [0.3225, 0.3833] | 0.4673 [0.4349, 0.4981] | 0.7842 [0.7661, 0.8012] |
| `nv` | 971 | 0.9176 [0.9001, 0.9351] | 0.9289 [0.9092, 0.9477] | 0.9232 [0.9097, 0.9359] | 5,647 | 0.6212 [0.6067, 0.6363] | 0.8599 [0.8454, 0.8737] | 0.7213 [0.7089, 0.7341] | 0.8698 [0.8602, 0.8791] |
| `vasc` | 22 | 0.9048 [0.7297, 1.0000] | 0.8636 [0.6538, 1.0000] | 0.8837 [0.7391, 1.0000] | 151 | 0.4419 [0.3051, 0.5899] | 0.3775 [0.2317, 0.5305] | 0.4071 [0.2636, 0.5445] | 0.8839 [0.8308, 0.9400] |

---

## 12. Explainability and Error Analysis

Grad-CAM [5] was applied to `EXP-03` targeting `model.features[-1]` (`1280 × 7 × 7` spatial feature map prior to `AdaptiveAvgPool2d(1)`) across `34` representative images (`17` HAM10000, `17` BCN20000; `src/evaluation/gradcam.py`, `scripts/run_gradcam_and_error_analysis.py`).

**Table 12: Error Analysis Summary (`EXP-03`)**
| Metric | HAM10000 Internal (`n = 1,467`) | BCN20000 External (`n = 16,284`) |
| --- | ---: | ---: |
| Correct Predictions | 1,240 (84.53%) | 8,810 (54.10%) |
| Incorrect Predictions | 227 (15.47%) | 7,474 (45.90%) |
| High-Confidence Errors (`conf ≥ 0.90`) | 53 | 2,759 |
| Very High-Confidence Errors (`conf ≥ 0.99`) | 10 | 935 |
| Mean Confidence (Correct / Incorrect) | 0.9391 / 0.7466 | 0.8780 / 0.7685 |
| Top Confusion Pairs | `mel → nv` (47), `nv → mel` (43), `bkl → nv` (27) | `mel → nv` (1,478), `bcc → akiec` (854), `bcc → nv` (712), `mel → bkl` (703) |

The most clinically concerning external failure mode is **melanoma-to-nevus misclassification** (`1,478` cases, `36.9%` of BCN20000 melanomas, mean confidence `0.8299`, max `1.0000`). Combined with `935` external errors at confidence $\ge 0.99$, these findings indicate potential overconfidence under domain shift. Grad-CAM maps indicate coarse spatial localization (`7 × 7`) on lesion cores or peripheral artifacts, but do not establish clinical reasoning or causal feature attribution.

---

## 13. Discussion

On HAM10000 internal testing, `EXP-03` (`EfficientNet-B0 + WRS`) achieved the highest Macro F1 (`0.7600`) and `EXP-06` (`ResNet50 + Class-Weighted Loss`) achieved the highest balanced accuracy (`0.7667`), yet paired cluster-level permutation tests showed no statistically significant differences after Holm–Bonferroni correction. This highlights that apparent point-estimate gains on moderately sized internal test sets (`1,120` lesions, with `df = 15` and `vasc = 22`) carry substantial statistical uncertainty. Across cohorts, `EXP-03` exhibited non-overlapping 95% cluster-bootstrap CIs between HAM10000 and BCN20000 on all six overall metrics, providing strong descriptive evidence of a cross-dataset generalization gap driven by class-prior shift, institutional acquisition differences, and challenging anatomical sites.

---

## 14. Limitations

1. **Cross-Dataset Domain Shift:** Substantial differences in class priors, dermoscope resolution (`600 × 450` vs. `1024 × 1024`), and anatomical sites (`617` acral/mucosal lesions in BCN20000).
2. **Rare-Class Uncertainty:** Small HAM10000 test counts for `df` (`15`) and `vasc` (`22`) yield wide confidence intervals.
3. **Closed-Set Label Mapping:** `bkl` merges `Seborrheic keratosis` + `Solar lentigo`; `1,156` unlabeled and `1,506` out-of-taxonomy/metastatic BCN20000 images are excluded.
4. **Absence of Patient Identifiers:** Splitting grouped by `lesion_id` rather than patient ID (unavailable in HAM10000 metadata).
5. **No Calibration or Clinical Validation:** Probability calibration (e.g., ECE/Brier score) and prospective clinical utility were not evaluated; the system is not a clinical diagnostic device.

---

## 15. Conclusion and Future Work

This study presented a reproducible, lesion-grouped evaluation of EfficientNet-B0 and ResNet50 across four class-imbalance strategies on HAM10000, followed by independent external validation on BCN20000. While `EXP-03` achieved `84.53%` accuracy and `0.7600` Macro F1 internally, external Macro F1 fell to `0.4061` despite `0.8341` macro ROC-AUC, with `1,478` melanoma-to-nevus errors and `2,759` high-confidence external misclassifications. Future work will focus on probability calibration, multi-source domain adaptation, open-set rejection for unseen diagnoses, additional external cohorts, prospective clinical evaluation, and lightweight inference/mobile prototype deployment.

---

## References

[1] P. Tschandl, C. Rosendahl, and H. Kittler, "The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions," *Scientific Data*, vol. 5, 180161, 2018, doi: `10.1038/sdata.2018.161`.

[2] C. Hernández-Pérez, M. Combalia, S. Podlipnik, *et al.*, "BCN20000: Dermoscopic Lesions in the Wild," *Scientific Data*, vol. 11, 641, 2024, doi: `10.1038/s41597-024-03387-w`.

[3] M. Tan and Q. V. Le, "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks," in *Proceedings of the 36th International Conference on Machine Learning (ICML)*, vol. 97, PMLR, pp. 6105–6114, 2019.

[4] K. He, X. Zhang, S. Ren, and J. Sun, "Deep Residual Learning for Image Recognition," in *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, pp. 770–778, 2016, doi: `10.1109/CVPR.2016.90`.

[5] R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, "Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization," in *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, pp. 618–626, 2017, doi: `10.1109/ICCV.2017.74`.

[6] T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Dollár, "Focal Loss for Dense Object Detection," in *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, pp. 2999–3007, 2017, doi: `10.1109/ICCV.2017.324`.

[7] K. Shahzad, M. Wasim, I. M. Pires, and N. M. Garcia, "Multi-classification of skin lesions using a deep learning-based convolutional neural network," *Procedia Computer Science*, vol. 241, pp. 588–593, 2024, doi: `10.1016/j.procs.2024.08.085`.

[8] S. S. Samsudin, H. Arof, S. W. Harun, A. W. A. Wahab, and M. Y. I. Idris, "Skin Lesion Classification Using Multi-Resolution Empirical Mode Decomposition and Local Binary Pattern," *PLOS ONE*, vol. 17, no. 9, e0274896, 2022, doi: `10.1371/journal.pone.0274896`.
