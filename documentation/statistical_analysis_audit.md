# Step 12: Statistical Analysis Read-Only Audit

**Project:** `Skin_Lesion_Research`  
**Paper:** *Cross-Dataset Generalization of EfficientNet-B0 and ResNet50 for Multi-Class Skin Lesion Classification*

All existing checkpoints, predictions, and evaluation metrics were preserved unchanged.

---

## 1. Files Inspected

- **HAM10000 Internal Test Split:** `datasets/splits/ham10000_test.csv` (`1,467` images, `1,120` unique `lesion_id` values)
- **BCN20000 External Test Split:** `datasets/splits/bcn20000_external_test.csv` (`16,284` images, `4,591` unique `clinical_lesion_id` values)
- **Internal Test Predictions & Metrics (`EXP-01`–`EXP-08`):**
  - `results/evaluation/EXP-01_efficientnet_b0_baseline/{predictions.csv,metrics.json}`
  - `results/evaluation/EXP-02_efficientnet_b0_class_weighted/{predictions.csv,metrics.json}`
  - `results/evaluation/EXP-03_efficientnet_b0_weighted_sampling/{predictions.csv,metrics.json}`
  - `results/evaluation/EXP-04_efficientnet_b0_focal_loss/{predictions.csv,metrics.json}`
  - `results/evaluation/EXP-05_resnet50_baseline/{predictions.csv,metrics.json}`
  - `results/evaluation/EXP-06_resnet50_class_weighted/{predictions.csv,metrics.json}`
  - `results/evaluation/EXP-07_resnet50_weighted_sampling/{predictions.csv,metrics.json}`
  - `results/evaluation/EXP-08_resnet50_focal_loss/{predictions.csv,metrics.json}`
  - `results/evaluation/internal_test_comparison.{csv,json}`
- **External Test Predictions & Metrics (`EXP-03`):**
  - `results/evaluation/EXP-03_bcn20000_external/{predictions.csv,metrics.json}`

---

## 2. Data Availability & Validation Results

| Check | HAM10000 (`EXP-01`–`EXP-08`) | BCN20000 (`EXP-03`) |
| --- | --- | --- |
| Sample count | `1,467` (all 8 files) | `16,284` |
| Exact `image_id` alignment with split CSV | `True` (all 8 files) | `True` |
| Exact `true_label` alignment with split CSV | `True` (all 8 files) | `True` |
| Probability columns (`prob_akiec` .. `prob_vasc`) | Present, `0` NaNs, all rows sum to `1.0` | Present, `0` NaNs, all rows sum to `1.0` |
| Paired comparison readiness | Full 1-to-1 sample alignment across all 8 models | Independent external dataset (`0` overlap with HAM10000) |
| Statistical tooling | `scipy.stats.binomtest`, `scipy.stats.chi2`, `numpy`, `scikit-learn` available | Available |

**Columns verified:**
- HAM10000 `predictions.csv`: `['image_id', 'true_label', 'true_label_idx', 'predicted_label', 'predicted_label_idx', 'prob_akiec', 'prob_bcc', 'prob_bkl', 'prob_df', 'prob_mel', 'prob_nv', 'prob_vasc']`
- BCN20000 `predictions.csv`: `['image_id', 'true_label', 'predicted_label', 'prob_akiec', 'prob_bcc', 'prob_bkl', 'prob_df', 'prob_mel', 'prob_nv', 'prob_vasc']`

---

## 3. Recommended Statistical Methods

### A. Stratified Bootstrap Confidence Intervals (`B = 2,000`, `seed = 42`, 95% CI)
- **Metrics:** Accuracy, Macro F1, Balanced Accuracy, Macro Precision, Macro Recall, and Macro OvR ROC-AUC.
- **Method:** Stratified percentile bootstrap resampling (2.5th and 97.5th percentiles) within each of the 7 canonical classes (`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`) so every resample preserves the exact class support (critical for rare classes like `df` with `n = 15` and `vasc` with `n = 22` in HAM10000 test).
- **Resampling Unit & Limitation:** Resampling is performed at the **image level** to preserve exact per-class support. Because HAM10000 test (`1,467` images / `1,120` lesions) and BCN20000 (`16,284` images / `4,591` lesions) contain multiple images per lesion, image-level bootstrap CIs may slightly underestimate variance relative to lesion-clustered resampling; this should be documented explicitly.

### B. Paired Model Comparisons on HAM10000 Internal Test (McNemar's Test)
- **Method:** Exact two-sided McNemar's test (`scipy.stats.binomtest` on discordant pairs `n01, n10`, plus continuity-corrected McNemar χ² for large discordant counts) on paired correctness indicators (`y_pred == y_true`).
- **Scientifically Justified Comparisons (Focused Hypothesis Set):**
  1. **Imbalance strategy vs. baseline within EfficientNet-B0:** `EXP-03` vs `EXP-01`, `EXP-02` vs `EXP-01`, `EXP-04` vs `EXP-01`.
  2. **Imbalance strategy vs. baseline within ResNet50:** `EXP-06` vs `EXP-05`, `EXP-07` vs `EXP-05`, `EXP-08` vs `EXP-05`.
  3. **Top EfficientNet-B0 vs. Top ResNet50:** `EXP-03` vs `EXP-06`, plus `EXP-01` vs `EXP-05` (baseline architecture comparison).
- **Multiple-Comparison Correction:** Apply **Holm–Bonferroni** step-down correction across the planned family of paired tests (`α = 0.05`) and report both raw `p`-values and Holm-adjusted `p`-values.
- **Limitation:** McNemar's test compares overall accuracy (correct vs. incorrect), not Macro F1 directly; therefore, complement McNemar's test with **paired bootstrap difference CIs for Macro F1 and Balanced Accuracy** (`Δ = metric_A - metric_B`).

### C. External Evaluation Confidence Intervals (`EXP-03` on BCN20000)
- Compute stratified 95% bootstrap CIs (`B = 2,000`, `seed = 42`) for all 6 overall metrics and class-wise metrics on BCN20000 (`n = 16,284`), strictly descriptive and independent (no model selection or tuning).

### D. Class-Wise Analysis (Including Rare Classes `df` and `vasc`)
- Report per-class precision, recall, F1, and OvR ROC-AUC with stratified 95% bootstrap CIs for `EXP-03` (HAM10000 vs. BCN20000) and `EXP-06` (HAM10000), noting wide CI widths for `df` (`n = 15`) and `vasc` (`n = 22`) on HAM10000 internal test.

---

## 4. Proposed Implementation Files & Output Structure (Next Stage)

- **Module:** `src/evaluation/statistics.py` (stratified bootstrap CIs, paired bootstrap metric differences, exact McNemar's test + Holm–Bonferroni correction, class-wise CIs)
- **Runner:** `scripts/run_statistical_analysis.py`
- **Outputs:**
  - `results/evaluation/statistical_analysis/bootstrap_cis_ham10000.csv`
  - `results/evaluation/statistical_analysis/bootstrap_cis_bcn20000_exp03.csv`
  - `results/evaluation/statistical_analysis/classwise_cis_ham_vs_bcn_exp03.csv`
  - `results/evaluation/statistical_analysis/mcnemar_pairwise_tests.csv`
  - `results/evaluation/statistical_analysis/statistical_summary.json`
  - `documentation/statistical_analysis_report.md`

**Blockers:** None. All required data, labels, probabilities, and statistical libraries are verified and ready.
