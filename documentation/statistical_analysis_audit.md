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

## 3. Recommended Statistical Methods (Cluster-Aware Methodology)

> **Critical Clustering Consideration:** Multiple images can originate from the same physical lesion (`1,467` HAM10000 test images across `1,120` unique `lesion_id`s; `16,284` BCN20000 external images across `4,591` unique `clinical_lesion_id`s). Both datasets were verified to have `0` lesions with conflicting labels (`1` unique label per lesion cluster). Because images from the same lesion are statistically dependent, ordinary image-level resampling underestimates variance.

### A. Stratified Lesion-Cluster Bootstrap Confidence Intervals (`B = 2,000`, `seed = 42`, 95% CI)
- **Resampling Unit:** **Lesion clusters** (`lesion_id` for HAM10000; `clinical_lesion_id` for BCN20000).
- **Stratification & Cluster Integrity:** Resample lesion IDs with replacement *within each of the 7 canonical classes* (`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`), keeping all images belonging to a sampled lesion cluster together in every bootstrap replicate.
- **Metrics:** Accuracy, Macro F1, Balanced Accuracy, Macro Precision, Macro Recall, and Macro OvR ROC-AUC (95% percentile CIs: 2.5th–97.5th percentiles).
- **Limitation:** Because cluster sizes vary, total image count per replicate fluctuates slightly while lesion-level class counts remain fixed.

### B. Paired Model Comparisons on HAM10000 Internal Test
- **Primary Method — Paired Lesion-Cluster Bootstrap Differences (`B = 2,000`, `seed = 42`):** For each planned pair `(Model A, Model B)` evaluated on the exact same `1,467` HAM10000 test images, compute `Δ = metric_A - metric_B` (for **Macro F1**, **Balanced Accuracy**, and **Accuracy**) on each shared lesion-cluster bootstrap replicate, reporting 95% CIs and two-sided bootstrap `p`-values (`2 * min(P(Δ <= 0), P(Δ >= 0))`).
- **Supplementary Method — McNemar's Test:**
  - Ordinary image-level McNemar's test (`n = 1,467`) violates independence due to repeated images per lesion (`1,120` lesions) and must **not** be presented as independent-observation evidence without this explicit caveat.
  - As a supplementary sensitivity check, we can also report **lesion-level McNemar's test** (aggregating/selecting one representative prediction or majority/first image per `lesion_id`, `n = 1,120` independent lesions) alongside image-level McNemar for transparency.
- **Planned 8-Comparison Family & Multiple-Comparison Correction:**
  1. EfficientNet-B0 vs. baseline: `EXP-02` vs `EXP-01`, `EXP-03` vs `EXP-01`, `EXP-04` vs `EXP-01`
  2. ResNet50 vs. baseline: `EXP-06` vs `EXP-05`, `EXP-07` vs `EXP-05`, `EXP-08` vs `EXP-05`
  3. Cross-architecture: `EXP-03` vs `EXP-06`, `EXP-01` vs `EXP-05`
  - Apply **Holm–Bonferroni** step-down correction (`α = 0.05`) across the 8 planned comparisons and report both raw and adjusted `p`-values.

### C. External Evaluation Confidence Intervals (`EXP-03` on BCN20000)
- Evaluate **only `EXP-03`** on BCN20000 (`16,284` images, `4,591` `clinical_lesion_id` clusters) using stratified lesion-cluster bootstrap (`B = 2,000`, `seed = 42`), strictly descriptive and independent (never used for model selection or tuning).

### D. Class-Wise Confidence Intervals (Including Rare Classes `df` and `vasc`)
- Compute stratified lesion-cluster 95% bootstrap CIs for per-class precision, recall, F1, and OvR ROC-AUC (`EXP-03` on HAM10000 and BCN20000; `EXP-06` on HAM10000).
- **Rare-class limitation:** In HAM10000 internal test, `df` (`15` images) and `vasc` (`22` images) have very few lesion clusters, yielding wide CIs and occasional undefined precision/F1 if a replicate has zero predicted positives (handled with `zero_division=0` and documented transparently).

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
