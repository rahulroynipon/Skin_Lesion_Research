# Step 12: Statistical Analysis Report

All existing checkpoints, predictions, and evaluation metrics were preserved unchanged.

## 1. Statistical Methodology & Reproducibility
- **Bootstrap:** Stratified **lesion-cluster** bootstrap (`B = 2,000` replicates, `seed = 42`, 95% percentile CIs).
- **HAM10000 Internal Test:** `1,467` images grouped into **1,120** unique `lesion_id` clusters (`0` multi-label clusters).
- **BCN20000 External Test (`EXP-03` only):** `16,284` images grouped into **4,591** unique `clinical_lesion_id` clusters (`0` multi-label clusters).
- **Paired Model Comparisons:** Paired lesion-cluster bootstrap difference CIs (`B = 2,000`, shared clusters) + paired lesion-cluster permutation hypothesis tests (`5,000` replicates, `seed = 42`).
  - *Null hypothesis ($H_0$):* Model A and Model B predictions are exchangeable at the lesion-cluster level.
  - *Permutation procedure:* For each of the `1,120` HAM10000 `lesion_id` clusters independently, all image predictions belonging to that lesion are swapped between Model A and Model B with probability `0.5`, preserving within-lesion correlation and sample alignment.
  - *Two-sided p-value:* $p = (\text{count}(|\Delta_{\text{perm}}| \ge |\Delta_{\text{obs}}|) + 1) / (5000 + 1)$.
- **Multiple-Comparison Correction Rule (Finalized):** **Holm–Bonferroni** step-down adjustment (`α = 0.05`) is applied **separately per metric family** (`m = 8` planned comparisons for Macro F1, `m = 8` for Balanced Accuracy, and `m = 8` for Accuracy), rather than pooling `8 × 3 = 24` tests into a single family.
- **McNemar's Test Status:** Ordinary image-level McNemar's test was **not** used as primary evidence due to repeated images per lesion; lesion-level McNemar was **not performed** because aggregating multiple image predictions per lesion into a single label introduces arbitrary tie-breaking/averaging assumptions not used during model inference.

## 2. HAM10000 Internal Test 95% Cluster-Bootstrap Confidence Intervals (`n = 1,467`, `1,120` lesions)
| ID | Accuracy (95% CI) | Macro F1 (95% CI) | Balanced Acc (95% CI) | Macro ROC-AUC (95% CI) |
| --- | --- | --- | --- | --- |
| EXP-01 | 0.8371 [0.8159, 0.8572] | 0.7168 [0.6629, 0.7625] | 0.7155 [0.6604, 0.7669] | 0.9647 [0.9527, 0.9736] |
| EXP-02 | 0.8132 [0.7920, 0.8370] | 0.7058 [0.6530, 0.7567] | 0.7472 [0.6891, 0.8062] | 0.9627 [0.9523, 0.9723] |
| EXP-03 | 0.8453 [0.8255, 0.8657] | 0.7600 [0.7038, 0.8066] | 0.7475 [0.6880, 0.8044] | 0.9719 [0.9655, 0.9782] |
| EXP-04 | 0.8153 [0.7939, 0.8373] | 0.7003 [0.6499, 0.7475] | 0.7363 [0.6765, 0.7957] | 0.9611 [0.9473, 0.9727] |
| EXP-05 | 0.8384 [0.8181, 0.8592] | 0.7127 [0.6503, 0.7655] | 0.7054 [0.6477, 0.7641] | 0.9666 [0.9574, 0.9748] |
| EXP-06 | 0.8439 [0.8224, 0.8651] | 0.7385 [0.6831, 0.7898] | 0.7667 [0.7107, 0.8226] | 0.9729 [0.9666, 0.9793] |
| EXP-07 | 0.8384 [0.8182, 0.8593] | 0.7109 [0.6513, 0.7616] | 0.6936 [0.6345, 0.7522] | 0.9618 [0.9512, 0.9711] |
| EXP-08 | 0.8125 [0.7906, 0.8354] | 0.6930 [0.6313, 0.7517] | 0.7115 [0.6552, 0.7693] | 0.9628 [0.9548, 0.9709] |

## 3. BCN20000 External Test 95% Cluster-Bootstrap CIs (`EXP-03`, `n = 16,284`, `4,591` lesions)
| Metric | Point Estimate | 95% Cluster-Bootstrap CI |
| --- | ---: | --- |
| `accuracy` | 0.5410 | [0.5287, 0.5532] |
| `precision_macro` | 0.4438 | [0.4208, 0.4678] |
| `recall_macro` | 0.4210 | [0.3958, 0.4479] |
| `macro_f1` | 0.4061 | [0.3823, 0.4298] |
| `balanced_accuracy` | 0.4210 | [0.3958, 0.4479] |
| `macro_roc_auc_ovr` | 0.8341 | [0.8232, 0.8453] |

## 4. Paired Model Comparisons on HAM10000 (Holm–Bonferroni Per Metric Family, `m = 8`)

### 4.1 Macro F1
| Comparison | Δ Macro F1 (95% CI) | Raw p | Holm p | Sig. (`α = 0.05`) |
| --- | --- | ---: | ---: | --- |
| EXP-02 vs EXP-01 | -0.0110 [-0.0481, +0.0358] | 0.6321 | 1.0000 | No |
| EXP-03 vs EXP-01 | +0.0432 [-0.0009, +0.0945] | 0.0626 | 0.5007 | No |
| EXP-04 vs EXP-01 | -0.0166 [-0.0603, +0.0384] | 0.5289 | 1.0000 | No |
| EXP-06 vs EXP-05 | +0.0258 [-0.0155, +0.0749] | 0.2917 | 1.0000 | No |
| EXP-07 vs EXP-05 | -0.0018 [-0.0369, +0.0370] | 0.9200 | 1.0000 | No |
| EXP-08 vs EXP-05 | -0.0197 [-0.0523, +0.0142] | 0.2747 | 1.0000 | No |
| EXP-03 vs EXP-06 | +0.0215 [-0.0201, +0.0646] | 0.3137 | 1.0000 | No |
| EXP-01 vs EXP-05 | +0.0041 [-0.0494, +0.0608] | 0.8886 | 1.0000 | No |

### 4.2 Balanced Accuracy
| Comparison | Δ Balanced Acc (95% CI) | Raw p | Holm p | Sig. (`α = 0.05`) |
| --- | --- | ---: | ---: | --- |
| EXP-02 vs EXP-01 | +0.0317 [-0.0100, +0.0830] | 0.1838 | 1.0000 | No |
| EXP-03 vs EXP-01 | +0.0320 [-0.0094, +0.0842] | 0.1804 | 1.0000 | No |
| EXP-04 vs EXP-01 | +0.0208 [-0.0269, +0.0806] | 0.4347 | 1.0000 | No |
| EXP-06 vs EXP-05 | +0.0613 [+0.0209, +0.1110] | 0.0074 | 0.0592 | No |
| EXP-07 vs EXP-05 | -0.0118 [-0.0458, +0.0243] | 0.5407 | 1.0000 | No |
| EXP-08 vs EXP-05 | +0.0061 [-0.0280, +0.0408] | 0.7245 | 1.0000 | No |
| EXP-03 vs EXP-06 | -0.0192 [-0.0648, +0.0290] | 0.4185 | 1.0000 | No |
| EXP-01 vs EXP-05 | +0.0101 [-0.0427, +0.0618] | 0.7291 | 1.0000 | No |

### 4.3 Accuracy
| Comparison | Δ Accuracy (95% CI) | Raw p | Holm p | Sig. (`α = 0.05`) |
| --- | --- | ---: | ---: | --- |
| EXP-02 vs EXP-01 | -0.0239 [-0.0434, -0.0048] | 0.0234 | 0.1648 | No |
| EXP-03 vs EXP-01 | +0.0082 [-0.0088, +0.0261] | 0.4183 | 1.0000 | No |
| EXP-04 vs EXP-01 | -0.0218 [-0.0408, -0.0027] | 0.0268 | 0.1648 | No |
| EXP-06 vs EXP-05 | +0.0055 [-0.0138, +0.0248] | 0.6341 | 1.0000 | No |
| EXP-07 vs EXP-05 | +0.0000 [-0.0206, +0.0192] | 1.0000 | 1.0000 | No |
| EXP-08 vs EXP-05 | -0.0259 [-0.0471, -0.0049] | 0.0206 | 0.1648 | No |
| EXP-03 vs EXP-06 | +0.0014 [-0.0170, +0.0216] | 0.9478 | 1.0000 | No |
| EXP-01 vs EXP-05 | -0.0014 [-0.0226, +0.0193] | 0.9538 | 1.0000 | No |

## 5. Class-Wise 95% Cluster-Bootstrap CIs (`EXP-03`: HAM10000 vs. BCN20000)

### 5.1 HAM10000 Internal Test (`n = 1,467`)
| Class | Support | Precision (95% CI) | Recall (95% CI) | F1 (95% CI) | OvR ROC-AUC (95% CI) |
| --- | ---: | --- | --- | --- | --- |
| `akiec` | 44 | 0.6957 [0.5778, 0.8223] | 0.7273 [0.5945, 0.8684] | 0.7111 [0.6023, 0.8132] | 0.9915 [0.9853, 0.9961] |
| `bcc` | 71 | 0.7059 [0.6118, 0.8046] | 0.8451 [0.7538, 0.9254] | 0.7692 [0.6923, 0.8391] | 0.9867 [0.9773, 0.9938] |
| `bkl` | 172 | 0.7600 [0.6943, 0.8296] | 0.6628 [0.5815, 0.7423] | 0.7081 [0.6469, 0.7688] | 0.9509 [0.9267, 0.9697] |
| `df` | 15 | 0.9000 [0.7000, 1.0000] | 0.6000 [0.3076, 0.9231] | 0.7200 [0.4348, 0.9286] | 0.9929 [0.9858, 0.9995] |
| `mel` | 172 | 0.6047 [0.5268, 0.6821] | 0.6047 [0.5079, 0.7024] | 0.6047 [0.5267, 0.6796] | 0.9239 [0.9002, 0.9466] |
| `nv` | 971 | 0.9176 [0.9001, 0.9351] | 0.9289 [0.9092, 0.9477] | 0.9232 [0.9097, 0.9359] | 0.9599 [0.9493, 0.9695] |
| `vasc` | 22 | 0.9048 [0.7297, 1.0000] | 0.8636 [0.6538, 1.0000] | 0.8837 [0.7391, 1.0000] | 0.9976 [0.9925, 1.0000] |

### 5.2 BCN20000 External Test (`n = 16,284`)
| Class | Support | Precision (95% CI) | Recall (95% CI) | F1 (95% CI) | OvR ROC-AUC (95% CI) |
| --- | ---: | --- | --- | --- | --- |
| `akiec` | 1,088 | 0.2031 [0.1724, 0.2350] | 0.3162 [0.2707, 0.3610] | 0.2473 [0.2118, 0.2818] | 0.7798 [0.7581, 0.8005] |
| `bcc` | 3,676 | 0.7578 [0.7285, 0.7862] | 0.3874 [0.3638, 0.4119] | 0.5127 [0.4880, 0.5378] | 0.8608 [0.8492, 0.8716] |
| `bkl` | 1,551 | 0.2858 [0.2565, 0.3163] | 0.4384 [0.3978, 0.4792] | 0.3461 [0.3144, 0.3797] | 0.7745 [0.7529, 0.7938] |
| `df` | 168 | 0.1053 [0.0716, 0.1415] | 0.2143 [0.1421, 0.2937] | 0.1412 [0.0969, 0.1886] | 0.8856 [0.8452, 0.9205] |
| `mel` | 4,003 | 0.6913 [0.6561, 0.7259] | 0.3530 [0.3225, 0.3833] | 0.4673 [0.4349, 0.4981] | 0.7842 [0.7661, 0.8012] |
| `nv` | 5,647 | 0.6212 [0.6067, 0.6363] | 0.8599 [0.8454, 0.8737] | 0.7213 [0.7089, 0.7341] | 0.8698 [0.8602, 0.8791] |
| `vasc` | 151 | 0.4419 [0.3051, 0.5899] | 0.3775 [0.2317, 0.5305] | 0.4071 [0.2636, 0.5445] | 0.8839 [0.8308, 0.9400] |

## 6. Statistical Interpretation & Limitations
- **Statistical vs. Practical Significance:** Rare classes in HAM10000 internal test (`df`, `15` images; `vasc`, `22` images) yield wide CIs, which contributes to Macro F1 variance across resampling replicates.
- **External Generalization Gap:** All 6 overall metrics and all 7 class-wise F1 scores for `EXP-03` show non-overlapping 95% cluster-bootstrap CIs between HAM10000 internal test and BCN20000 external test, providing strong descriptive evidence of a substantial cross-dataset generalization gap (note: non-overlapping CIs are descriptive evidence across two independent cohorts rather than a formal cross-dataset hypothesis test).
- **No Universal Superiority Claim:** Observed differences reflect performance on these specific institutional datasets and 7-class mapping.
