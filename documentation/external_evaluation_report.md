# Step 10: External Evaluation Report on BCN20000 (`EXP-03`)

- **Selected Model:** `EXP-03` (`efficientnet_b0` + `weighted_random_sampling`)
- **Checkpoint:** `/Users/rahul/Downloads/selected paper/Skin_Lesion_Research/models/efficientnet_b0/EXP-03_efficientnet_b0_weighted_sampling/best_model.pt` (epoch `20`)
- **External Dataset:** `datasets/splits/bcn20000_external_test.csv` (`16,284` mapped images)
- **Device:** `mps` | **Batch Size:** `16` | **Evaluated At (UTC):** `2026-12-18T04:30:58.741937+00:00`

## 1. Cross-Dataset Generalization Summary (HAM10000 Internal Test vs. BCN20000 External Test)
| Metric | HAM10000 Internal Test (`n = 1,467`) | BCN20000 External Test (`n = 16,284`) | Difference (Ext − Int) |
| --- | ---: | ---: | ---: |
| Accuracy | 0.8453 | 0.5410 | -0.3042 |
| Macro F1 | 0.7600 | 0.4061 | -0.3539 |
| Balanced Accuracy | 0.7475 | 0.4210 | -0.3265 |
| Macro Precision | 0.7841 | 0.4438 | -0.3403 |
| Macro Recall | 0.7475 | 0.4210 | -0.3265 |
| Macro ROC-AUC (OvR) | 0.9719 | 0.8341 | -0.1378 |

## 2. Per-Class Performance Comparison
| Class | HAM Support | HAM F1 | HAM Recall | BCN Support | BCN Prec | BCN Recall | BCN F1 | BCN ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `akiec` | 44 | 0.7111 | 0.7273 | 1,088 | 0.2031 | 0.3162 | 0.2473 | 0.7798 |
| `bcc` | 71 | 0.7692 | 0.8451 | 3,676 | 0.7578 | 0.3874 | 0.5127 | 0.8608 |
| `bkl` | 172 | 0.7081 | 0.6628 | 1,551 | 0.2858 | 0.4384 | 0.3461 | 0.7745 |
| `df` | 15 | 0.7200 | 0.6000 | 168 | 0.1053 | 0.2143 | 0.1412 | 0.8856 |
| `mel` | 172 | 0.6047 | 0.6047 | 4,003 | 0.6913 | 0.3530 | 0.4673 | 0.7842 |
| `nv` | 971 | 0.9232 | 0.9289 | 5,647 | 0.6212 | 0.8599 | 0.7213 | 0.8698 |
| `vasc` | 22 | 0.8837 | 0.8636 | 151 | 0.4419 | 0.3775 | 0.4071 | 0.8839 |

## 3. Domain Shift & Methodological Limitations
1. **Class-Prior Shift:** HAM10000 training is dominated by `nv` (`67.55%`) with `10.88%` `mel` and `5.10%` `bcc`, whereas BCN20000 mapped external test has `34.68%` `nv` (`5,647`), `24.58%` `mel` (`4,003`), and `22.57%` `bcc` (`3,676`).
2. **Acquisition & Institutional Shift:** HAM10000 (`600 × 450` native, Vienna/Queensland) vs. BCN20000 (`1024 × 1024` native, single-center Hospital Clínic Barcelona, including lesions exceeding the dermoscope aperture).
3. **Anatomical-Site Shift:** BCN20000 includes `617` special-site lesions (`558` `acral palms or soles`, `59` `oral or genital`) and `4,148` `Head and neck` lesions.
4. **BKL Label Mapping Limitation:** `bkl` (`1,551`) combines `Seborrheic keratosis` (`1,268`) and `Solar lentigo` (`283`) to match HAM10000's `bkl` definition (Tschandl et al., 2018).
5. **Closed-Set Exclusions:** `1,156` unlabeled BCN20000 images and `1,506` out-of-taxonomy/metastatic images (`633` `Melanoma metastasis`, `559` `Squamous cell carcinoma, NOS`, `314` `Scar`) are excluded from 7-class evaluation.
