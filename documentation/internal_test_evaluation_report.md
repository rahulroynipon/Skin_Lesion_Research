# Step 9: HAM10000 Internal Test Evaluation Report

- **Dataset:** `datasets/splits/ham10000_test.csv` (`1,467` unseen images, `0` lesion overlap with train/val)
- **Canonical Classes (`0`–`6`):** `akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`
- **Device:** `mps` | **Batch Size:** `16` | **Evaluated At (UTC):** `2026-12-18T04:24:36.513946+00:00`

## 1. Overall Internal Test Comparison (Ranked by Macro F1)
| Rank | ID | Model | Strategy | Accuracy | Macro F1 | Balanced Acc | Macro Prec | Macro Rec | Macro ROC-AUC |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | EXP-03 | efficientnet_b0 | weighted_random_sampling | 0.8453 | 0.7600 | 0.7475 | 0.7841 | 0.7475 | 0.9719 |
| 2 | EXP-06 | resnet50 | class_weighted_loss | 0.8439 | 0.7385 | 0.7667 | 0.7282 | 0.7667 | 0.9729 |
| 3 | EXP-01 | efficientnet_b0 | baseline | 0.8371 | 0.7168 | 0.7155 | 0.7519 | 0.7155 | 0.9647 |
| 4 | EXP-05 | resnet50 | baseline | 0.8384 | 0.7127 | 0.7054 | 0.7475 | 0.7054 | 0.9666 |
| 5 | EXP-07 | resnet50 | weighted_random_sampling | 0.8384 | 0.7109 | 0.6936 | 0.7400 | 0.6936 | 0.9618 |
| 6 | EXP-02 | efficientnet_b0 | class_weighted_loss | 0.8132 | 0.7058 | 0.7472 | 0.6783 | 0.7472 | 0.9627 |
| 7 | EXP-04 | efficientnet_b0 | focal_loss | 0.8153 | 0.7003 | 0.7363 | 0.6756 | 0.7363 | 0.9611 |
| 8 | EXP-08 | resnet50 | focal_loss | 0.8125 | 0.6930 | 0.7115 | 0.6974 | 0.7115 | 0.9628 |

## 2. Per-Class F1-Score Across Experiments
| ID | `akiec` (44) | `bcc` (71) | `bkl` (172) | `df` (15) | `mel` (172) | `nv` (971) | `vasc` (22) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EXP-03 | 0.7111 | 0.7692 | 0.7081 | 0.7200 | 0.6047 | 0.9232 | 0.8837 |
| EXP-06 | 0.6783 | 0.7973 | 0.7226 | 0.5926 | 0.6011 | 0.9266 | 0.8511 |
| EXP-01 | 0.6869 | 0.6933 | 0.6762 | 0.6087 | 0.6630 | 0.9143 | 0.7755 |
| EXP-05 | 0.6981 | 0.6525 | 0.7330 | 0.4545 | 0.6024 | 0.9216 | 0.9268 |
| EXP-07 | 0.7021 | 0.7591 | 0.6913 | 0.4800 | 0.6074 | 0.9180 | 0.8182 |
| EXP-02 | 0.7184 | 0.6628 | 0.6707 | 0.5517 | 0.6078 | 0.9033 | 0.8261 |
| EXP-04 | 0.6458 | 0.6974 | 0.6367 | 0.5714 | 0.6162 | 0.9083 | 0.8261 |
| EXP-08 | 0.7083 | 0.7066 | 0.6498 | 0.4348 | 0.5758 | 0.9061 | 0.8696 |

## 3. Top Internal Test Model Summary
- **Top by Macro F1:** `EXP-03` (`efficientnet_b0` + `weighted_random_sampling`)
- **Macro F1:** `0.7600` | **Balanced Accuracy:** `0.7475` | **Accuracy:** `0.8453` | **Macro ROC-AUC:** `0.9719`
- **Checkpoint:** `/Users/rahul/Downloads/selected paper/Skin_Lesion_Research/models/efficientnet_b0/EXP-03_efficientnet_b0_weighted_sampling/best_model.pt`
