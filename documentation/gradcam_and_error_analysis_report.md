# Step 11: Grad-CAM and Error Analysis Report (`EXP-03`)

- **Selected Model:** `EXP-03` (`efficientnet_b0` + `weighted_random_sampling`)
- **Checkpoint:** `/Users/rahul/Downloads/selected paper/Skin_Lesion_Research/models/efficientnet_b0/EXP-03_efficientnet_b0_weighted_sampling/best_model.pt` (unchanged, `model.eval()`)
- **Grad-CAM Target Layer:** `model.features[-1]` (`Conv2dNormActivation`: `1280 × 7 × 7` spatial features prior to `AdaptiveAvgPool2d(1)`)

## 1. Internal vs. External Error Overview
| Metric | HAM10000 Internal (`n = 1,467`) | BCN20000 External (`n = 16,284`) |
| --- | ---: | ---: |
| Correct Predictions | 1,240 | 8,810 |
| Incorrect Predictions | 227 (15.47%) | 7,474 (45.90%) |
| High-Confidence Errors (`conf >= 0.90`) | 53 | 2,759 |
| Very High-Confidence Errors (`conf >= 0.99`) | 10 | 935 |
| Mean Confidence (Correct) | 0.9391 | 0.8780 |
| Mean Confidence (Incorrect) | 0.7466 | 0.7685 |

## 2. Top Confusion Pairs (BCN20000 External vs. HAM10000 Internal)
### BCN20000 Top 8 Confusion Pairs
| True | Predicted | Errors | Mean Confidence | Max Confidence |
| --- | --- | ---: | ---: | ---: |
| `mel` | `nv` | 1,478 | 0.8299 | 1.0000 |
| `bcc` | `akiec` | 854 | 0.8322 | 1.0000 |
| `bcc` | `nv` | 712 | 0.7611 | 1.0000 |
| `mel` | `bkl` | 703 | 0.7646 | 0.9999 |
| `bkl` | `nv` | 447 | 0.7888 | 1.0000 |
| `bcc` | `bkl` | 338 | 0.6937 | 0.9998 |
| `akiec` | `bkl` | 331 | 0.7590 | 1.0000 |
| `nv` | `bkl` | 310 | 0.7373 | 1.0000 |

### HAM10000 Top 8 Confusion Pairs
| True | Predicted | Errors | Mean Confidence | Max Confidence |
| --- | --- | ---: | ---: | ---: |
| `mel` | `nv` | 47 | 0.7992 | 0.9973 |
| `nv` | `mel` | 43 | 0.7403 | 0.9865 |
| `bkl` | `nv` | 27 | 0.7579 | 0.9850 |
| `bkl` | `mel` | 18 | 0.7285 | 0.9966 |
| `nv` | `bkl` | 17 | 0.7117 | 0.9456 |
| `mel` | `bkl` | 12 | 0.6905 | 0.8867 |
| `nv` | `bcc` | 8 | 0.8015 | 0.9967 |
| `bkl` | `akiec` | 7 | 0.6819 | 0.9978 |

## 3. Key Failure Modes & Clinical/Methodological Observations
1. **Melanoma → Nevus (`1,478` BCN20000 errors):** `36.9%` of BCN20000 melanomas were misclassified as `nv` (mean confidence `0.8299`, max `1.0000`). This reflects the `nv`-dominant prior in HAM10000 and overlapping pigment network features across institutional dermoscopes.
2. **BCC → AKIEC / NV (`854` + `712` = `1,566` BCN20000 errors):** Basal cell carcinomas in BCN20000 (including head/neck and ulcerated/hypo-pigmented lesions) frequently triggered `akiec` or `nv` predictions.
3. **Limitations of Softmax Confidence:** High softmax probability (`0.99–1.00`) on out-of-distribution BCN20000 images does **not** guarantee diagnostic correctness; confidence calibration degrades sharply under domain shift.
4. **Limitations of Grad-CAM:** Grad-CAM at `7 × 7` spatial resolution highlights coarse salient regions (lesion center vs. border/background artifacts) and explains *where* the CNN attended for a predicted class, not *why* a visual feature was associated with one diagnosis over another.

## 4. Generated Grad-CAM Visualizations (34 figures)
Saved under `results/gradcam/ham10000_internal/` and `results/gradcam/bcn20000_external/` alongside `summary_correct_grid.png` and `summary_incorrect_grid.png`.
