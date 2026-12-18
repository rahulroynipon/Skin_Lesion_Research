# Research Paper Figures Index

All figure paths below are verified to exist inside `Skin_Lesion_Research/results/` (except Figure 1, which is a conceptual pipeline flowchart placeholder).

| Figure | Suggested Section | Caption | Repository Path / Status |
| --- | --- | --- | --- |
| **Figure 1** | Section 5 (Methodology) | End-to-end research pipeline from raw dataset inspection and `lesion_id`-grouped splitting through 8-experiment training, internal/external evaluation, Grad-CAM, and cluster-bootstrap statistical analysis. | `[PLACEHOLDER: generate clean Mermaid/TikZ pipeline diagram for manuscript]` |
| **Figure 2a** | Section 4 (Datasets) | HAM10000 class distribution across all 7 canonical classes (`n = 10,013`). | `results/class_distribution/ham10000_mapped_distribution.png` |
| **Figure 2b** | Section 4 (Datasets) | BCN20000 mapped external evaluation class distribution (`n = 16,284`). | `results/class_distribution/bcn20000_mapped_distribution.png` |
| **Figure 3** | Section 5 (Splitting) | HAM10000 class proportions across `lesion_id`-grouped train (`7,004`), validation (`1,542`), and internal test (`1,467`) splits. | `results/class_distribution/ham10000_split_distribution.png` |
| **Figure 4** | Section 7 (Training) | HAM10000 validation comparison (Macro F1, Balanced Accuracy, Accuracy) across `EXP-01`–`EXP-08`. | `results/training/experiment_comparison_chart.png` |
| **Figure 5a** | Section 7 (Training) | `EXP-03` (`EfficientNet-B0 + WRS`) training vs. validation loss curve. | `results/training/EXP-03_efficientnet_b0_weighted_sampling/loss_curve.png` |
| **Figure 5b** | Section 7 (Training) | `EXP-03` (`EfficientNet-B0 + WRS`) training vs. validation Macro F1 curve. | `results/training/EXP-03_efficientnet_b0_weighted_sampling/macro_f1_curve.png` |
| **Figure 6** | Section 9 (Internal Eval) | `EXP-03` confusion matrix on HAM10000 internal test set (`n = 1,467`). | `results/confusion_matrices/EXP-03_efficientnet_b0_weighted_sampling_confusion_matrix.png` |
| **Figure 7** | Section 9 (Internal Eval) | `EXP-06` (`ResNet50 + Class-Weighted Loss`) confusion matrix on HAM10000 internal test set (`n = 1,467`). | `results/confusion_matrices/EXP-06_resnet50_class_weighted_confusion_matrix.png` |
| **Figure 8** | Section 10 (External Eval) | `EXP-03` confusion matrix on BCN20000 external test set (`n = 16,284`). | `results/confusion_matrices/EXP-03_bcn20000_external.png` |
| **Figure 9a** | Section 12 (Grad-CAM) | Representative correctly classified Grad-CAM overlays on HAM10000 internal test (`EXP-03`). | `results/gradcam/ham10000_internal/summary_correct_grid.png` |
| **Figure 9b** | Section 12 (Grad-CAM) | Representative misclassified Grad-CAM overlays on HAM10000 internal test (`EXP-03`). | `results/gradcam/ham10000_internal/summary_incorrect_grid.png` |
| **Figure 10a** | Section 12 (Grad-CAM) | Representative correctly classified Grad-CAM overlays on BCN20000 external test (`EXP-03`). | `results/gradcam/bcn20000_external/summary_correct_grid.png` |
| **Figure 10b** | Section 12 (Grad-CAM) | Representative misclassified Grad-CAM overlays on BCN20000 external test (`EXP-03`), including high-confidence `mel → nv` errors. | `results/gradcam/bcn20000_external/summary_incorrect_grid.png` |
