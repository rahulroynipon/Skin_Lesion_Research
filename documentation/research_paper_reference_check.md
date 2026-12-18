# Research Paper Reference Verification Log

This document tracks every reference cited in `documentation/research_paper_draft.md`, its repository/session source, verification status, and missing bibliographic details requiring author verification prior to submission.

| Ref | Citation Summary | Source in Project / Session | Verification Status | Missing Details / Action Required |
| --- | --- | --- | --- | --- |
| `[1]` | Tschandl, P., Rosendahl, C., & Kittler, H. (2018). *The HAM10000 dataset...* *Sci. Data* 5, 180161 | ISIC Archive Collection `212` metadata & `data/DATASET_DOCUMENTATION.md` | **Verified** | None (`doi:10.1038/sdata.2018.161` verified). |
| `[2]` | Hernández-Pérez, C., Combalia, M., Podlipnik, S., et al. (2024). *BCN20000: Dermoscopic Lesions in the Wild.* *Sci. Data* 11, 641 | ISIC Archive Collection `249` metadata | **Verified** (et al. abbreviated) | Expand full author list if required by target journal (`https://doi.org/10.1038/s41597-024-03387-w`). |
| `[3]` | Tan, M., & Le, Q. V. *EfficientNet: Rethinking Model Scaling...* | `torchvision.models.efficientnet_b0` (`IMAGENET1K_V1`) | **Partial** `[REFERENCE DETAILS TO VERIFY]` | Verify exact ICML 2019 proceedings pages / PMLR citation. |
| `[4]` | He, K., Zhang, X., Ren, S., & Sun, J. *Deep Residual Learning for Image Recognition* | `torchvision.models.resnet50` (`IMAGENET1K_V2`) | **Partial** `[REFERENCE DETAILS TO VERIFY]` | Verify exact CVPR 2016 proceedings pages & DOI. |
| `[5]` | Selvaraju, R. R., et al. *Grad-CAM: Visual Explanations from Deep Networks...* | `src/evaluation/gradcam.py` | **Partial** `[REFERENCE DETAILS TO VERIFY]` | Verify exact ICCV 2017 / IJCV 2020 bibliographic details. |
| `[6]` | Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollár, P. *Focal Loss for Dense Object Detection* | `src/training/imbalance.py` (`FocalLoss`) | **Partial** `[REFERENCE DETAILS TO VERIFY]` | Verify exact ICCV 2017 / IEEE TPAMI bibliographic details. |
| `[7]` | *Multi-classification of skin lesions using a deep learning-based convolutional neural network* (2024), 99.35% accuracy | User-provided prompt (`36-Multi-classification of skin lesions...pdf` not present in current workspace) | **Incomplete** `[AUTHOR TO VERIFY]` | Add author names, journal/conference, DOI, and verify dataset splitting & evaluation protocol before citing in final manuscript. |
