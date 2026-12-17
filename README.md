# Skin Lesion Classification & Cross-Dataset Generalization

**Thesis Title:** AI-Based Skin Disease Detection from Skin Images  
**Research Paper Title:** Cross-Dataset Generalization of EfficientNet-B0 and ResNet50 for Multi-Class Skin Lesion Classification

## Datasets
- **HAM10000** (`datasets/raw/HAM10000/`): Primary training, validation, and internal testing dataset (10,015 images, 7 classes).
- **BCN20000** (`datasets/raw/BCN20000/`): External evaluation dataset (18,946 publicly available images).

## Workflow
1. Dataset Inspection (`src/data/inspection.py`)
2. Data Cleaning (`src/data/cleaning.py`)
3. Label Mapping (`src/data/label_mapping.py`)
4. Image Preprocessing (`src/data/preprocessing.py`)
5. Dataset Splitting (`src/data/splitting.py`)
6. Data Augmentation (`src/data/augmentation.py`)
