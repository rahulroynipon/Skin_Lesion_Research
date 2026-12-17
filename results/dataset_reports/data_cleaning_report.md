# Step 2: Data Cleaning Report

Original raw datasets were preserved unchanged.

## 1. HAM10000 Cleaning
- **Raw records:** 10,015
- **Cleaned records:** 10,013
- **Excluded records:** 2
- **Cleaned CSV:** `/Users/rahul/Downloads/selected paper/Skin_Lesion_Research/datasets/processed/HAM10000/metadata/ham10000_cleaned.csv`
- **Exclusion CSV:** `/Users/rahul/Downloads/selected paper/Skin_Lesion_Research/datasets/processed/HAM10000/metadata/ham10000_excluded.csv`

### Excluded HAM10000 Images
| `image_id` | `lesion_id` | `dx` | `exclusion_reason` | `duplicate_of` |
| --- | --- | --- | --- | --- |
| `ISIC_0029861` | `HAM_0002300` | `nv` | `exact_sha256_duplicate` | `ISIC_0024366` |
| `ISIC_0029938` | `HAM_0001895` | `nv` | `exact_sha256_duplicate` | `ISIC_0024777` |

## 2. BCN20000 Cleaning
- **Raw records:** 18,946
- **Cleaned (labeled) records:** 17,790
- **Excluded (unlabeled) records preserved:** 1,156
- **Cleaned CSV:** `/Users/rahul/Downloads/selected paper/Skin_Lesion_Research/datasets/processed/BCN20000/metadata/bcn20000_cleaned.csv`
- **Exclusion CSV:** `/Users/rahul/Downloads/selected paper/Skin_Lesion_Research/datasets/processed/BCN20000/metadata/bcn20000_excluded.csv`

### Vascular Subset Verification (Retained)
- **Retained vascular images (`clinical_diagnosis_2` = `Benign soft tissue proliferations - Vascular`):** 151
- **`clinical_diagnosis_1` values:** {'Benign': 151}
- **`clinical_diagnosis_3` values:** {nan: 151}
