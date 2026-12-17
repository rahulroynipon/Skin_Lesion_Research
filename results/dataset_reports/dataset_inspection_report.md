# Step 1: Dataset Inspection Report

Raw datasets were inspected in place without modification.

## 1. HAM10000 Summary
- **Metadata file:** `/Users/rahul/Downloads/selected paper/Skin_Lesion_Research/datasets/raw/HAM10000/HAM10000_metadata.csv`
- **Metadata rows:** 10,015
- **Unique `lesion_id`:** 7,470
- **Duplicate `image_id` rows:** 0
- **Images on disk:** 10,015 (part 1: 5,000, part 2: 5,015, overlap: 0)
- **Missing from disk / Extra on disk:** 0 / 0
- **Corrupted images:** 0
- **Color modes:** {'RGB': 10015}
- **Top resolutions:** [{'width': 600, 'height': 450, 'count': 10015}]
- **Exact duplicate image file groups (SHA-256):** 2

### HAM10000 Missing Metadata Values
| Column | Missing Count |
| --- | ---: |
| `lesion_id` | 0 |
| `image_id` | 0 |
| `dx` | 0 |
| `dx_type` | 0 |
| `age` | 57 |
| `sex` | 0 |
| `localization` | 0 |
| `dataset` | 0 |

### HAM10000 Class Distribution (`dx`)
| `dx` | Count |
| --- | ---: |
| `nv` | 6,705 |
| `mel` | 1,113 |
| `bkl` | 1,099 |
| `bcc` | 514 |
| `akiec` | 327 |
| `vasc` | 142 |
| `df` | 115 |

## 2. BCN20000 Summary
- **Metadata file:** `/Users/rahul/Downloads/selected paper/Skin_Lesion_Research/datasets/raw/BCN20000/bcn20000_metadata.csv`
- **Metadata rows:** 18,946
- **Unique `clinical_lesion_id` (non-null):** 5,440
- **Duplicate `isic_id` rows:** 0
- **Images on disk:** 18,946
- **Missing from disk / Extra on disk:** 0 / 0
- **Corrupted images:** 0
- **Color modes:** {'RGB': 18946}
- **Top resolutions:** [{'width': 1024, 'height': 1024, 'count': 18946}]
- **Exact duplicate image file groups (SHA-256):** 0

### BCN20000 Missing Metadata Values
| Column | Missing Count |
| --- | ---: |
| `isic_id` | 0 |
| `public` | 0 |
| `copyright_license` | 0 |
| `attribution` | 0 |
| `image_url` | 0 |
| `expected_size_bytes` | 0 |
| `acquisition_pixels_x` | 0 |
| `acquisition_pixels_y` | 0 |
| `acquisition_image_type` | 0 |
| `clinical_concomitant_biopsy` | 0 |
| `clinical_sex` | 117 |
| `clinical_anatom_site_1` | 1,066 |
| `clinical_anatom_site_2` | 11,577 |
| `clinical_diagnosis_1` | 1,156 |
| `clinical_diagnosis_2` | 1,156 |
| `clinical_diagnosis_3` | 1,307 |
| `clinical_diagnosis_confirm_type` | 3,506 |
| `clinical_melanocytic` | 1,156 |
| `clinical_age_approx` | 121 |
| `clinical_lesion_id` | 0 |
| `clinical_anatom_site_special` | 18,177 |

### BCN20000 Diagnosis Combinations
| `clinical_diagnosis_1` | `clinical_diagnosis_2` | `clinical_diagnosis_3` | Count |
| --- | --- | --- | ---: |
| Benign | Benign melanocytic proliferations | Nevus | 5,647 |
| Malignant | Malignant melanocytic proliferations (Melanoma) | Melanoma, NOS | 4,003 |
| Malignant | Malignant adnexal epithelial proliferations - Follicular | Basal cell carcinoma | 3,676 |
| Benign | Benign epidermal proliferations | Seborrheic keratosis | 1,268 |
| None | None | None | 1,156 |
| Indeterminate | Indeterminate epidermal proliferations | Solar or actinic keratosis | 1,088 |
| Malignant | Malignant melanocytic proliferations (Melanoma) | Melanoma metastasis | 633 |
| Malignant | Malignant epidermal proliferations | Squamous cell carcinoma, NOS | 559 |
| Benign | Benign soft tissue proliferations - Fibro-histiocytic | Scar | 314 |
| Benign | Benign epidermal proliferations | Solar lentigo | 283 |
| Benign | Benign soft tissue proliferations - Fibro-histiocytic | Dermatofibroma | 168 |
| Benign | Benign soft tissue proliferations - Vascular | None | 151 |
