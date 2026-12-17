# Step 3: Label Mapping Report (HAM10000 ↔ BCN20000)

## 1. Canonical 7-Class Taxonomy
| Index | Class | HAM10000 `dx` | BCN20000 Source Field(s) | HAM10000 Count | BCN20000 Count |
| ---: | --- | --- | --- | ---: | ---: |
| 0 | `akiec` | `akiec` | `clinical_diagnosis_3 = Solar or actinic keratosis` | 327 | 1,088 |
| 1 | `bcc` | `bcc` | `clinical_diagnosis_3 = Basal cell carcinoma` | 514 | 3,676 |
| 2 | `bkl` | `bkl` | `clinical_diagnosis_3 in {Seborrheic keratosis, Solar lentigo}` | 1,099 | 1,551 |
| 3 | `df` | `df` | `clinical_diagnosis_3 = Dermatofibroma` | 115 | 168 |
| 4 | `mel` | `mel` | `clinical_diagnosis_3 = Melanoma, NOS` | 1,113 | 4,003 |
| 5 | `nv` | `nv` | `clinical_diagnosis_3 = Nevus` | 6,703 | 5,647 |
| 6 | `vasc` | `vasc` | `clinical_diagnosis_2 = Benign soft tissue proliferations - Vascular` | 142 | 151 |
| — | **Total** | | | **10,013** | **16,284** |

## 2. Unmapped BCN20000 Categories & Exclusions
Out of **17,790** labeled BCN20000 images, **16,284** map cleanly to the 7 HAM10000 classes and **1,506** are excluded from strict 7-class external evaluation:

| Exclusion Note | Count | Rationale |
| --- | ---: | --- |
| `excluded_metastatic_melanoma_not_primary_lesion` | 633 | Melanoma metastasis is excluded from primary-lesion 7-class mapping to avoid label ambiguity (documented separately in `bcn20000_unmapped_exclusions.csv`). |
| `excluded_invasive_scc_not_in_ham10000_7class` | 559 | Invasive Squamous cell carcinoma (NOS) is not a standalone class in HAM10000 (unlike intraepithelial `akiec`). |
| `excluded_out_of_taxonomy_scar` | 314 | Benign scar tissue is not one of the 7 HAM10000 classes. |

## 3. Methodological Justification for `bkl` (Benign Keratosis-like Lesions) Mapping
In **HAM10000** (Tschandl et al., *Scientific Data*, 2018), the `bkl` (*benign keratosis*) super-category explicitly groups three histogenetically related benign epidermal/keratinocytic lesions: **seborrheic keratoses**, **solar lentigines**, and **lichen planus-like keratoses (LPLK)**, because they share overlapping dermoscopic and clinical morphology.

In **BCN20000**, these entities are recorded separately under `clinical_diagnosis_3` (`Seborrheic keratosis`: `1,268`; `Solar lentigo`: `283`, both under `clinical_diagnosis_2 = Benign epidermal proliferations`). Combining `Seborrheic keratosis` and `Solar lentigo` into `bkl` (`1,551` images total) restores semantic equivalence with the HAM10000 `bkl` class definition without altering the underlying pathology grouping. Conversely, invasive `Squamous cell carcinoma, NOS` (`559`) is **not** merged into `akiec` (*actinic keratoses / intraepithelial carcinoma*) because invasive SCC represents a distinct clinical progression stage outside HAM10000's 7-class label space.

