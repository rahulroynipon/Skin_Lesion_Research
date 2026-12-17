"""Step 3: Label Mapping between HAM10000 and BCN20000.

Maps cleaned HAM10000 and BCN20000 records to a shared 7-class taxonomy
(`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`) and documents all
unmapped/excluded categories without modifying raw datasets.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.visualization import plot_class_distribution

CANONICAL_CLASSES = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
CLASS_TO_IDX = {cls_name: idx for idx, cls_name in enumerate(CANONICAL_CLASSES)}

# Mapping from (clinical_diagnosis_2, clinical_diagnosis_3) -> canonical HAM10000 label
BCN_DIAG3_TO_HAM = {
    "Solar or actinic keratosis": "akiec",
    "Basal cell carcinoma": "bcc",
    "Seborrheic keratosis": "bkl",
    "Solar lentigo": "bkl",
    "Dermatofibroma": "df",
    "Melanoma, NOS": "mel",
    "Nevus": "nv",
}

BCN_EXCLUSION_REASONS = {
    "Scar": "excluded_out_of_taxonomy_scar",
    "Squamous cell carcinoma, NOS": "excluded_invasive_scc_not_in_ham10000_7class",
    "Melanoma metastasis": "excluded_metastatic_melanoma_not_primary_lesion",
}


def map_bcn_row(row: pd.Series) -> tuple[str | None, str]:
    """Return (canonical_label_or_None, mapping_note) for a cleaned BCN20000 row."""
    d2 = row.get("clinical_diagnosis_2")
    d3 = row.get("clinical_diagnosis_3")

    if pd.notna(d3):
        d3_str = str(d3)
        if d3_str in BCN_DIAG3_TO_HAM:
            return BCN_DIAG3_TO_HAM[d3_str], f"mapped_from_diag3:{d3_str}"
        if d3_str in BCN_EXCLUSION_REASONS:
            return None, BCN_EXCLUSION_REASONS[d3_str]
        return None, f"excluded_unrecognized_diag3:{d3_str}"

    if pd.notna(d2) and str(d2) == "Benign soft tissue proliferations - Vascular":
        return "vasc", "mapped_from_diag2:Benign soft tissue proliferations - Vascular"

    return None, "excluded_missing_mappable_diagnosis"


def run_label_mapping(project_root: Path) -> dict[str, Any]:
    """Run Step 3 label mapping on cleaned HAM10000 and BCN20000 metadata."""
    ham_meta_dir = project_root / "datasets" / "processed" / "HAM10000" / "metadata"
    bcn_meta_dir = project_root / "datasets" / "processed" / "BCN20000" / "metadata"

    ham_df = pd.read_csv(ham_meta_dir / "ham10000_cleaned.csv")
    ham_df["label"] = ham_df["dx"].astype(str)
    ham_df["label_idx"] = ham_df["label"].map(CLASS_TO_IDX)
    ham_mapped_path = ham_meta_dir / "ham10000_mapped.csv"
    ham_df.to_csv(ham_mapped_path, index=False)

    bcn_df = pd.read_csv(bcn_meta_dir / "bcn20000_cleaned.csv")
    mapped_labels: list[str | None] = []
    mapping_notes: list[str] = []
    for _, row in bcn_df.iterrows():
        lbl, note = map_bcn_row(row)
        mapped_labels.append(lbl)
        mapping_notes.append(note)

    bcn_df["label"] = mapped_labels
    bcn_df["mapping_note"] = mapping_notes

    bcn_mapped_df = bcn_df[bcn_df["label"].notna()].copy()
    bcn_mapped_df["label_idx"] = bcn_mapped_df["label"].map(CLASS_TO_IDX)
    bcn_unmapped_df = bcn_df[bcn_df["label"].isna()].copy()

    bcn_mapped_path = bcn_meta_dir / "bcn20000_mapped.csv"
    bcn_unmapped_path = bcn_meta_dir / "bcn20000_unmapped_exclusions.csv"
    bcn_mapped_df.to_csv(bcn_mapped_path, index=False)
    bcn_unmapped_df.to_csv(bcn_unmapped_path, index=False)

    ham_counts = ham_df["label"].value_counts().reindex(CANONICAL_CLASSES, fill_value=0)
    bcn_counts = bcn_mapped_df["label"].value_counts().reindex(CANONICAL_CLASSES, fill_value=0)
    unmapped_counts = bcn_unmapped_df["mapping_note"].value_counts().to_dict()

    dist_dir = project_root / "results" / "class_distribution"
    plot_class_distribution(
        ham_counts,
        title=f"HAM10000 Cleaned & Mapped Class Distribution (n = {len(ham_df):,})",
        xlabel="Canonical Class",
        output_path=dist_dir / "ham10000_mapped_distribution.png",
        rotate_xticks=0,
    )
    plot_class_distribution(
        bcn_counts,
        title=f"BCN20000 Mapped External Evaluation Distribution (n = {len(bcn_mapped_df):,})",
        xlabel="Canonical Class",
        output_path=dist_dir / "bcn20000_mapped_distribution.png",
        rotate_xticks=0,
    )

    report_path = project_root / "documentation" / "label_mapping_report.md"
    write_label_mapping_report(
        ham_counts=ham_counts,
        bcn_counts=bcn_counts,
        bcn_cleaned_total=len(bcn_df),
        bcn_mapped_total=len(bcn_mapped_df),
        unmapped_counts=unmapped_counts,
        report_path=report_path,
    )

    return {
        "ham_mapped_count": len(ham_df),
        "bcn_cleaned_count": len(bcn_df),
        "bcn_mapped_count": len(bcn_mapped_df),
        "bcn_unmapped_count": len(bcn_unmapped_df),
        "ham_counts": ham_counts.to_dict(),
        "bcn_counts": bcn_counts.to_dict(),
        "unmapped_counts": unmapped_counts,
        "report_path": str(report_path),
    }


def write_label_mapping_report(
    ham_counts: pd.Series,
    bcn_counts: pd.Series,
    bcn_cleaned_total: int,
    bcn_mapped_total: int,
    unmapped_counts: dict[str, int],
    report_path: Path,
) -> None:
    """Write Markdown label mapping report."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Step 3: Label Mapping Report (HAM10000 ↔ BCN20000)",
        "",
        "## 1. Canonical 7-Class Taxonomy",
        "| Index | Class | HAM10000 `dx` | BCN20000 Source Field(s) | HAM10000 Count | BCN20000 Count |",
        "| ---: | --- | --- | --- | ---: | ---: |",
        f"| 0 | `akiec` | `akiec` | `clinical_diagnosis_3 = Solar or actinic keratosis` | {ham_counts['akiec']:,} | {bcn_counts['akiec']:,} |",
        f"| 1 | `bcc` | `bcc` | `clinical_diagnosis_3 = Basal cell carcinoma` | {ham_counts['bcc']:,} | {bcn_counts['bcc']:,} |",
        f"| 2 | `bkl` | `bkl` | `clinical_diagnosis_3 in {{Seborrheic keratosis, Solar lentigo}}` | {ham_counts['bkl']:,} | {bcn_counts['bkl']:,} |",
        f"| 3 | `df` | `df` | `clinical_diagnosis_3 = Dermatofibroma` | {ham_counts['df']:,} | {bcn_counts['df']:,} |",
        f"| 4 | `mel` | `mel` | `clinical_diagnosis_3 = Melanoma, NOS` | {ham_counts['mel']:,} | {bcn_counts['mel']:,} |",
        f"| 5 | `nv` | `nv` | `clinical_diagnosis_3 = Nevus` | {ham_counts['nv']:,} | {bcn_counts['nv']:,} |",
        f"| 6 | `vasc` | `vasc` | `clinical_diagnosis_2 = Benign soft tissue proliferations - Vascular` | {ham_counts['vasc']:,} | {bcn_counts['vasc']:,} |",
        f"| — | **Total** | | | **{int(ham_counts.sum()):,}** | **{bcn_mapped_total:,}** |",
        "",
        "## 2. Unmapped BCN20000 Categories & Exclusions",
        f"Out of **{bcn_cleaned_total:,}** labeled BCN20000 images, **{bcn_mapped_total:,}** map cleanly to the 7 HAM10000 classes and **{bcn_cleaned_total - bcn_mapped_total:,}** are excluded from strict 7-class external evaluation:",
        "",
        "| Exclusion Note | Count | Rationale |",
        "| --- | ---: | --- |",
    ]
    rationales = {
        "excluded_out_of_taxonomy_scar": "Benign scar tissue is not one of the 7 HAM10000 classes.",
        "excluded_invasive_scc_not_in_ham10000_7class": "Invasive Squamous cell carcinoma (NOS) is not a standalone class in HAM10000 (unlike intraepithelial `akiec`).",
        "excluded_metastatic_melanoma_not_primary_lesion": "Melanoma metastasis is excluded from primary-lesion 7-class mapping to avoid label ambiguity (documented separately in `bcn20000_unmapped_exclusions.csv`).",
    }
    for note, cnt in unmapped_counts.items():
        lines.append(f"| `{note}` | {cnt:,} | {rationales.get(note, '')} |")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    res = run_label_mapping(root)
    print(
        f"Label mapping complete: HAM10000={res['ham_mapped_count']}, "
        f"BCN20000 mapped={res['bcn_mapped_count']}/{res['bcn_cleaned_count']} "
        f"(unmapped={res['bcn_unmapped_count']})."
    )
