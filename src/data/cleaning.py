"""Step 2: Data Cleaning for HAM10000 and BCN20000.

Preserves original raw datasets unchanged. Writes cleaned metadata CSVs,
exclusion logs, and a cleaning summary report.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image, UnidentifiedImageError

from src.data.inspection import sha256_file


def _resolve_ham10000_paths(raw_dir: Path) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    for sub in ("HAM10000_images_part_1", "HAM10000_images_part_2"):
        for p in sorted((raw_dir / sub).glob("*.jpg")):
            mapping[p.stem] = p
    return mapping


def _is_valid_image(path: Path | None) -> bool:
    if path is None or not path.exists():
        return False
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except (UnidentifiedImageError, OSError, ValueError):
        return False


def clean_ham10000(project_root: Path) -> dict[str, Any]:
    """Clean HAM10000: verify image validity and remove exact SHA-256 duplicates."""
    raw_dir = project_root / "datasets" / "raw" / "HAM10000"
    out_meta_dir = project_root / "datasets" / "processed" / "HAM10000" / "metadata"
    out_meta_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw_dir / "HAM10000_metadata.csv")
    path_map = _resolve_ham10000_paths(raw_dir)

    df = df.sort_values("image_id").reset_index(drop=True)

    seen_hashes: dict[str, str] = {}
    keep_rows: list[dict[str, Any]] = []
    excluded_rows: list[dict[str, Any]] = []

    for _, row in df.iterrows():
        rec = row.to_dict()
        image_id = str(rec["image_id"])
        img_path = path_map.get(image_id)

        if not _is_valid_image(img_path):
            rec["exclusion_reason"] = "missing_or_corrupted_image"
            rec["duplicate_of"] = None
            excluded_rows.append(rec)
            continue

        assert img_path is not None
        if pd.isna(rec.get("dx")):
            rec["exclusion_reason"] = "missing_dx_label"
            rec["duplicate_of"] = None
            excluded_rows.append(rec)
            continue

        file_hash = sha256_file(img_path)
        if file_hash in seen_hashes:
            rec["exclusion_reason"] = "exact_sha256_duplicate"
            rec["duplicate_of"] = seen_hashes[file_hash]
            excluded_rows.append(rec)
            continue

        seen_hashes[file_hash] = image_id
        rec["raw_image_path"] = str(img_path.relative_to(project_root))
        rec["sha256"] = file_hash
        keep_rows.append(rec)

    cleaned_df = pd.DataFrame(keep_rows)
    excluded_df = pd.DataFrame(excluded_rows)

    cleaned_path = out_meta_dir / "ham10000_cleaned.csv"
    excluded_path = out_meta_dir / "ham10000_excluded.csv"
    cleaned_df.to_csv(cleaned_path, index=False)
    excluded_df.to_csv(excluded_path, index=False)

    return {
        "raw_count": len(df),
        "cleaned_count": len(cleaned_df),
        "excluded_count": len(excluded_df),
        "cleaned_path": str(cleaned_path),
        "excluded_path": str(excluded_path),
        "excluded_records": excluded_rows,
    }


def clean_bcn20000(project_root: Path) -> dict[str, Any]:
    """Clean BCN20000: exclude unlabeled rows (preserve records) and retain 151 vascular rows."""
    raw_dir = project_root / "datasets" / "raw" / "BCN20000"
    out_meta_dir = project_root / "datasets" / "processed" / "BCN20000" / "metadata"
    out_meta_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw_dir / "bcn20000_metadata.csv")
    images_dir = raw_dir / "images"

    keep_rows: list[dict[str, Any]] = []
    excluded_rows: list[dict[str, Any]] = []

    for _, row in df.iterrows():
        rec = row.to_dict()
        isic_id = str(rec["isic_id"])
        img_path = images_dir / f"{isic_id}.jpg"

        if not _is_valid_image(img_path):
            rec["exclusion_reason"] = "missing_or_corrupted_image"
            excluded_rows.append(rec)
            continue

        has_any_diag = any(
            pd.notna(rec.get(col))
            for col in ("clinical_diagnosis_1", "clinical_diagnosis_2", "clinical_diagnosis_3")
        )
        if not has_any_diag:
            rec["exclusion_reason"] = "unlabeled_missing_all_diagnoses"
            excluded_rows.append(rec)
            continue

        rec["raw_image_path"] = str(img_path.relative_to(project_root))
        keep_rows.append(rec)

    cleaned_df = pd.DataFrame(keep_rows)
    excluded_df = pd.DataFrame(excluded_rows)

    cleaned_path = out_meta_dir / "bcn20000_cleaned.csv"
    excluded_path = out_meta_dir / "bcn20000_excluded.csv"
    cleaned_df.to_csv(cleaned_path, index=False)
    excluded_df.to_csv(excluded_path, index=False)

    vascular_mask = cleaned_df["clinical_diagnosis_2"] == "Benign soft tissue proliferations - Vascular"
    vascular_df = cleaned_df[vascular_mask]

    return {
        "raw_count": len(df),
        "cleaned_count": len(cleaned_df),
        "excluded_count": len(excluded_df),
        "cleaned_path": str(cleaned_path),
        "excluded_path": str(excluded_path),
        "vascular_retained_count": int(len(vascular_df)),
        "vascular_diag_1_values": vascular_df["clinical_diagnosis_1"].value_counts(dropna=False).to_dict(),
        "vascular_diag_3_values": vascular_df["clinical_diagnosis_3"].value_counts(dropna=False).to_dict(),
    }


def write_cleaning_report(ham: dict[str, Any], bcn: dict[str, Any], report_path: Path) -> None:
    """Write Markdown summary of Step 2 data cleaning."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Step 2: Data Cleaning Report",
        "",
        "Original raw datasets were preserved unchanged.",
        "",
        "## 1. HAM10000 Cleaning",
        f"- **Raw records:** {ham['raw_count']:,}",
        f"- **Cleaned records:** {ham['cleaned_count']:,}",
        f"- **Excluded records:** {ham['excluded_count']:,}",
        f"- **Cleaned CSV:** `{ham['cleaned_path']}`",
        f"- **Exclusion CSV:** `{ham['excluded_path']}`",
        "",
        "### Excluded HAM10000 Images",
        "| `image_id` | `lesion_id` | `dx` | `exclusion_reason` | `duplicate_of` |",
        "| --- | --- | --- | --- | --- |",
    ]
    for rec in ham["excluded_records"]:
        lines.append(
            f"| `{rec['image_id']}` | `{rec['lesion_id']}` | `{rec['dx']}` | "
            f"`{rec['exclusion_reason']}` | `{rec.get('duplicate_of')}` |"
        )

    lines.extend([
        "",
        "## 2. BCN20000 Cleaning",
        f"- **Raw records:** {bcn['raw_count']:,}",
        f"- **Cleaned (labeled) records:** {bcn['cleaned_count']:,}",
        f"- **Excluded (unlabeled) records preserved:** {bcn['excluded_count']:,}",
        f"- **Cleaned CSV:** `{bcn['cleaned_path']}`",
        f"- **Exclusion CSV:** `{bcn['excluded_path']}`",
        "",
        "### Vascular Subset Verification (Retained)",
        f"- **Retained vascular images (`clinical_diagnosis_2` = `Benign soft tissue proliferations - Vascular`):** {bcn['vascular_retained_count']:,}",
        f"- **`clinical_diagnosis_1` values:** {bcn['vascular_diag_1_values']}",
        f"- **`clinical_diagnosis_3` values:** {bcn['vascular_diag_3_values']}",
    ])
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_cleaning(project_root: Path) -> dict[str, Any]:
    """Run Step 2 cleaning for both datasets."""
    ham = clean_ham10000(project_root)
    bcn = clean_bcn20000(project_root)
    report_path = project_root / "results" / "dataset_reports" / "data_cleaning_report.md"
    write_cleaning_report(ham, bcn, report_path)
    return {"HAM10000": ham, "BCN20000": bcn, "report_path": str(report_path)}


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    res = run_cleaning(root)
    print(
        f"Cleaning complete: HAM10000 {res['HAM10000']['cleaned_count']}/{res['HAM10000']['raw_count']}, "
        f"BCN20000 {res['BCN20000']['cleaned_count']}/{res['BCN20000']['raw_count']}."
    )
