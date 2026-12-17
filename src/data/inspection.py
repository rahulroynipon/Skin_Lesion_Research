"""Step 1: Dataset Inspection for HAM10000 and BCN20000.

Inspects actual downloaded files without modifying raw datasets:
- Folder structure and image counts
- Metadata columns, dtypes, and missing values
- Missing/unlabeled diagnoses
- Corrupted/unreadable images, dimensions, and color modes
- Duplicate image IDs and exact duplicate image files (SHA-256)
- Class distributions and lesion-level counts
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image, UnidentifiedImageError

from src.utils.visualization import plot_class_distribution


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hash of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def inspect_images(image_paths: dict[str, Path]) -> dict[str, Any]:
    """Verify image readability, dimensions, color modes, and SHA-256 duplicates."""
    corrupted: list[dict[str, str]] = []
    modes: Counter[str] = Counter()
    sizes: Counter[tuple[int, int]] = Counter()
    hash_to_ids: dict[str, list[str]] = {}

    for image_id, path in image_paths.items():
        try:
            with Image.open(path) as img:
                img.verify()
            with Image.open(path) as img:
                modes[img.mode] += 1
                sizes[img.size] += 1
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            corrupted.append({"image_id": image_id, "path": str(path), "error": repr(exc)})
            continue

        file_hash = sha256_file(path)
        hash_to_ids.setdefault(file_hash, []).append(image_id)

    duplicate_file_groups = [ids for ids in hash_to_ids.values() if len(ids) > 1]
    return {
        "total_images_checked": len(image_paths),
        "corrupted_count": len(corrupted),
        "corrupted_examples": corrupted[:20],
        "color_modes": dict(modes),
        "top_resolutions": [{"width": w, "height": h, "count": c} for (w, h), c in sizes.most_common(10)],
        "unique_sha256_count": len(hash_to_ids),
        "duplicate_file_group_count": len(duplicate_file_groups),
        "duplicate_file_groups_sample": duplicate_file_groups[:20],
    }


def inspect_ham10000(raw_dir: Path) -> dict[str, Any]:
    """Inspect HAM10000 raw directory, metadata, images, and distributions."""
    meta_path = raw_dir / "HAM10000_metadata.csv"
    part1_dir = raw_dir / "HAM10000_images_part_1"
    part2_dir = raw_dir / "HAM10000_images_part_2"

    df = pd.read_csv(meta_path)
    part1_imgs = {p.stem: p for p in part1_dir.glob("*.jpg")}
    part2_imgs = {p.stem: p for p in part2_dir.glob("*.jpg")}
    overlap_ids = sorted(set(part1_imgs) & set(part2_imgs))
    all_imgs = {**part1_imgs, **part2_imgs}

    meta_ids = set(df["image_id"].astype(str))
    disk_ids = set(all_imgs)

    img_audit = inspect_images(all_imgs)

    return {
        "dataset": "HAM10000",
        "metadata_file": str(meta_path),
        "metadata_rows": int(len(df)),
        "metadata_columns": list(df.columns),
        "missing_values_per_column": {k: int(v) for k, v in df.isnull().sum().items()},
        "duplicate_image_id_rows": int(df["image_id"].duplicated().sum()),
        "unique_lesion_ids": int(df["lesion_id"].nunique()),
        "part_1_count": len(part1_imgs),
        "part_2_count": len(part2_imgs),
        "part_overlap_count": len(overlap_ids),
        "total_unique_images_on_disk": len(all_imgs),
        "missing_from_disk_count": len(meta_ids - disk_ids),
        "extra_on_disk_count": len(disk_ids - meta_ids),
        "dx_distribution": {str(k): int(v) for k, v in df["dx"].value_counts(dropna=False).items()},
        "dx_type_distribution": {str(k): int(v) for k, v in df["dx_type"].value_counts(dropna=False).items()},
        "image_audit": img_audit,
    }


def inspect_bcn20000(raw_dir: Path) -> dict[str, Any]:
    """Inspect BCN20000 raw directory, metadata, images, and distributions."""
    meta_path = raw_dir / "bcn20000_metadata.csv"
    images_dir = raw_dir / "images"

    df = pd.read_csv(meta_path)
    all_imgs = {p.stem: p for p in images_dir.glob("*.jpg")}
    meta_ids = set(df["isic_id"].astype(str))
    disk_ids = set(all_imgs)

    img_audit = inspect_images(all_imgs)

    diag_combo = (
        df.groupby(["clinical_diagnosis_1", "clinical_diagnosis_2", "clinical_diagnosis_3"], dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )
    diag_combo_records = [
        {
            "clinical_diagnosis_1": None if pd.isna(r["clinical_diagnosis_1"]) else str(r["clinical_diagnosis_1"]),
            "clinical_diagnosis_2": None if pd.isna(r["clinical_diagnosis_2"]) else str(r["clinical_diagnosis_2"]),
            "clinical_diagnosis_3": None if pd.isna(r["clinical_diagnosis_3"]) else str(r["clinical_diagnosis_3"]),
            "count": int(r["count"]),
        }
        for _, r in diag_combo.iterrows()
    ]

    return {
        "dataset": "BCN20000",
        "metadata_file": str(meta_path),
        "metadata_rows": int(len(df)),
        "metadata_columns": list(df.columns),
        "missing_values_per_column": {k: int(v) for k, v in df.isnull().sum().items()},
        "duplicate_isic_id_rows": int(df["isic_id"].duplicated().sum()),
        "unique_lesion_ids": int(df["clinical_lesion_id"].dropna().nunique()),
        "total_unique_images_on_disk": len(all_imgs),
        "missing_from_disk_count": len(meta_ids - disk_ids),
        "extra_on_disk_count": len(disk_ids - meta_ids),
        "diagnosis_combinations": diag_combo_records,
        "image_audit": img_audit,
    }


def write_inspection_report(ham: dict[str, Any], bcn: dict[str, Any], report_path: Path) -> None:
    """Write human-readable Markdown inspection report."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = [
        "# Step 1: Dataset Inspection Report",
        "",
        "Raw datasets were inspected in place without modification.",
        "",
        "## 1. HAM10000 Summary",
        f"- **Metadata file:** `{ham['metadata_file']}`",
        f"- **Metadata rows:** {ham['metadata_rows']:,}",
        f"- **Unique `lesion_id`:** {ham['unique_lesion_ids']:,}",
        f"- **Duplicate `image_id` rows:** {ham['duplicate_image_id_rows']}",
        f"- **Images on disk:** {ham['total_unique_images_on_disk']:,} "
        f"(part 1: {ham['part_1_count']:,}, part 2: {ham['part_2_count']:,}, overlap: {ham['part_overlap_count']})",
        f"- **Missing from disk / Extra on disk:** {ham['missing_from_disk_count']} / {ham['extra_on_disk_count']}",
        f"- **Corrupted images:** {ham['image_audit']['corrupted_count']}",
        f"- **Color modes:** {ham['image_audit']['color_modes']}",
        f"- **Top resolutions:** {ham['image_audit']['top_resolutions']}",
        f"- **Exact duplicate image file groups (SHA-256):** {ham['image_audit']['duplicate_file_group_count']}",
        "",
        "### HAM10000 Missing Metadata Values",
        "| Column | Missing Count |",
        "| --- | ---: |",
    ]
    for col, cnt in ham["missing_values_per_column"].items():
        lines.append(f"| `{col}` | {cnt:,} |")

    lines.extend([
        "",
        "### HAM10000 Class Distribution (`dx`)",
        "| `dx` | Count |",
        "| --- | ---: |",
    ])
    for dx, cnt in ham["dx_distribution"].items():
        lines.append(f"| `{dx}` | {cnt:,} |")

    lines.extend([
        "",
        "## 2. BCN20000 Summary",
        f"- **Metadata file:** `{bcn['metadata_file']}`",
        f"- **Metadata rows:** {bcn['metadata_rows']:,}",
        f"- **Unique `clinical_lesion_id` (non-null):** {bcn['unique_lesion_ids']:,}",
        f"- **Duplicate `isic_id` rows:** {bcn['duplicate_isic_id_rows']}",
        f"- **Images on disk:** {bcn['total_unique_images_on_disk']:,}",
        f"- **Missing from disk / Extra on disk:** {bcn['missing_from_disk_count']} / {bcn['extra_on_disk_count']}",
        f"- **Corrupted images:** {bcn['image_audit']['corrupted_count']}",
        f"- **Color modes:** {bcn['image_audit']['color_modes']}",
        f"- **Top resolutions:** {bcn['image_audit']['top_resolutions'][:5]}",
        f"- **Exact duplicate image file groups (SHA-256):** {bcn['image_audit']['duplicate_file_group_count']}",
        "",
        "### BCN20000 Missing Metadata Values",
        "| Column | Missing Count |",
        "| --- | ---: |",
    ])
    for col, cnt in bcn["missing_values_per_column"].items():
        lines.append(f"| `{col}` | {cnt:,} |")

    lines.extend([
        "",
        "### BCN20000 Diagnosis Combinations",
        "| `clinical_diagnosis_1` | `clinical_diagnosis_2` | `clinical_diagnosis_3` | Count |",
        "| --- | --- | --- | ---: |",
    ])
    for rec in bcn["diagnosis_combinations"]:
        lines.append(
            f"| {rec['clinical_diagnosis_1']} | {rec['clinical_diagnosis_2']} | "
            f"{rec['clinical_diagnosis_3']} | {rec['count']:,} |"
        )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_inspection(project_root: Path) -> dict[str, Any]:
    """Run full Step 1 inspection and generate reports and charts."""
    raw_root = project_root / "datasets" / "raw"
    ham = inspect_ham10000(raw_root / "HAM10000")
    bcn = inspect_bcn20000(raw_root / "BCN20000")

    reports_dir = project_root / "results" / "dataset_reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    summary = {"HAM10000": ham, "BCN20000": bcn}
    (reports_dir / "dataset_inspection_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    write_inspection_report(ham, bcn, reports_dir / "dataset_inspection_report.md")

    dist_dir = project_root / "results" / "class_distribution"
    ham_series = pd.Series(ham["dx_distribution"]).sort_values(ascending=False)
    plot_class_distribution(
        ham_series,
        title="HAM10000 Raw Class Distribution (n = 10,015)",
        xlabel="Diagnosis (dx)",
        output_path=dist_dir / "ham10000_raw_distribution.png",
        rotate_xticks=0,
    )

    bcn_labels = []
    bcn_counts = []
    for rec in bcn["diagnosis_combinations"]:
        lbl = rec["clinical_diagnosis_3"] or (
            f"{rec['clinical_diagnosis_2']} (diag_3=NaN)" if rec["clinical_diagnosis_2"] else "Unlabeled (NaN)"
        )
        bcn_labels.append(lbl)
        bcn_counts.append(rec["count"])
    bcn_series = pd.Series(bcn_counts, index=bcn_labels)
    plot_class_distribution(
        bcn_series,
        title="BCN20000 Raw Diagnosis Distribution (n = 18,946)",
        xlabel="Clinical Diagnosis",
        output_path=dist_dir / "bcn20000_raw_distribution.png",
        rotate_xticks=35,
    )
    return summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    result = run_inspection(root)
    print(
        f"Inspection complete: HAM10000={result['HAM10000']['total_unique_images_on_disk']} images, "
        f"BCN20000={result['BCN20000']['total_unique_images_on_disk']} images."
    )
