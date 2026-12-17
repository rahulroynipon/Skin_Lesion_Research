"""Step 4: Image Preprocessing for HAM10000 and BCN20000.

Converts all retained images to RGB, resizes to 224x224, saves processed
images separately without modifying raw datasets, and provides ImageNet-
compatible normalization utilities for model input preparation.
"""

from __future__ import annotations

import concurrent.futures
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

TARGET_SIZE = (224, 224)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def normalize_imagenet(img_array: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB HWC array [0, 255] to float32 CHW ImageNet-normalized array."""
    arr = img_array.astype(np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    arr = (arr - mean) / std
    return np.transpose(arr, (2, 0, 1))


def _process_one(args: tuple[Path, Path]) -> tuple[str, bool, str]:
    src_path, dst_path = args
    if dst_path.exists():
        return dst_path.stem, True, "skipped"
    try:
        with Image.open(src_path) as img:
            rgb = img.convert("RGB")
            resized = rgb.resize(TARGET_SIZE, Image.Resampling.LANCZOS)
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            resized.save(dst_path, format="JPEG", quality=95)
        return dst_path.stem, True, "processed"
    except Exception as exc:
        return dst_path.stem, False, repr(exc)


def preprocess_dataset(
    df: pd.DataFrame,
    id_col: str,
    project_root: Path,
    out_images_dir: Path,
    max_workers: int = 8,
) -> dict[str, Any]:
    """Convert and resize all retained images in df to 224x224 RGB JPEGs."""
    out_images_dir.mkdir(parents=True, exist_ok=True)
    tasks: list[tuple[Path, Path]] = []
    processed_paths: list[str] = []

    for _, row in df.iterrows():
        img_id = str(row[id_col])
        src_path = project_root / str(row["raw_image_path"])
        dst_path = out_images_dir / f"{img_id}.jpg"
        tasks.append((src_path, dst_path))
        processed_paths.append(str(dst_path.relative_to(project_root)))

    processed_count = 0
    skipped_count = 0
    failures: list[tuple[str, str]] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        for img_id, ok, status in pool.map(_process_one, tasks):
            if not ok:
                failures.append((img_id, status))
            elif status == "processed":
                processed_count += 1
            else:
                skipped_count += 1

    return {
        "total": len(tasks),
        "processed": processed_count,
        "skipped": skipped_count,
        "failures": failures,
        "processed_paths": processed_paths,
    }


def run_preprocessing(project_root: Path) -> dict[str, Any]:
    """Run Step 4 preprocessing for HAM10000 and BCN20000 mapped datasets."""
    ham_meta_dir = project_root / "datasets" / "processed" / "HAM10000" / "metadata"
    bcn_meta_dir = project_root / "datasets" / "processed" / "BCN20000" / "metadata"

    ham_df = pd.read_csv(ham_meta_dir / "ham10000_mapped.csv")
    bcn_df = pd.read_csv(bcn_meta_dir / "bcn20000_mapped.csv")

    ham_res = preprocess_dataset(
        ham_df,
        id_col="image_id",
        project_root=project_root,
        out_images_dir=project_root / "datasets" / "processed" / "HAM10000" / "images",
    )
    ham_df["processed_image_path"] = ham_res["processed_paths"]
    ham_df.to_csv(ham_meta_dir / "ham10000_preprocessed.csv", index=False)

    bcn_res = preprocess_dataset(
        bcn_df,
        id_col="isic_id",
        project_root=project_root,
        out_images_dir=project_root / "datasets" / "processed" / "BCN20000" / "images",
    )
    bcn_df["processed_image_path"] = bcn_res["processed_paths"]
    bcn_df.to_csv(bcn_meta_dir / "bcn20000_preprocessed.csv", index=False)

    return {
        "HAM10000": {k: v for k, v in ham_res.items() if k != "processed_paths"},
        "BCN20000": {k: v for k, v in bcn_res.items() if k != "processed_paths"},
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    res = run_preprocessing(root)
    print(
        f"Preprocessing complete: HAM10000={res['HAM10000']['total']} "
        f"(failures={len(res['HAM10000']['failures'])}), "
        f"BCN20000={res['BCN20000']['total']} "
        f"(failures={len(res['BCN20000']['failures'])})."
    )
