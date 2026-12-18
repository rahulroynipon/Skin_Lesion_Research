"""In-memory image validation and exact evaluation preprocessing."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

from app.core.config import Settings
from src.data.preprocessing import IMAGENET_MEAN, IMAGENET_STD, TARGET_SIZE

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}

_EVAL_TENSOR_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


class ImageValidationError(ValueError):
    """Raised when an uploaded image fails validation."""


def validate_and_preprocess_image(
    raw_bytes: bytes,
    filename: str | None,
    settings: Settings,
) -> tuple[torch.Tensor, np.ndarray]:
    """Validate uploaded image bytes and return (normalized_tensor_1CHW, rgb_224_uint8)."""
    if not raw_bytes:
        raise ImageValidationError("Uploaded file is empty.")

    if len(raw_bytes) > settings.max_upload_size_bytes:
        max_mb = settings.max_upload_size_bytes / (1024 * 1024)
        raise ImageValidationError(f"Uploaded file exceeds maximum allowed size of {max_mb:.1f} MB.")

    ext = Path(filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ImageValidationError("Unsupported file extension. Allowed formats: JPG, JPEG, PNG, WEBP.")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            fmt = (probe.format or "").upper()
            probe.verify()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError("Uploaded file is corrupted or not a valid image.") from exc

    if fmt not in ALLOWED_FORMATS:
        raise ImageValidationError("Unsupported image format. Only JPEG, PNG, and WEBP are supported.")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            w, h = img.size
            if w < settings.min_image_dim or h < settings.min_image_dim:
                raise ImageValidationError(
                    f"Image dimensions ({w}x{h}) are below minimum {settings.min_image_dim}x{settings.min_image_dim}."
                )
            if w > settings.max_image_dim or h > settings.max_image_dim:
                raise ImageValidationError(
                    f"Image dimensions ({w}x{h}) exceed maximum {settings.max_image_dim}x{settings.max_image_dim}."
                )
            rgb_img = img.convert("RGB")
            resized = rgb_img.resize(TARGET_SIZE, Image.Resampling.LANCZOS)
            rgb_uint8 = np.asarray(resized, dtype=np.uint8)
            tensor = _EVAL_TENSOR_TRANSFORM(resized).unsqueeze(0)
    except ImageValidationError:
        raise
    except Exception as exc:
        raise ImageValidationError("Failed to decode and preprocess image.") from exc

    return tensor, rgb_uint8
