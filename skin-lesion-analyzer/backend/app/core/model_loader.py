"""EXP-03 checkpoint loader reusing src.models.architectures and src.data.label_mapping."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from src.data.label_mapping import CANONICAL_CLASSES
from src.models.architectures import build_efficientnet_b0, get_device

CLASS_DISPLAY_NAMES: dict[str, str] = {
    "akiec": "Actinic keratoses",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesions",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevi",
    "vasc": "Vascular lesions",
}

RESEARCH_DISCLAIMER = (
    "This application is an academic research and educational demonstration. "
    "It is not a medical diagnostic tool and must not be used to make medical decisions. "
    "Model predictions may be incorrect, especially on images from different sources or "
    "acquisition conditions. Consult a qualified healthcare professional for medical concerns."
)


class ModelLoadError(RuntimeError):
    """Raised when the required EXP-03 checkpoint cannot be loaded."""


@dataclass
class LoadedModelBundle:
    """Loaded EXP-03 model and verified provenance metadata."""

    model: nn.Module
    device: torch.device
    experiment_id: str
    model_name: str
    imbalance_strategy: str
    epoch: int
    best_val_macro_f1: float
    num_classes: int


def select_device(preference: str = "auto") -> torch.device:
    """Select inference device honoring preference with MPS -> CPU fallback."""
    pref = preference.lower()
    if pref == "cpu":
        return torch.device("cpu")
    if pref == "mps":
        if torch.backends.mps.is_available() and torch.backends.mps.is_built():
            return torch.device("mps")
        return torch.device("cpu")
    return get_device()


def load_exp03_model(checkpoint_path: Path, device_preference: str = "auto") -> LoadedModelBundle:
    """Load the trained EXP-03 EfficientNet-B0 checkpoint strictly without fallbacks."""
    if not checkpoint_path.exists() or not checkpoint_path.is_file():
        raise ModelLoadError("Required EXP-03 model checkpoint file was not found.")

    device = select_device(device_preference)
    try:
        checkpoint: dict[str, Any] = torch.load(
            checkpoint_path, map_location=device, weights_only=False
        )
    except Exception as exc:
        raise ModelLoadError("Failed to deserialize EXP-03 checkpoint.") from exc

    exp_id = str(checkpoint.get("experiment_id", ""))
    model_name = str(checkpoint.get("model_name", ""))
    strategy = str(checkpoint.get("imbalance_strategy", ""))

    if exp_id != "EXP-03" or model_name != "efficientnet_b0":
        raise ModelLoadError(
            f"Checkpoint mismatch: expected EXP-03 / efficientnet_b0, got {exp_id!r} / {model_name!r}."
        )

    state_dict = checkpoint.get("model_state_dict")
    if not isinstance(state_dict, dict):
        raise ModelLoadError("Checkpoint does not contain a valid model_state_dict.")

    model = build_efficientnet_b0(num_classes=len(CANONICAL_CLASSES), pretrained=False)
    try:
        model.load_state_dict(state_dict, strict=True)
    except Exception as exc:
        raise ModelLoadError("Checkpoint weights are incompatible with EfficientNet-B0.") from exc

    model = model.to(device)
    model.eval()

    return LoadedModelBundle(
        model=model,
        device=device,
        experiment_id=exp_id,
        model_name=model_name,
        imbalance_strategy=strategy,
        epoch=int(checkpoint.get("epoch", -1)),
        best_val_macro_f1=float(checkpoint.get("best_val_macro_f1", 0.0)),
        num_classes=len(CANONICAL_CLASSES),
    )
