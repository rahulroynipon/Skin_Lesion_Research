"""Step 8.1: CNN Model Architectures (EfficientNet-B0 and ResNet50).

Provides configurable ImageNet-pretrained backbones with 7-class classification
heads and Apple Silicon MPS device detection with CPU fallback.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import EfficientNet_B0_Weights, ResNet50_Weights

SUPPORTED_MODELS = ("efficientnet_b0", "resnet50")


def get_device() -> torch.device:
    """Detect available compute device: Apple Silicon MPS, CUDA, or CPU fallback."""
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return total, trainable, and non-trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_params": total,
        "trainable_params": trainable,
        "non_trainable_params": total - trainable,
    }


def build_efficientnet_b0(
    num_classes: int = 7,
    pretrained: bool = True,
    dropout_p: float = 0.2,
) -> nn.Module:
    """Build EfficientNet-B0 with ImageNet-1K pretrained weights and custom head."""
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout_p, inplace=True),
        nn.Linear(in_features, num_classes),
    )
    return model


def build_resnet50(
    num_classes: int = 7,
    pretrained: bool = True,
    dropout_p: float = 0.3,
) -> nn.Module:
    """Build ResNet50 with ImageNet-1K V2 pretrained weights and custom head."""
    weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model = models.resnet50(weights=weights)
    in_features = model.fc.in_features
    if dropout_p > 0.0:
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout_p),
            nn.Linear(in_features, num_classes),
        )
    else:
        model.fc = nn.Linear(in_features, num_classes)
    return model


def build_model(
    model_name: str,
    num_classes: int = 7,
    pretrained: bool = True,
    dropout_p: float | None = None,
) -> nn.Module:
    """Factory returning the requested CNN architecture."""
    name = model_name.lower()
    if name == "efficientnet_b0":
        return build_efficientnet_b0(
            num_classes=num_classes,
            pretrained=pretrained,
            dropout_p=0.2 if dropout_p is None else dropout_p,
        )
    if name == "resnet50":
        return build_resnet50(
            num_classes=num_classes,
            pretrained=pretrained,
            dropout_p=0.3 if dropout_p is None else dropout_p,
        )
    raise ValueError(f"Unsupported model {model_name!r}; expected one of {SUPPORTED_MODELS}")
