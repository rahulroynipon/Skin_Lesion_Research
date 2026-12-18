"""Step 11: Deterministic Grad-CAM implementation for EfficientNet-B0 on MPS/CPU."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


class GradCAM:
    """Gradient-weighted Class Activation Mapping for a target convolutional layer."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._fwd_handle = target_layer.register_forward_hook(self._forward_hook)
        self._bwd_handle = target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, _module: nn.Module, _inp: tuple, output: torch.Tensor) -> None:
        self.activations = output.detach().clone()

    def _backward_hook(
        self, _module: nn.Module, _grad_inp: tuple, grad_out: tuple[torch.Tensor, ...]
    ) -> None:
        self.gradients = grad_out[0].detach().clone()

    def remove_hooks(self) -> None:
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def generate(self, input_tensor: torch.Tensor, target_class_idx: int) -> np.ndarray:
        """Compute normalized 224x224 Grad-CAM heatmap in [0, 1] without altering weights."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        with torch.enable_grad():
            inp = input_tensor.clone().detach().requires_grad_(True)
            logits = self.model(inp)
            score = logits[0, target_class_idx]
            score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients.")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(
            cam,
            size=input_tensor.shape[2:],
            mode="bilinear",
            align_corners=False,
        )
        cam_np = cam.squeeze().detach().cpu().numpy().astype(np.float32)
        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np


def create_overlay_array(rgb_img: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend jet-colored Grad-CAM heatmap onto uint8 RGB image."""
    colored = (cm.get_cmap("jet")(heatmap)[:, :, :3] * 255.0).astype(np.float32)
    base = rgb_img.astype(np.float32)
    blended = (1.0 - alpha) * base + alpha * colored
    return np.clip(blended, 0, 255).astype(np.uint8)


def save_gradcam_triptych(
    rgb_img: np.ndarray,
    heatmap: np.ndarray,
    title: str,
    output_path: Path,
) -> Path:
    """Save side-by-side Original | Grad-CAM Heatmap | Overlay figure."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    overlay = create_overlay_array(rgb_img, heatmap)

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.0))
    axes[0].imshow(rgb_img)
    axes[0].set_title("Original (224×224)", fontsize=10)
    axes[0].axis("off")

    axes[1].imshow(heatmap, cmap="jet", vmin=0.0, vmax=1.0)
    axes[1].set_title("Grad-CAM Heatmap", fontsize=10)
    axes[1].axis("off")

    axes[2].imshow(overlay)
    axes[2].set_title("Heatmap Overlay", fontsize=10)
    axes[2].axis("off")

    fig.suptitle(title, fontsize=10.5, fontweight="bold", y=0.98)
    plt.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def save_gradcam_grid(
    items: list[dict],
    title: str,
    output_path: Path,
    cols: int = 4,
) -> Path:
    """Save summary grid of overlay images with concise labels."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(items)
    rows = max(1, (n + cols - 1) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.6 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax in axes_flat:
        ax.axis("off")

    for ax, item in zip(axes_flat, items):
        ax.imshow(item["overlay"])
        ax.set_title(item["caption"], fontsize=8.5)

    fig.suptitle(title, fontsize=12, fontweight="bold", y=0.99)
    plt.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path
