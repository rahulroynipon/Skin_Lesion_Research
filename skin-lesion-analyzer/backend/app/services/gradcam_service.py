"""Grad-CAM service reusing src.evaluation.gradcam for EfficientNet-B0."""

from __future__ import annotations

import base64
import io
import time

import matplotlib.cm as cm
import numpy as np
import torch
from PIL import Image

from app.core.model_loader import (
    CLASS_DISPLAY_NAMES,
    RESEARCH_DISCLAIMER,
    LoadedModelBundle,
)
from app.schemas.responses import ClassScore, GradCAMResponse
from src.data.label_mapping import CANONICAL_CLASSES
from src.evaluation.gradcam import GradCAM, create_overlay_array


def _encode_png_data_url(rgb_uint8: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb_uint8).save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def run_gradcam(
    tensor: torch.Tensor,
    rgb_uint8: np.ndarray,
    bundle: LoadedModelBundle,
) -> GradCAMResponse:
    """Compute prediction and Grad-CAM heatmap/overlay targeting model.features[-1]."""
    t0 = time.perf_counter()
    bundle.model.eval()
    with torch.inference_mode():
        inp = tensor.to(bundle.device)
        logits = bundle.model(inp)
        probs = torch.softmax(logits, dim=1).squeeze(0).detach().cpu().tolist()

    pred_idx = int(max(range(len(probs)), key=lambda i: probs[i]))
    pred_code = CANONICAL_CLASSES[pred_idx]

    gradcam = GradCAM(bundle.model, bundle.model.features[-1])
    try:
        heatmap = gradcam.generate(tensor.to(bundle.device), target_class_idx=pred_idx)
    finally:
        gradcam.remove_hooks()

    heatmap_rgb = (cm.get_cmap("jet")(heatmap)[:, :, :3] * 255.0).astype(np.uint8)
    overlay_rgb = create_overlay_array(rgb_uint8, heatmap, alpha=0.45)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    scores = [
        ClassScore(
            code=code.upper(),
            display_name=CLASS_DISPLAY_NAMES[code],
            score=float(probs[idx]),
        )
        for idx, code in enumerate(CANONICAL_CLASSES)
    ]

    return GradCAMResponse(
        predicted_class=pred_code.upper(),
        predicted_display_name=CLASS_DISPLAY_NAMES[pred_code],
        scores=scores,
        original_image=_encode_png_data_url(rgb_uint8),
        gradcam_heatmap=_encode_png_data_url(heatmap_rgb),
        gradcam_overlay=_encode_png_data_url(overlay_rgb),
        target_layer="model.features[-1]",
        explanation=(
            "Grad-CAM highlights image regions that contribute to the model's output. "
            "It does not prove that the model has identified a clinically meaningful feature."
        ),
        processing_time_ms=round(elapsed_ms, 2),
        disclaimer=RESEARCH_DISCLAIMER,
    )
