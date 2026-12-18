"""Prediction service using the startup-loaded EXP-03 model."""

from __future__ import annotations

import time

import torch

from app.core.model_loader import (
    CLASS_DISPLAY_NAMES,
    RESEARCH_DISCLAIMER,
    LoadedModelBundle,
)
from app.schemas.responses import (
    ClassScore,
    PredictionModelInfo,
    PredictionResponse,
)
from src.data.label_mapping import CANONICAL_CLASSES


def run_prediction(tensor: torch.Tensor, bundle: LoadedModelBundle) -> PredictionResponse:
    """Run deterministic inference with torch.inference_mode() and return 7-class scores."""
    t0 = time.perf_counter()
    bundle.model.eval()
    with torch.inference_mode():
        inp = tensor.to(bundle.device)
        logits = bundle.model(inp)
        probs = torch.softmax(logits, dim=1).squeeze(0).detach().cpu().tolist()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    pred_idx = int(max(range(len(probs)), key=lambda i: probs[i]))
    pred_code = CANONICAL_CLASSES[pred_idx]

    scores = [
        ClassScore(
            code=code.upper(),
            display_name=CLASS_DISPLAY_NAMES[code],
            score=float(probs[idx]),
        )
        for idx, code in enumerate(CANONICAL_CLASSES)
    ]

    return PredictionResponse(
        predicted_class=pred_code.upper(),
        predicted_display_name=CLASS_DISPLAY_NAMES[pred_code],
        scores=scores,
        processing_time_ms=round(elapsed_ms, 2),
        model_info=PredictionModelInfo(
            experiment_id=bundle.experiment_id,
            architecture="EfficientNet-B0",
            training_strategy="Weighted Random Sampling",
            device=str(bundle.device),
        ),
        disclaimer=RESEARCH_DISCLAIMER,
    )
