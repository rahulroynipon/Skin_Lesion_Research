"""Prediction and Grad-CAM routes."""

from __future__ import annotations

import base64
import io
import time

from fastapi import APIRouter, File, HTTPException, UploadFile, status
from PIL import Image

from app.core.config import get_settings
from app.core.model_loader import RESEARCH_DISCLAIMER, ModelLoadError
from app.schemas.responses import (
    BatchPredictionItem,
    BatchPredictionResponse,
    ErrorResponse,
    GradCAMResponse,
    PredictionModelInfo,
    PredictionResponse,
)
from app.services.gradcam_service import run_gradcam
from app.services.image_service import ImageValidationError, validate_and_preprocess_image
from app.services.model_service import model_service
from app.services.prediction_service import run_prediction

router = APIRouter(prefix="/predictions", tags=["Predictions"])


async def _prepare_input(file: UploadFile):
    settings = get_settings()
    try:
        bundle = model_service.bundle
    except ModelLoadError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not available for inference.",
        ) from exc

    raw_bytes = await file.read()
    try:
        tensor, rgb_uint8 = validate_and_preprocess_image(raw_bytes, file.filename, settings)
    except ImageValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    return tensor, rgb_uint8, bundle


@router.post(
    "",
    response_model=PredictionResponse,
    responses={400: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
async def predict_lesion(file: UploadFile = File(...)) -> PredictionResponse:
    tensor, _rgb, bundle = await _prepare_input(file)
    try:
        return run_prediction(tensor, bundle)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to run lesion prediction.",
        ) from exc


@router.post(
    "/gradcam",
    response_model=GradCAMResponse,
    responses={400: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
async def predict_with_gradcam(file: UploadFile = File(...)) -> GradCAMResponse:
    tensor, rgb_uint8, bundle = await _prepare_input(file)
    try:
        return run_gradcam(tensor, rgb_uint8, bundle)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to generate Grad-CAM visualization.",
        ) from exc


@router.post(
    "/batch",
    response_model=BatchPredictionResponse,
    responses={400: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
async def predict_batch(files: list[UploadFile] = File(...)) -> BatchPredictionResponse:
    settings = get_settings()
    try:
        bundle = model_service.bundle
    except ModelLoadError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not available for inference.",
        ) from exc

    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please upload at least one image file.",
        )
    if len(files) > settings.max_batch_size:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Batch upload supports at most {settings.max_batch_size} images at once.",
        )

    t0 = time.perf_counter()
    items: list[BatchPredictionItem] = []
    class_counts: dict[str, int] = {}
    succeeded = 0
    failed = 0

    for file in files:
        fname = file.filename or "uploaded_image"
        raw_bytes = await file.read()
        try:
            tensor, rgb_uint8 = validate_and_preprocess_image(raw_bytes, fname, settings)
            pred = run_prediction(tensor, bundle)
            buf = io.BytesIO()
            Image.fromarray(rgb_uint8).save(buf, format="PNG")
            preview_url = f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"
            top_score = max((s.score for s in pred.scores), default=0.0)
            class_counts[pred.predicted_class] = class_counts.get(pred.predicted_class, 0) + 1
            succeeded += 1
            items.append(
                BatchPredictionItem(
                    filename=fname,
                    status="ok",
                    predicted_class=pred.predicted_class,
                    predicted_display_name=pred.predicted_display_name,
                    top_score=top_score,
                    scores=pred.scores,
                    preview_image=preview_url,
                    processing_time_ms=pred.processing_time_ms,
                )
            )
        except ImageValidationError as exc:
            failed += 1
            items.append(
                BatchPredictionItem(
                    filename=fname,
                    status="error",
                    error=str(exc),
                )
            )

    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return BatchPredictionResponse(
        total_images=len(files),
        succeeded=succeeded,
        failed=failed,
        class_counts=class_counts,
        total_processing_time_ms=total_ms,
        items=items,
        model_info=PredictionModelInfo(
            experiment_id=bundle.experiment_id,
            architecture="EfficientNet-B0",
            training_strategy="Weighted Random Sampling",
            device=str(bundle.device),
        ),
        disclaimer=RESEARCH_DISCLAIMER,
    )
