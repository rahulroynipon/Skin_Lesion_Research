"""Prediction and Grad-CAM routes."""

from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, UploadFile, status

from app.core.config import get_settings
from app.core.model_loader import ModelLoadError
from app.schemas.responses import ErrorResponse, GradCAMResponse, PredictionResponse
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
