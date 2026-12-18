"""Pydantic response and error schemas for the Skin Lesion AI Analyzer API."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class ErrorResponse(BaseModel):
    error: str
    detail: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str
    experiment_id: Optional[str] = None


class ModelInfoResponse(BaseModel):
    model_name: str
    architecture: str
    experiment_id: str
    training_strategy: str
    num_classes: int
    input_size: list[int] = Field(default_factory=lambda: [224, 224])
    research_purpose: str
    checkpoint_epoch: int


class ClassItem(BaseModel):
    index: int
    code: str
    display_name: str


class ClassesResponse(BaseModel):
    classes: list[ClassItem]


class ClassScore(BaseModel):
    code: str
    display_name: str
    score: float


class PredictionModelInfo(BaseModel):
    experiment_id: str
    architecture: str
    training_strategy: str
    device: str


class PredictionResponse(BaseModel):
    predicted_class: str
    predicted_display_name: str
    scores: list[ClassScore]
    processing_time_ms: float
    model_info: PredictionModelInfo
    disclaimer: str


class GradCAMResponse(BaseModel):
    predicted_class: str
    predicted_display_name: str
    scores: list[ClassScore]
    original_image: str
    gradcam_heatmap: str
    gradcam_overlay: str
    target_layer: str
    explanation: str
    processing_time_ms: float
    disclaimer: str
