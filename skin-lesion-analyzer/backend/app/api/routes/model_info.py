"""Model metadata route."""

from fastapi import APIRouter, HTTPException, status

from app.core.model_loader import ModelLoadError
from app.schemas.responses import ModelInfoResponse
from app.services.model_service import model_service

router = APIRouter(tags=["Model"])


@router.get("/model/info", response_model=ModelInfoResponse)
def get_model_info() -> ModelInfoResponse:
    try:
        b = model_service.bundle
    except ModelLoadError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    return ModelInfoResponse(
        model_name="EfficientNet-B0 (EXP-03)",
        architecture="EfficientNet-B0",
        experiment_id=b.experiment_id,
        training_strategy="Weighted Random Sampling",
        num_classes=b.num_classes,
        input_size=[224, 224],
        research_purpose=(
            "Cross-Dataset Generalization of EfficientNet-B0 and ResNet50 for "
            "Multi-Class Skin Lesion Classification (HAM10000 -> BCN20000)"
        ),
        checkpoint_epoch=b.epoch,
    )
