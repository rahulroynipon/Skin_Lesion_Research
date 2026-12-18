"""Health check route."""

from fastapi import APIRouter

from app.schemas.responses import HealthResponse
from app.services.model_service import model_service

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    if model_service.is_loaded:
        b = model_service.bundle
        return HealthResponse(
            status="ok",
            model_loaded=True,
            device=str(b.device),
            experiment_id=b.experiment_id,
        )
    return HealthResponse(
        status="degraded",
        model_loaded=False,
        device="unavailable",
        experiment_id=None,
    )
