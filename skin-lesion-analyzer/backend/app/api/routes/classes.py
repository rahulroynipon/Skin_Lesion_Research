"""Canonical 7-class metadata route."""

from fastapi import APIRouter

from app.core.model_loader import CLASS_DISPLAY_NAMES
from app.schemas.responses import ClassesResponse, ClassItem
from src.data.label_mapping import CANONICAL_CLASSES

router = APIRouter(tags=["Classes"])


@router.get("/classes", response_model=ClassesResponse)
def list_classes() -> ClassesResponse:
    items = [
        ClassItem(
            index=idx,
            code=code.upper(),
            display_name=CLASS_DISPLAY_NAMES[code],
        )
        for idx, code in enumerate(CANONICAL_CLASSES)
    ]
    return ClassesResponse(classes=items)
