"""Singleton lifecycle manager for the loaded EXP-03 model."""

from __future__ import annotations

from app.core.config import Settings
from app.core.model_loader import LoadedModelBundle, ModelLoadError, load_exp03_model


class ModelService:
    """Holds the single startup-loaded EXP-03 model instance."""

    def __init__(self) -> None:
        self._bundle: LoadedModelBundle | None = None
        self._load_error: str | None = None

    def startup(self, settings: Settings) -> None:
        try:
            self._bundle = load_exp03_model(
                checkpoint_path=settings.resolved_checkpoint_path(),
                device_preference=settings.device_preference,
            )
            self._load_error = None
        except ModelLoadError as exc:
            self._bundle = None
            self._load_error = str(exc)
            raise

    @property
    def is_loaded(self) -> bool:
        return self._bundle is not None

    @property
    def bundle(self) -> LoadedModelBundle:
        if self._bundle is None:
            raise ModelLoadError(self._load_error or "Model is not loaded.")
        return self._bundle


model_service = ModelService()
