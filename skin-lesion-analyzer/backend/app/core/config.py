"""Backend configuration loaded from environment variables."""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[2]
RESEARCH_ROOT = Path(__file__).resolve().parents[4]

# Ensure existing research modules (`src.*`) are importable without modifying them
if str(RESEARCH_ROOT) not in sys.path:
    sys.path.insert(0, str(RESEARCH_ROOT))


class Settings(BaseSettings):
    """Application settings configurable via environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Skin Lesion AI Analyzer API"
    app_version: str = "1.0.0"
    api_prefix: str = "/api/v1"

    host: str = "127.0.0.1"
    port: int = 8000

    checkpoint_path: str = (
        "models/efficientnet_b0/EXP-03_efficientnet_b0_weighted_sampling/best_model.pt"
    )
    device_preference: Literal["auto", "mps", "cpu"] = "auto"

    max_upload_size_bytes: int = 10 * 1024 * 1024  # 10 MB
    max_batch_size: int = 10
    min_image_dim: int = 32
    max_image_dim: int = 8192

    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"

    def resolved_checkpoint_path(self) -> Path:
        p = Path(self.checkpoint_path)
        return p if p.is_absolute() else (RESEARCH_ROOT / p).resolve()

    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
