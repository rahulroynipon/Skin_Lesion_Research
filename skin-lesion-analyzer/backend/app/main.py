"""FastAPI application entrypoint for Skin Lesion AI Analyzer."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import classes, health, model_info, prediction
from app.core.config import get_settings
from app.services.model_service import model_service


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    model_service.startup(settings)
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Academic research demonstration API serving the trained EXP-03 "
            "EfficientNet-B0 model for 7-class skin lesion classification and Grad-CAM."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.exception_handler(HTTPException)
    async def http_exception_handler(_request: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": "request_error", "detail": str(exc.detail)},
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        _request: Request, _exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "error": "validation_error",
                "detail": "Invalid request payload. Please upload a valid image file under 'file'.",
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, _exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={
                "error": "internal_server_error",
                "detail": "An unexpected server error occurred.",
            },
        )

    app.include_router(health.router, prefix=settings.api_prefix)
    app.include_router(model_info.router, prefix=settings.api_prefix)
    app.include_router(classes.router, prefix=settings.api_prefix)
    app.include_router(prediction.router, prefix=settings.api_prefix)
    return app


app = create_app()
