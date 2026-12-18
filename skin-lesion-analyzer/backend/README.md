# Skin Lesion AI Analyzer — FastAPI Backend

Academic research demonstration backend serving the trained **EXP-03** (`EfficientNet-B0` + `Weighted Random Sampling`) checkpoint from `Skin_Lesion_Research/`.

## Setup & Running

```bash
cd Skin_Lesion_Research/skin-lesion-analyzer/backend
cp .env.example .env
# Using the existing project virtual environment:
../../../.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
```

## Endpoints (`/api/v1`)
- `GET /api/v1/health` — API health, model load status, and inference device (`mps` / `cpu`)
- `GET /api/v1/model/info` — EXP-03 architecture and research metadata
- `GET /api/v1/classes` — Canonical 7 lesion classes (`AKIEC`, `BCC`, `BKL`, `DF`, `MEL`, `NV`, `VASC`)
- `POST /api/v1/predictions` — Multipart image inference returning 7-class softmax scores
- `POST /api/v1/predictions/gradcam` — Multipart image inference + Grad-CAM (`model.features[-1]`) heatmap and overlay
- `GET /docs` — Interactive Swagger UI

## Running Tests

```bash
cd Skin_Lesion_Research/skin-lesion-analyzer/backend
../../../.venv/bin/pytest -v
```
