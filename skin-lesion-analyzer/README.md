# Skin Lesion AI Analyzer

Academic research demonstration web application for **Cross-Dataset Generalization of EfficientNet-B0 and ResNet50 for Multi-Class Skin Lesion Classification**, serving the trained **EXP-03** (`EfficientNet-B0` + `Weighted Random Sampling`) checkpoint.

## Structure
- `backend/` — FastAPI inference & Grad-CAM API (`http://127.0.0.1:8000`, Swagger UI at `/docs`)
- `frontend/` — Next.js App Router single-page UI (`http://127.0.0.1:3000`)

## Quick Start

1. **Start Backend:**
   ```bash
   cd Skin_Lesion_Research/skin-lesion-analyzer/backend
   cp .env.example .env
   ../../../.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```
2. **Start Frontend:**
   ```bash
   cd Skin_Lesion_Research/skin-lesion-analyzer/frontend
   cp .env.example .env.local
   npm run dev
   ```

## Research Limitations
This application is strictly an academic demonstration, not a clinical diagnostic device. External evaluation on BCN20000 (`n = 16,284`) showed a substantial domain-shift drop (`Macro F1: 76.00% -> 40.61%`) despite `83.41%` Macro ROC-AUC.
