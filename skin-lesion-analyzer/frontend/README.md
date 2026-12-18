# Skin Lesion AI Analyzer — Next.js Frontend

Single-page Next.js (App Router, TypeScript, Tailwind CSS) interface connecting to the FastAPI backend serving the trained **EXP-03** (`EfficientNet-B0`) checkpoint.

## Setup & Running

```bash
cd Skin_Lesion_Research/skin-lesion-analyzer/frontend
cp .env.example .env.local
npm install
npm run dev
```

Open `http://127.0.0.1:3000` (with the FastAPI backend running on `http://127.0.0.1:8000`).

## Build & Lint

```bash
npm run lint
npm run build
```
