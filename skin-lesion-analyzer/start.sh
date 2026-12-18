#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="$SCRIPT_DIR"
RESEARCH_DIR="$(cd "$APP_DIR/.." && pwd)"
WORKSPACE_DIR="$(cd "$RESEARCH_DIR/.." && pwd)"
BACKEND_DIR="$APP_DIR/backend"
FRONTEND_DIR="$APP_DIR/frontend"

echo "=== Skin Lesion AI Analyzer — Startup ==="

# 1. Ensure Node.js & npm are available (including nvm fallback)
if ! command -v npm >/dev/null 2>&1; then
  for node_bin in "$HOME/.nvm/versions/node/"*/bin; do
    if [ -x "$node_bin/npm" ]; then
      export PATH="$node_bin:$PATH"
      break
    fi
  done
fi

if ! command -v npm >/dev/null 2>&1; then
  echo "Error: npm is not installed or not in PATH."
  exit 1
fi

# 2. Locate or create Python virtual environment
PYTHON_BIN=""
for candidate in \
  "$BACKEND_DIR/.venv/bin/python3" \
  "$RESEARCH_DIR/.venv/bin/python3" \
  "$WORKSPACE_DIR/.venv/bin/python3"; do
  if [ -x "$candidate" ]; then
    PYTHON_BIN="$candidate"
    break
  fi
done

if [ -z "$PYTHON_BIN" ]; then
  echo "No Python virtual environment found. Creating $BACKEND_DIR/.venv ..."
  python3 -m venv "$BACKEND_DIR/.venv"
  PYTHON_BIN="$BACKEND_DIR/.venv/bin/python3"
fi

echo "Using Python: $PYTHON_BIN"

# 3. Install missing Python backend packages if needed
if ! "$PYTHON_BIN" -c "import fastapi, uvicorn, torch, torchvision, pydantic_settings, multipart, PIL, matplotlib, numpy" >/dev/null 2>&1; then
  echo "Missing Python backend packages detected. Installing from backend/requirements.txt ..."
  "$PYTHON_BIN" -m pip install --upgrade pip
  "$PYTHON_BIN" -m pip install -r "$BACKEND_DIR/requirements.txt"
else
  echo "Python backend dependencies: OK"
fi

# 4. Install missing frontend node_modules if needed
if [ ! -d "$FRONTEND_DIR/node_modules" ] || [ ! -x "$FRONTEND_DIR/node_modules/.bin/next" ]; then
  echo "node_modules missing in frontend/. Running npm install ..."
  npm --prefix "$FRONTEND_DIR" install
else
  echo "Frontend node_modules: OK"
fi

# 5. Start backend and frontend together with clean shutdown trap
BACKEND_PID=""
FRONTEND_PID=""

cleanup() {
  echo ""
  echo "Shutting down Skin Lesion AI Analyzer..."
  if [ -n "$FRONTEND_PID" ] && kill -0 "$FRONTEND_PID" >/dev/null 2>&1; then
    kill "$FRONTEND_PID" >/dev/null 2>&1 || true
  fi
  if [ -n "$BACKEND_PID" ] && kill -0 "$BACKEND_PID" >/dev/null 2>&1; then
    kill "$BACKEND_PID" >/dev/null 2>&1 || true
  fi
  wait >/dev/null 2>&1 || true
}

trap cleanup EXIT INT TERM

echo "Starting FastAPI backend on http://127.0.0.1:8000 ..."
MPLCONFIGDIR=/tmp/mplconfig \
PYTHONPATH="$BACKEND_DIR:$RESEARCH_DIR" \
  "$PYTHON_BIN" -m uvicorn app.main:app --host 127.0.0.1 --port 8000 &
BACKEND_PID=$!

echo "Starting Next.js frontend on http://localhost:3000 ..."
npm --prefix "$FRONTEND_DIR" run dev -- --port 3000 &
FRONTEND_PID=$!

echo ""
echo "Application is starting:"
echo "  Frontend: http://localhost:3000"
echo "  Backend:  http://127.0.0.1:8000"
echo "Press Ctrl+C to stop both servers."
echo ""

wait
