#!/usr/bin/env bash
set -euo pipefail

# -----------------------------
# Configurable paths
# -----------------------------
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # mmsegmentation/
WEBAPP_DIR="${REPO_ROOT}/webapp"
BACKEND_DIR="${WEBAPP_DIR}/backend"
FRONTEND_DIR="${WEBAPP_DIR}/frontend"

# -----------------------------
# Set your config + checkpoint
# -----------------------------
export MMSEG_CONFIG="${MMSEG_CONFIG:-${REPO_ROOT}/configs/retina/retina_swin_tiny_upernet_1024.py}"

# Change this default to your real checkpoint file name:
export MMSEG_CKPT="${MMSEG_CKPT:-${REPO_ROOT}/work_dirs/retina_swin_tiny_1024/iter_14000.pth}"

export DEVICE="${DEVICE:-cuda:0}"

# Local ports
BACKEND_HOST="${BACKEND_HOST:-127.0.0.1}"
BACKEND_PORT="${BACKEND_PORT:-8000}"
FRONTEND_HOST="${FRONTEND_HOST:-127.0.0.1}"
FRONTEND_PORT="${FRONTEND_PORT:-5173}"

# export VITE_API_BASE="http://${BACKEND_HOST}:${BACKEND_PORT}"

# -----------------------------
# Helpers
# -----------------------------
die() { echo "❌ $*" >&2; exit 1; }

check_file() {
  [[ -f "$1" ]] || die "Missing file: $1"
}

cleanup() {
  echo ""
  echo "🧹 Shutting down..."
  if [[ -n "${BACKEND_PID:-}" ]] && kill -0 "$BACKEND_PID" 2>/dev/null; then
    kill "$BACKEND_PID" 2>/dev/null || true
  fi
  if [[ -n "${FRONTEND_PID:-}" ]] && kill -0 "$FRONTEND_PID" 2>/dev/null; then
    kill "$FRONTEND_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

# -----------------------------
# Validate
# -----------------------------
check_file "${MMSEG_CONFIG}"
check_file "${MMSEG_CKPT}"
check_file "${BACKEND_DIR}/server.py"
check_file "${FRONTEND_DIR}/package.json"

echo "✅ Repo root: ${REPO_ROOT}"
echo "✅ Config:    ${MMSEG_CONFIG}"
echo "✅ Checkpoint:${MMSEG_CKPT}"
echo "✅ Device:    ${DEVICE}"
# echo "✅ API base:  ${VITE_API_BASE}"
echo ""

# -----------------------------
# Start backend
# -----------------------------
echo "🚀 Starting backend..."
cd "${BACKEND_DIR}"

# Optional: install backend deps if needed
if [[ -f "requirements.txt" ]]; then
  echo "📦 Installing backend requirements (if not already)..."
  python -m pip install -r requirements.txt >/dev/null
fi

python -m uvicorn server:app --host "${BACKEND_HOST}" --port "${BACKEND_PORT}" &
BACKEND_PID=$!
echo "✅ Backend PID: ${BACKEND_PID}"

# Wait briefly to let backend boot
sleep 2

# -----------------------------
# Start frontend
# -----------------------------
echo "🚀 Starting frontend..."
cd "${FRONTEND_DIR}"

# Optional: install frontend deps if needed
if [[ ! -d "node_modules" ]]; then
  echo "📦 Installing frontend dependencies..."
  npm install
fi

npm run dev -- --host "${FRONTEND_HOST}" --port "${FRONTEND_PORT}" &
FRONTEND_PID=$!
echo "✅ Frontend PID: ${FRONTEND_PID}"
echo ""

echo "-------------------------------------------"
echo "✅ Backend:  http://${BACKEND_HOST}:${BACKEND_PORT}"
echo "✅ Frontend: http://${FRONTEND_HOST}:${FRONTEND_PORT}"
echo "-------------------------------------------"
echo "Press Ctrl+C to stop both."
echo ""

# Keep script running as long as either is alive
wait "$BACKEND_PID" "$FRONTEND_PID"
