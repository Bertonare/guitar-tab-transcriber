#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_DIR="$ROOT_DIR/backend"
FRONTEND_DIR="$ROOT_DIR/frontend"
WITH_MODELS="${1:-}"

echo "=== FRETLAB Setup (tanpa model AI di repo Git) ==="

echo "[1/3] Menyiapkan environment Python backend..."
cd "$BACKEND_DIR"
if command -v uv >/dev/null 2>&1; then
  uv venv --python 3.11 .venv || uv venv .venv
  uv pip install --python .venv/bin/python -e ".[dev]"
else
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -e ".[dev]"
fi

echo "[2/3] Menyiapkan dependensi frontend..."
cd "$FRONTEND_DIR"
npm install

if [[ "$WITH_MODELS" == "--with-models" ]]; then
  echo "[3/3] Mengunduh model AI ke cache lokal (~/.cache)..."
  cd "$BACKEND_DIR"
  .venv/bin/python scripts/download_models.py
else
  echo "[3/3] Lewati unduhan model AI sekarang."
  echo "      Model akan otomatis diunduh saat transkripsi pertama kali, atau jalankan:"
  echo "      cd backend && .venv/bin/python scripts/download_models.py"
fi

echo ""
echo "Setup selesai! Baca README.md dan MODELS.md untuk menjalankan backend & frontend."
