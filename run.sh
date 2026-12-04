#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
  echo "Creating Python virtual environment (.venv)..."
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -r requirements.txt
fi

echo "Starting AeroVolt Grid Operator Server at http://127.0.0.1:8000"
exec .venv/bin/uvicorn app:app --host 127.0.0.1 --port 8000
