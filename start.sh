#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

echo "=========================================="
echo "  Tech Content Agent — Pack & Go Launcher "
echo "=========================================="

# 1. Ensure virtual environment exists
if [ ! -x ".venv/bin/python" ]; then
    echo "[1/4] Creating Python virtual environment (.venv)..."
    python3 -m venv .venv
else
    echo "[1/4] Virtual environment found."
fi

PY="./.venv/bin/python"
export PATH="$PWD/.venv/bin:$PATH"

# 2. Install package dependencies if needed
if [ ! -f ".venv/.tca_installed" ] || [ "pyproject.toml" -nt ".venv/.tca_installed" ]; then
    echo "[2/4] Installing dependencies (pip install -e .)..."
    "$PY" -m pip install --upgrade pip
    "$PY" -m pip install -e .
    touch ".venv/.tca_installed"
else
    echo "[2/4] Dependencies already installed."
fi

# 3. Ensure .env exists
if [ ! -f ".env" ]; then
    cp .env.example .env
    echo ""
    echo "[!] Created .env from .env.example."
    echo "    Please edit .env with your TELEGRAM_BOT_TOKEN, AUTHORIZED_USER_IDS, and LLM settings,"
    echo "    then run ./start.sh again."
    exit 1
else
    echo "[3/4] Configuration (.env) found."
fi

# 4. Check FFmpeg
if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "[WARN] FFmpeg was not found in PATH. Video rendering requires FFmpeg."
fi

# 5. Initialize DB if missing and launch
if [ ! -f "data/db/tech_content_agent.db" ]; then
    echo "[4/4] Initializing SQLite database..."
    "$PY" -m src.cli init-db
else
    echo "[4/4] Database found."
fi

echo ""
echo "Starting Tech Content Agent..."
exec "$PY" -m src.cli run
