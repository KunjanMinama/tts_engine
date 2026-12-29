#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if command -v python3.11 >/dev/null 2>&1; then
    PYTHON_BIN="python3.11"
fi

echo "[setup_mac] Creating virtualenv with $PYTHON_BIN..."
"$PYTHON_BIN" -m venv "$SCRIPT_DIR/venv"
"$SCRIPT_DIR/venv/bin/python3" -m pip install --upgrade pip setuptools wheel
"$SCRIPT_DIR/venv/bin/python3" -m pip install -r "$SCRIPT_DIR/requirements_mac.txt"

mkdir -p "$SCRIPT_DIR/voices" "$SCRIPT_DIR/models" "$SCRIPT_DIR/hf_cache" "$SCRIPT_DIR/pcm_cache" "$SCRIPT_DIR/logs" "$SCRIPT_DIR/ssl"

echo "[setup_mac] Verifying or staging offline IndicF5 + Vocos models..."
"$SCRIPT_DIR/venv/bin/python3" "$SCRIPT_DIR/download_models.py" \
    --models-dir "$SCRIPT_DIR/models" \
    --hf-cache "$SCRIPT_DIR/hf_cache"

echo "[setup_mac] Done. Drop <voice>.wav + <voice>.txt in voices/, place ssl/cert.pem + ssl/key.pem, and run ./start_mac.sh"
