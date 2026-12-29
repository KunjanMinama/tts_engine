#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# Detect installed bundle layout (/Library/Application Support/BizVoiceTTS/{app,python,...})
# versus direct workspace / source folder layout (tts_MAC/).
if [ -n "${BIZVOICE_TTS_HOME:-}" ]; then
    HOME_DIR="$BIZVOICE_TTS_HOME"
    APP_DIR="$SCRIPT_DIR"
elif [ -d "/Library/Application Support/BizVoiceTTS/python" ] && [ "$SCRIPT_DIR" = "/Library/Application Support/BizVoiceTTS/app" ]; then
    HOME_DIR="/Library/Application Support/BizVoiceTTS"
    APP_DIR="$SCRIPT_DIR"
else
    HOME_DIR="$SCRIPT_DIR"
    APP_DIR="$SCRIPT_DIR"
fi

export BIZVOICE_TTS_HOME="$HOME_DIR"
export TTS_CONFIG_PATH="${TTS_CONFIG_PATH:-$HOME_DIR/tts_config.json}"
export VOICES_DIR="${VOICES_DIR:-$HOME_DIR/voices}"
export PCM_CACHE_DIR="${PCM_CACHE_DIR:-$HOME_DIR/pcm_cache}"
export PYTORCH_ENABLE_MPS_FALLBACK="${PYTORCH_ENABLE_MPS_FALLBACK:-1}"
export PYTOCH_ENABLE_MPS_FALLBACK="${PYTOCH_ENABLE_MPS_FALLBACK:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

if [ -d "$HOME_DIR/models/indicf5" ]; then
    export BIZVOICE_MODELS_DIR="${BIZVOICE_MODELS_DIR:-$HOME_DIR/models}"
elif [ -d "$APP_DIR/models/indicf5" ]; then
    export BIZVOICE_MODELS_DIR="${BIZVOICE_MODELS_DIR:-$APP_DIR/models}"
fi

if [ -d "$HOME_DIR/hf_cache" ]; then
    export HF_HOME="${HF_HOME:-$HOME_DIR/hf_cache}"
elif [ -d "$APP_DIR/hf_cache" ]; then
    export HF_HOME="${HF_HOME:-$APP_DIR/hf_cache}"
fi

if [ -x "$HOME_DIR/python/bin/python3" ]; then
    PYTHON_BIN="$HOME_DIR/python/bin/python3"
elif [ -x "$APP_DIR/venv/bin/python3" ]; then
    PYTHON_BIN="$APP_DIR/venv/bin/python3"
else
    PYTHON_BIN="$(command -v python3)"
fi

mkdir -p "$VOICES_DIR" "$PCM_CACHE_DIR" "$HOME_DIR/logs"
cd "$APP_DIR"
exec "$PYTHON_BIN" -u "$APP_DIR/tts_service.py"
