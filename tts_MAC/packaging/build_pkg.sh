#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TTS_MAC_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
DIST_DIR="$TTS_MAC_DIR/dist"
WORK_DIR="$TTS_MAC_DIR/build/pkg_work"
PAYLOAD_ROOT="$WORK_DIR/payload"
SCRIPTS_DIR="$WORK_DIR/scripts"

INSTALL_HOME="/Library/Application Support/BizVoiceTTS"
STAGE_HOME="${PAYLOAD_ROOT}${INSTALL_HOME}"

PKG_VERSION="${PKG_VERSION:-1.0.0}"
INCLUDE_INDICF5="${INCLUDE_INDICF5:-1}"
RUN_SMOKE_TEST="${RUN_SMOKE_TEST:-1}"
PYTHON_SERIES="${PYTHON_SERIES:-3.11}"

echo "=== Building BizVoiceTTS-Mac-arm64.pkg (IndicF5-only v${PKG_VERSION}) ==="
echo "Arch: $(uname -m) | INCLUDE_INDICF5=${INCLUDE_INDICF5}"

rm -rf "$WORK_DIR"
mkdir -p \
    "$STAGE_HOME/app/providers" \
    "$STAGE_HOME/app/defaults/voices" \
    "$STAGE_HOME/app/defaults/ssl" \
    "$STAGE_HOME/app/packaging" \
    "$STAGE_HOME/python" \
    "$STAGE_HOME/models" \
    "$STAGE_HOME/hf_cache" \
    "${PAYLOAD_ROOT}/Library/LaunchAgents" \
    "${PAYLOAD_ROOT}/usr/local/bin" \
    "$SCRIPTS_DIR" \
    "$DIST_DIR"

# 1. Fetch relocatable python-build-standalone (aarch64-apple-darwin) with SHA-256 check
LATEST_META_URL="https://raw.githubusercontent.com/astral-sh/python-build-standalone/latest-release/latest-release.json"
META_JSON="$WORK_DIR/latest-release.json"
curl -fsSL "$LATEST_META_URL" -o "$META_JSON"

ASSET_INFO="$(python3 - "$META_JSON" "$PYTHON_SERIES" <<'PYEOF'
import json, re, sys, urllib.request

meta_path, py_series = sys.argv[1], sys.argv[2]
meta = json.load(open(meta_path, "r", encoding="utf-8"))
prefix = meta["asset_url_prefix"].rstrip("/")
pattern = re.compile(rf"(cpython-{re.escape(py_series)}\.\d+\+\d+-aarch64-apple-darwin-install_only\.tar\.gz)$")

sha_text = urllib.request.urlopen(f"{prefix}/SHA256SUMS", timeout=30).read().decode("utf-8", errors="ignore")
for line in sha_text.splitlines():
    parts = line.strip().split()
    if len(parts) < 2:
        continue
    sha, fname = parts[0], parts[-1].lstrip("*")
    fname = fname.split("/")[-1]
    if pattern.fullmatch(fname):
        print(f"{prefix}/{fname}\t{fname}\t{sha}")
        sys.exit(0)

raise SystemExit(f"Could not find Python {py_series} aarch64-apple-darwin-install_only.tar.gz in SHA256SUMS")
PYEOF
)"

PYTHON_URL="$(printf '%s' "$ASSET_INFO" | cut -f1)"
PYTHON_ARCHIVE="$(printf '%s' "$ASSET_INFO" | cut -f2)"
PYTHON_SHA256="$(printf '%s' "$ASSET_INFO" | cut -f3)"

PYTHON_TAR="$WORK_DIR/$PYTHON_ARCHIVE"
echo "[build_pkg] Downloading ${PYTHON_URL}..."
curl -fsSL "$PYTHON_URL" -o "$PYTHON_TAR"
echo "${PYTHON_SHA256}  ${PYTHON_TAR}" | shasum -a 256 -c -
tar -xzf "$PYTHON_TAR" -C "$STAGE_HOME"
rm -f "$PYTHON_TAR"

PY_BIN="$STAGE_HOME/python/bin/python3"
if [ ! -x "$PY_BIN" ]; then
    echo "Error: Relocatable python3 binary not found at $PY_BIN"
    exit 1
fi

# 2. Install IndicF5 Python runtime dependencies without pip cache bloat
"$PY_BIN" -m pip install --no-cache-dir --upgrade pip setuptools wheel
"$PY_BIN" -m pip install --no-cache-dir -r "$TTS_MAC_DIR/requirements_mac.txt"

# Trim stdlib tests inside standalone Python runtime to keep .pkg lean
rm -rf "$STAGE_HOME/python/lib/python${PYTHON_SERIES}/test" "$STAGE_HOME/python/lib/python${PYTHON_SERIES}/idlelib"

# 3. Copy IndicF5 application files and defaults
cp "$TTS_MAC_DIR/tts_service.py" "$STAGE_HOME/app/"
cp "$TTS_MAC_DIR/download_models.py" "$STAGE_HOME/app/"
cp "$TTS_MAC_DIR/requirements_mac.txt" "$STAGE_HOME/app/"
cp "$TTS_MAC_DIR/start_mac.sh" "$STAGE_HOME/app/"
cp "$TTS_MAC_DIR/setup_mac.sh" "$STAGE_HOME/app/"
cp "$TTS_MAC_DIR/README.md" "$STAGE_HOME/app/"
cp "$TTS_MAC_DIR/providers/__init__.py" "$STAGE_HOME/app/providers/"
cp "$TTS_MAC_DIR/providers/base.py" "$STAGE_HOME/app/providers/"
cp "$TTS_MAC_DIR/providers/en_to_devanagari.py" "$STAGE_HOME/app/providers/"
cp "$TTS_MAC_DIR/providers/indicf5_provider.py" "$STAGE_HOME/app/providers/"
if [ -f "$TTS_MAC_DIR/providers/cmudict.json.gz" ]; then
    cp "$TTS_MAC_DIR/providers/cmudict.json.gz" "$STAGE_HOME/app/providers/"
fi
cp "$TTS_MAC_DIR/tts_config.json" "$STAGE_HOME/app/defaults/tts_config.json"
cp "$TTS_MAC_DIR/packaging/com.bizvoice.tts.daemon.plist" "$STAGE_HOME/app/packaging/"

cp "$TTS_MAC_DIR/packaging/com.bizvoice.tts.plist" "${PAYLOAD_ROOT}/Library/LaunchAgents/com.bizvoice.tts.plist"
cp "$TTS_MAC_DIR/packaging/bizvoice-tts" "${PAYLOAD_ROOT}/usr/local/bin/bizvoice-tts"

cp "$TTS_MAC_DIR/packaging/preinstall" "$SCRIPTS_DIR/preinstall"
cp "$TTS_MAC_DIR/packaging/postinstall" "$SCRIPTS_DIR/postinstall"

if [ -d "$TTS_MAC_DIR/voices" ]; then
    cp -R "$TTS_MAC_DIR/voices/." "$STAGE_HOME/app/defaults/voices/"
fi
if [ -f "$TTS_MAC_DIR/ssl/cert.pem" ] && [ -f "$TTS_MAC_DIR/ssl/key.pem" ]; then
    cp "$TTS_MAC_DIR/ssl/cert.pem" "$STAGE_HOME/app/defaults/ssl/cert.pem"
    cp "$TTS_MAC_DIR/ssl/key.pem" "$STAGE_HOME/app/defaults/ssl/key.pem"
    chmod 600 "$STAGE_HOME/app/defaults/ssl/key.pem"
fi

# Bundle local pre-staged IndicF5/Vocos directories or hf_cache if present
if [ -d "$TTS_MAC_DIR/models/indicf5" ]; then
    echo "[build_pkg] Copying pre-staged models/indicf5..."
    cp -a "$TTS_MAC_DIR/models/indicf5" "$STAGE_HOME/models/"
fi
if [ -d "$TTS_MAC_DIR/models/vocos" ]; then
    echo "[build_pkg] Copying pre-staged models/vocos..."
    cp -a "$TTS_MAC_DIR/models/vocos" "$STAGE_HOME/models/"
fi
if [ -d "$TTS_MAC_DIR/hf_cache/hub" ]; then
    echo "[build_pkg] Copying pre-staged hf_cache..."
    cp -a "$TTS_MAC_DIR/hf_cache/." "$STAGE_HOME/hf_cache/"
fi

# Populate offline hf_cache only when no local IndicF5 weights were already staged
if [ "$INCLUDE_INDICF5" = "1" ]; then
    "$PY_BIN" "$STAGE_HOME/app/download_models.py" \
        --models-dir "$STAGE_HOME/models" \
        --hf-cache "$STAGE_HOME/hf_cache"
fi

# Clean HuggingFace lock files before archiving payload
find "$STAGE_HOME/hf_cache" -name "*.lock" -delete 2>/dev/null || true
rm -rf "$STAGE_HOME/hf_cache/hub/.locks" 2>/dev/null || true

# Enforce LF line endings and permissions on all scripts even when authored on Windows
perl -pi -e 's/\r\n/\n/g' \
    "$STAGE_HOME/app/start_mac.sh" \
    "$STAGE_HOME/app/setup_mac.sh" \
    "${PAYLOAD_ROOT}/usr/local/bin/bizvoice-tts" \
    "$SCRIPTS_DIR/preinstall" \
    "$SCRIPTS_DIR/postinstall" \
    "${PAYLOAD_ROOT}/Library/LaunchAgents/com.bizvoice.tts.plist" \
    "$STAGE_HOME/app/packaging/com.bizvoice.tts.daemon.plist"
chmod 755 \
    "$STAGE_HOME/app/start_mac.sh" \
    "$STAGE_HOME/app/setup_mac.sh" \
    "${PAYLOAD_ROOT}/usr/local/bin/bizvoice-tts" \
    "$SCRIPTS_DIR/preinstall" \
    "$SCRIPTS_DIR/postinstall"
chmod 644 "${PAYLOAD_ROOT}/Library/LaunchAgents/com.bizvoice.tts.plist"

# 4. Verify bundled Python imports (and full offline synthesis when weights are included)
echo "[build_pkg] Verifying bundled Python imports..."
PYTHONPATH="$STAGE_HOME/app" "$PY_BIN" -c "
import fastapi, uvicorn, torch, torchaudio, transformers, soundfile, vocos
from f5_tts.infer.utils_infer import infer_batch_process, load_model, load_vocoder
import tts_service
from providers import IndicF5Provider
from providers.en_to_devanagari import english_to_devanagari
assert english_to_devanagari('Hello')
print('Import verification OK | routes=', len(tts_service.app.routes))
"

if [ "$RUN_SMOKE_TEST" = "1" ] && [ "$INCLUDE_INDICF5" = "1" ]; then
    echo "[build_pkg] Running offline IndicF5 load and synthesis smoke test..."
    SMOKE_VOICES="$WORK_DIR/smoke_voices"
    mkdir -p "$SMOKE_VOICES"
    if ls "$STAGE_HOME/app/defaults/voices/"*.wav >/dev/null 2>&1; then
        cp -R "$STAGE_HOME/app/defaults/voices/." "$SMOKE_VOICES/"
    else
        # Create temporary reference WAV + transcript in $WORK_DIR only for CI smoke test
        "$PY_BIN" - "$SMOKE_VOICES" <<'PYEOF'
import math, os, struct, sys, wave

out_dir = sys.argv[1]
sr = 24000
frames = bytearray()
for i in range(sr * 2):
    val = int(4000 * math.sin(2.0 * math.pi * 220.0 * (i / sr)))
    frames.extend(struct.pack("<h", val))

with wave.open(os.path.join(out_dir, "smoke.wav"), "wb") as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(sr)
    wf.writeframes(bytes(frames))

with open(os.path.join(out_dir, "smoke.txt"), "w", encoding="utf-8") as tf:
    tf.write("Welcome to BizRTC.\n")
PYEOF
    fi

    BIZVOICE_TTS_HOME="$WORK_DIR/smoke_home" \
    BIZVOICE_MODELS_DIR="$STAGE_HOME/models" \
    TTS_CONFIG_PATH="$STAGE_HOME/app/defaults/tts_config.json" \
    VOICES_DIR="$SMOKE_VOICES" \
    HF_CACHE_DIR="$STAGE_HOME/hf_cache" \
    HF_HOME="$STAGE_HOME/hf_cache" \
    HF_HUB_CACHE="$STAGE_HOME/hf_cache/hub" \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    PYTORCH_ENABLE_MPS_FALLBACK=1 \
    PYTHONPATH="$STAGE_HOME/app" \
    "$PY_BIN" -c "
import numpy as np
from providers import IndicF5Provider
ind = IndicF5Provider(
    voices_dir='$SMOKE_VOICES',
    local_models_dir='$STAGE_HOME/models',
    hf_cache_dir='$STAGE_HOME/hf_cache',
    warmup=False,
    offline_only=True,
)
ind.load()
assert ind.ema_model is not None and ind.vocoder is not None, 'IndicF5 modules missing'
print('Smoke IndicF5 OK | source=', ind.load_source, 'device=', ind.device, 'voices=', ind.list_voices())
assert ind.list_voices(), 'Expected at least one smoke voice'
pcm = ind.synthesize_pcm('Hello from BizVoice.')
arr = np.frombuffer(pcm, dtype=np.int16)
assert arr.size > 2400, f'IndicF5 produced too few samples: {arr.size}'
peak = int(np.max(np.abs(arr)))
assert peak > 50, f'IndicF5 produced silent audio (peak={peak})'
assert not np.all(arr == arr[0]), 'IndicF5 produced constant DC audio'
print('Smoke IndicF5 synthesis bytes=', len(pcm), 'samples=', arr.size, 'peak=', peak)
"
    rm -rf "$WORK_DIR/smoke_home" "$SMOKE_VOICES"
fi

# 5. Build component .pkg and distribution .pkg
COMPONENT_PKG="$WORK_DIR/BizVoiceTTS-component.pkg"
FINAL_PKG="$DIST_DIR/BizVoiceTTS-Mac-arm64.pkg"

pkgbuild \
    --root "$PAYLOAD_ROOT" \
    --scripts "$SCRIPTS_DIR" \
    --identifier "com.bizrtc.bizvoice.tts" \
    --version "$PKG_VERSION" \
    --install-location "/" \
    "$COMPONENT_PKG"

productbuild \
    --package "$COMPONENT_PKG" \
    "$FINAL_PKG"

rm -rf "$WORK_DIR"
ls -lh "$FINAL_PKG"
echo "=== Built installer cleanly: $FINAL_PKG ==="
