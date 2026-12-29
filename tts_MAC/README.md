# BizVoice Mac IndicF5 Service (`https://bizagent.bizrtc.com:5004`)

Offline **AI4Bharat IndicF5** macOS Apple Silicon TTS service built for a **96 GB RAM Mac Studio** with zero-shot `.wav` voice cloning on Apple Silicon Metal GPU (`mps`), cached reference audio tensors, and startup shader warmup.

## Folder Structure (`tts_MAC/`)

- `tts_service.py` — Port `5004` HTTPS/WSS FastAPI server supporting both **independent HTTP audio APIs** (`/api/tts`, `/api/tts/stream`, `/v1/audio/speech`) and **real-time WebSocket PCM streaming** (`/api/speak`, `/api/speak_steps`, `/ws/tts`, `/api/getautobot`, `/api/fallback`, `/api/clearchat`, `/api/cache_extension`, `/api/voices`, `/api/config`, `/api/reload`).
- `tts_config.json` — Live hot-reloaded IndicF5 configuration (no restart needed when editing parameters or adding `.wav` voices).
- `providers/` — Modular `IndicF5Provider`, `TTSRegistry`, and 24 kHz PCM utilities.
- `voices/` — Drop `<name>.wav` + `<name>.txt` here for instant IndicF5 zero-shot voice cloning.
- `models/` — Optional pre-extracted local `models/indicf5/` + `models/vocos/` folders if shipping downloaded weights directly without Hugging Face Hub cache.
- `hf_cache/` — Offline Hugging Face cache (`ai4bharat/IndicF5` + `charactr/vocos-mel-24khz` + cached `transformers_modules`).
- `ssl/` — Place `cert.pem` + `key.pem` for `https://bizagent.bizrtc.com:5004`.
- `packaging/` — `.pkg` installer scripts, `LaunchAgent` (`mps` GPU enabled) / optional headless `LaunchDaemon`, and `bizvoice-tts` CLI.

## Using the Service Independently (Any Product / App / `curl`)

Any client can generate `.wav` or `.pcm` audio directly over HTTP without a WebSocket or BizVoice session:

```bash
curl -k -X POST https://127.0.0.1:5004/api/tts \
  -H "Content-Type: application/json" \
  -d '{"text": "नमस्ते, मैं आपकी क्या मदद कर सकती हूँ?", "lang": "hi", "voice": "default", "format": "wav"}' \
  --output speech.wav
```

Also available:
- `GET /api/tts?text=Hello+world&lang=en&format=wav`
- `POST /api/tts/stream` (chunked HTTP audio stream)
- `POST /v1/audio/speech` (OpenAI-compatible `{"input": "...", "voice": "default", "response_format": "wav"}`)
- Optional auth: set `TTS_API_KEY` env var or `"api_key"` in `tts_config.json` to require `Authorization: Bearer <key>` or `X-API-Key: <key>` on `/api/tts*` and `/v1/audio/speech`.

## Using Your Already-Downloaded Models vs GitHub Actions `.pkg`

- **Why GitHub Actions downloads IndicF5 during `.pkg` build:** GitHub blocks pushing raw files over 100 MB (such as IndicF5's `~1.3 GB` `model.safetensors`) directly into regular Git commits without Git LFS. So on a clean GitHub Actions `macos-latest` runner, `download_models.py` pulls `ai4bharat/IndicF5` and `charactr/vocos-mel-24khz` directly on the runner and bakes them inside `BizVoiceTTS-Mac-arm64.pkg`, so the **target Mac Studio needs zero downloads**.
- **If building directly on a Mac using your already-downloaded weights:** Copy either:
  1. `models--ai4bharat--IndicF5` + `models--charactr--vocos-mel-24khz` into `tts_MAC/hf_cache/hub/`, OR
  2. Extracted snapshot contents into `tts_MAC/models/indicf5/` + `tts_MAC/models/vocos/`.
  `download_models.py` and `build_pkg.sh` detect local weights automatically and skip downloading.

## Building & Installing via GitHub Actions `.pkg`

1. Push the repository to GitHub and trigger **Actions -> Build BizVoice Mac TTS (.pkg)** (`.github/workflows/build_tts_mac_pkg.yml`).
2. Optional repository secrets for pre-baking SSL certs into `.pkg`: `SSL_CERT_PEM`, `SSL_KEY_PEM` (plus `HF_TOKEN` if needed).
3. Download **`BizVoiceTTS-Mac-arm64.pkg`** onto the Mac Studio and install (`sudo installer -pkg BizVoiceTTS-Mac-arm64.pkg -target /` or double-click).
4. Drop your custom `<name>.wav` + `<name>.txt` voice clips into `/Library/Application Support/BizVoiceTTS/voices/` and (if not injected via secrets) copy `cert.pem` + `key.pem` into `/Library/Application Support/BizVoiceTTS/ssl/`.

## Installed Paths on Mac Studio

- Runtime Home: `/Library/Application Support/BizVoiceTTS/`
  - Custom voice clips: `/Library/Application Support/BizVoiceTTS/voices/`
  - Live configuration: `/Library/Application Support/BizVoiceTTS/tts_config.json`
  - SSL certificates: `/Library/Application Support/BizVoiceTTS/ssl/{cert.pem,key.pem}`
  - Service logs: `/Library/Application Support/BizVoiceTTS/logs/`
- LaunchAgent (auto-starts in logged-in GUI session so Metal MPS GPU works): `/Library/LaunchAgents/com.bizvoice.tts.plist`
- CLI helper: `bizvoice-tts status | start | stop | restart | reload | logs | install-daemon`

## Fast Performance Tuning (`tts_config.json` -> `indicf5`)

- `"nfe_step": 12` — Fast 12-step flow-matching inference (~2.5x faster than 32). Raise to `16`–`24` for maximum fidelity or `10` for fastest real-time speed.
- `"dtype": "float32"` — Safest precision for Metal MPS without half-precision audio distortion (fits easily in 96 GB unified memory).
- `"compile": false` — Keeps startup and synthesis crash-free on Apple Silicon MPS.
- `"cache_ref_audio": true` & `"warmup": true` — Pre-caches `.wav` voice tensors and compiles Metal kernels at boot before the first call arrives.
- `"chunk_max_chars": 160` & `"cross_fade_duration": 0.12` — Lowers first-audio latency while keeping chunk boundaries smooth.
