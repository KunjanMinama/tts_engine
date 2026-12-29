# BizVoice Mac TTS Engine (`IndicF5`)

Standalone, offline-capable **AI4Bharat `IndicF5`** Text-to-Speech microservice for macOS / Apple Silicon (`mps`) with zero-shot `.wav` voice cloning, universal HTTP audio APIs, BizVoice WebSocket PCM streaming, and a self-contained `.pkg` installer workflow.

See [`tts_MAC/README.md`](tts_MAC/README.md) and [`tts_MAC/NEW_DEVICE_CONTEXT.md`](tts_MAC/NEW_DEVICE_CONTEXT.md) for full setup, API, and deployment details.

## Quick API Summary

- **Universal HTTP TTS (any app, script, or `curl`):**
  - `POST /api/tts` or `GET /api/tts` — Returns a playable `.wav` file (`audio/wav`) or raw 24 kHz int16 PCM (`format="pcm"`) directly in the HTTP response.
  - `POST /api/tts/stream` — HTTP chunked audio streaming without WebSockets.
  - `POST /v1/audio/speech` — OpenAI-compatible speech endpoint (`{"input": "...", "voice": "default", "response_format": "wav"}`).
- **Real-time Call Streaming (BizVoice / WebRTC AudioWorklet):**
  - `WS /ws/tts?call_id=...` + `POST /api/speak` / `POST /api/speak_steps` / `POST /api/clearchat`.
- **Installer Build (GitHub Actions):**
  - `.github/workflows/build_tts_mac_pkg.yml` builds `BizVoiceTTS-Mac-arm64.pkg` on `macos-latest` (`arm64`) with offline IndicF5 + Vocos weights bundled.
