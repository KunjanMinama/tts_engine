# BizVoice Mac TTS (`IndicF5`) — New Device Setup & Full Project Context

> Use this document as complete context when continuing development, building the installer, or deploying the service on your new macOS / Apple Silicon device (**96 GB RAM Mac Studio**, endpoint **`https://bizagent.bizrtc.com:5004`**).

---

## 1. Objective & Scope

- **Goal:** Run a standalone, offline **AI4Bharat `IndicF5`** TTS service on port **`5004`** (HTTPS/WSS) for BizVoice AI Agent (`https://bizagent.bizrtc.com:5004`) with custom zero-shot `.wav` voice cloning and fast Apple Silicon (`mps`) inference.
- **Engine Policy:** **IndicF5-only.** Piper ONNX (`PiperProvider`, `piper-tts`, `onnxruntime`, and Piper download links) was intentionally removed.
- **Deployment Target:** Packaged into a self-contained macOS `.pkg` installer (`BizVoiceTTS-Mac-arm64.pkg`) via GitHub Actions (`macos-latest`) or locally on macOS (`arm64`), bundling relocatable Python 3.11 + all dependencies + offline model weights so the Mac Studio needs **zero manual Python or model setup**.

---

## 2. Repository File Plan (`tts_MAC/` & Packaging)

```text
.
├── .gitattributes                              # Enforces LF line endings on .sh/.py/.json/.yml/.plist/pkg scripts
├── .gitignore                                  # Excludes *.safetensors, *.pkg, hf_cache/, dist/, build/, models/, logs/, ssl/
├── .github/workflows/
│   └── build_tts_mac_pkg.yml                   # GitHub Actions (macos-latest arm64) builder -> BizVoiceTTS-Mac-arm64.pkg
└── tts_MAC/
    ├── NEW_DEVICE_CONTEXT.md                   # This complete handoff & architecture context document
    ├── README.md                               # Quick start, Mac Studio notes & tuning guide
    ├── tts_service.py                          # FastAPI + WebSocket port 5004 server (IndicF5-only)
    ├── tts_config.json                         # Live hot-reloaded configuration & performance parameters
    ├── requirements_mac.txt                    # macOS arm64 Python dependencies (incl. git+IndicF5)
    ├── download_models.py                      # Checks local models/ or hf_cache/ first; populates hf_cache if missing
    ├── setup_mac.sh                            # Manual Mac virtualenv setup script (non-.pkg workflow)
    ├── start_mac.sh                            # Launcher used by LaunchAgent/LaunchDaemon or manual run
    ├── providers/
    │   ├── __init__.py                         # Exports TTSRegistry, IndicF5Provider, BaseTTSProvider, helpers
    │   ├── base.py                             # TARGET_SAMPLE_RATE (24000 Hz) + to_target_pcm_int16 + BaseTTSProvider
    │   └── indicf5_provider.py                 # Apple Silicon MPS-tuned IndicF5 provider with RAM ref-audio caching
    ├── models/
    │   └── README.md                           # Optional local extracted weights layout (models/indicf5 + models/vocos)
    ├── voices/
    │   └── README.md                           # Drop <voice>.wav + <voice>.txt here for zero-shot cloning
    └── packaging/
        ├── build_pkg.sh                        # Downloads python-build-standalone, installs deps, smoke-tests, builds .pkg
        ├── preinstall                          # Stops running LaunchAgent/LaunchDaemon cleanly before upgrade
        ├── postinstall                         # Preserves config/voices/ssl on upgrade; sets perms; starts Aqua LaunchAgent
        ├── bizvoice-tts                        # CLI helper installed to /usr/local/bin/bizvoice-tts
        ├── com.bizvoice.tts.plist              # Global Aqua LaunchAgent (/Library/LaunchAgents/) -> enables Metal MPS GPU
        └── com.bizvoice.tts.daemon.plist       # Optional headless root LaunchDaemon (/Library/LaunchDaemons/) -> CPU mode
```

---

## 3. Core Engineering Decisions & Solved Traps

### A. Offline Weight Loading (No Runtime Internet Dependency)
`IndicF5Provider` supports two offline loading mechanisms without touching Hugging Face at runtime:
1. **Direct extracted local model folders (`tts_MAC/models/`):**
   - `models/indicf5/model.safetensors` + `models/indicf5/checkpoints/vocab.txt`
   - `models/vocos/config.yaml` + `models/vocos/pytorch_model.bin`
   - Loaded via `load_vocoder(..., is_local=True)` + `load_model(DiT, dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4), ...)` + `safetensors.torch.load_file`.
2. **Offline Hugging Face cache (`tts_MAC/hf_cache/`):**
   - Contains `hf_cache/hub/models--ai4bharat--IndicF5`, `hf_cache/hub/models--charactr--vocos-mel-24khz`, AND cached dynamic remote code (`hf_cache/modules/transformers_modules/ai4bharat/`).
   - `download_models.py` runs `AutoModel.from_pretrained("ai4bharat/IndicF5", trust_remote_code=True)` once during packaging so `transformers_modules` is cached inside `HF_HOME` alongside the Hub blobs.
   - At runtime, sets `HF_HOME`, `HF_HUB_CACHE`, `HUGGINGFACE_HUB_CACHE`, `HF_HUB_OFFLINE=1`, and `TRANSFORMERS_OFFLINE=1`.
- **Why GitHub Actions downloads during `.pkg` build:** Regular Git commits reject files > 100 MB (IndicF5 `model.safetensors` is ~1.3 GB) without Git LFS. Therefore [download_models.py](download_models.py) checks if local `models/` or `hf_cache/` weights already exist; if missing on a clean GitHub Actions runner, it downloads and embeds them into `BizVoiceTTS-Mac-arm64.pkg` so the target Mac Studio installs 100% offline.

### B. Apple Silicon (`mps`) Compatibility & Speed Fixes (`providers/indicf5_provider.py`)
1. **`torch.compile` Bypass:** Upstream `ai4bharat/IndicF5` `model.py` calls `torch.compile(...)` on both `vocoder` and `ema_model`, and forces `cuda` vs `cpu` (ignoring `mps`). When `indicf5.compile` is `false` (default), `IndicF5Provider` temporarily patches `torch.compile` to a no-op during `AutoModel.from_pretrained(...)`, then moves `ema_model` and `vocoder` explicitly to the resolved device (`mps` / `cuda` / `cpu`).
2. **MPS Stability (`float32` + Fallback Env Vars):**
   - Sets both `PYTORCH_ENABLE_MPS_FALLBACK=1` and `PYTOCH_ENABLE_MPS_FALLBACK=1` (matching upstream `f5_tts` typo) before importing `torch` / `transformers`.
   - Defaults `dtype` to `"float32"` to prevent `float16` metallic artifacts / NaNs in Metal flow-matching and `torch.istft`.
   - Supports `"vocoder_device": "cpu"` if `vocoder.decode` ever needs CPU isolation while keeping `DiT` (`ema_model`) on `mps`.
3. **Zero-`ffmpeg` Reference Preparation + CPU Resampling:**
   - Patches `torchaudio.load` with `soundfile.read`.
   - Converts reference `.wav` clips to a temporary `PCM_16` WAV via `soundfile` before `preprocess_ref_audio_text`, avoiding `ffmpeg` requirements in `pydub` even for 24-bit/float32/stereo WAVs.
   - Resamples reference audio strictly on **CPU** (`torchaudio.functional.resample(..., 24000)`) before moving the tensor to `mps`, avoiding macOS MPS resampling bugs.
   - Caches prepared tensors in RAM keyed by `(wav_path, mtime, transcript)` (`cache_ref_audio: true`).
4. **Thread Safety & Warmup:**
   - Serializes `infer_batch_process` inside `threading.Lock()` under `torch.inference_mode()`.
   - Runs a startup warmup synthesis (`warmup: true`) if a `.wav` voice is present so Metal shaders compile at boot before live phone calls arrive.

### C. macOS `LaunchAgent` vs `LaunchDaemon` (Critical Metal GPU Rule)
- On macOS, a headless system **`LaunchDaemon`** (`/Library/LaunchDaemons/`) runs without WindowServer/Aqua graphics context, causing `torch.backends.mps.is_available()` to return `False` (forcing CPU mode).
- Therefore the `.pkg` installs a global **`LaunchAgent`** (`/Library/LaunchAgents/com.bizvoice.tts.plist` with `LimitLoadToSessionType = Aqua`). Keep the Mac Studio desktop user signed in (enable **System Settings -> Users & Groups -> Automatically log in**) so IndicF5 runs on Apple Silicon Metal GPU (`mps`).
- If the Mac Studio must remain completely headless with no logged-in GUI user, run `sudo bizvoice-tts install-daemon` (switches cleanly to `/Library/LaunchDaemons/com.bizvoice.tts.plist` on CPU).

---

## 4. Configuration & Tuned Parameters (`tts_MAC/tts_config.json`)

```json
{
  "port": 5004,
  "host": "0.0.0.0",
  "public_url": "https://bizagent.bizrtc.com:5004",
  "auto_bot_enabled": true,
  "default_provider": "indicf5",
  "indicf5": {
    "repo_id": "ai4bharat/IndicF5",
    "local_models_dir": "models",
    "hf_cache_dir": "hf_cache",
    "voices_dir": "voices",
    "default_voice": "default",
    "default_ref_audio": "voices/default.wav",
    "default_ref_text": "",
    "device": "auto",
    "vocoder_device": "auto",
    "dtype": "float32",
    "compile": false,
    "nfe_step": 12,
    "cfg_strength": 2.0,
    "sway_sampling_coef": -1.0,
    "speed": 1.05,
    "target_rms": 0.1,
    "cross_fade_duration": 0.12,
    "chunk_max_chars": 160,
    "cache_ref_audio": true,
    "warmup": true,
    "offline_only": true,
    "cpu_threads": 8,
    "clear_mps_cache": false,
    "voices": {}
  },
  "defaults": {
    "lang": "hi",
    "speed": 1.05,
    "indicf5_voice": "default",
    "fallback_text": "One moment please, I am checking that for you.",
    "fallback_delay_ms": 3000
  },
  "extensions": {
    "5105": {
      "provider": "indicf5",
      "voice": "default",
      "lang": "hi",
      "speed": 1.05,
      "nfe_step": 12
    }
  }
}
```

### Parameter Tuning Guide
- `nfe_step` (`12`): Flow-matching ODE steps. `10–12` gives fast live-call latency (~2.5x faster than upstream `32`); raise to `16–24` for maximum quality.
- `sway_sampling_coef` (`-1.0`): Time-step skew preserving speech clarity at lower `nfe_step`.
- `cfg_strength` (`2.0`): Voice-cloning adherence vs naturalness.
- `dtype` (`"float32"`): Best stability on MPS; 96 GB unified memory handles `IndicF5` easily.
- `chunk_max_chars` (`160`) & `cross_fade_duration` (`0.12`): Controls sentence chunking and seam blending.
- `clear_mps_cache` (`false`): Keeps Metal allocations warm across calls; set `true` only if diagnosing memory pressure.
- Editing `tts_config.json` or adding `.wav` + `.txt` files takes effect automatically without restarting (`POST /api/reload` can also force an immediate refresh).

---

## 5. Custom `.wav` Voice Cloning Setup (`voices/`)

1. Place a clean 5–12 second `<voice_name>.wav` and matching UTF-8 transcript `<voice_name>.txt` inside `voices/` (on installed Mac: `/Library/Application Support/BizVoiceTTS/voices/`).
   - Or omit `.txt` and map it under `"indicf5.voices.<voice_name>"` (`{"ref_audio": "...", "ref_text": "..."}`) in `tts_config.json`.
2. Voice lookup order in `IndicF5Provider._resolve_reference`:
   1. Explicit request/extension `ref_audio` (+ `ref_text` / `.txt` sidecar)
   2. Explicit request/extension/default `voice` matching `<voice>.wav`
   3. Language prefix match (`hi_*.wav` for `lang="hi"`, `en_*.wav` for `lang="en"`)
   4. `indicf5.default_voice` / `indicf5.default_ref_audio`
   5. First valid `<name>.wav` + transcript pair in `voices/`

---

## 6. HTTP & WebSocket API Contract (`tts_service.py`)

### A. Universal Product-Independent Audio Endpoints (Any Client)
- `POST /api/tts` & `GET /api/tts` — Direct synthesis returning `audio/wav` (24 kHz 16-bit mono RIFF WAV) or raw PCM (`format="pcm"`). Supports `voice`, `lang`, `speed`, `ref_audio`, `ref_audio_base64`, `ref_text`, `nfe_step`, `cfg_strength`.
- `POST /api/tts/stream` — HTTP `StreamingResponse` yielding sentence-by-sentence WAV/PCM chunks without requiring a WebSocket.
- `POST /v1/audio/speech` — OpenAI-compatible payload (`{"input": "...", "voice": "default", "response_format": "wav"}`).
- Optional `TTS_API_KEY` env var / `api_key` in `tts_config.json` protects these direct endpoints via `Authorization: Bearer` or `X-API-Key` when set.

### B. Real-Time Call Streaming Endpoints (BizVoice / WebRTC AudioWorklet)
Streams **24 kHz 16-bit mono signed PCM** (`CHUNK_BYTES = 1920`, 40 ms frames) matching existing BizVoice client (`bizaiagent.js`) expectations:
- `GET /` — Running banner & active session count
- `GET /health` — Sample rate (`24000`), `indicf5_device`, `indicf5_source`, `voices_dir`, loaded voices
- `GET /api/voices` — Rescans `voices/` and lists prepared voice IDs
- `GET /api/config` & `POST /api/reload` — View or force reload `tts_config.json` & `voices/`
- `GET /api/getautobot?extension=...` — Returns `{"is_autobot": bool, "extension": ...}`
- `GET /api/fallback?extension=...` — Returns `{"fallback_text": ..., "fallback_delay_ms": ...}` (preserves explicit `""`)
- `POST /api/clearchat` — Cancels in-flight turn (`cancel_event` + increments `turn_id`), clears `ivr_locked_until`, sends `{"type": "flush"}`
- `POST /api/cache_extension` — Pre-synthesizes `"greeting"` / `"fallback"` PCM into `pcm_cache/`
- `POST /api/speak` — Synthesizes single reply / cached key (`ref_audio`, `ref_text`, `nfe_step`, `cfg_strength` overrides supported)
- `POST /api/speak_steps` — Multi-step IVR/reply queue (`text` or `reply_text`, `pause_after_ms`, `emit_silence`, `ivr_locked_until` lock)
- `WS /ws/tts?call_id=...&extension=...` — Binary PCM audio stream per call session

---

## 7. Building & Installing on the New Device

### Option A — Build `.pkg` via GitHub Actions (Recommended)
1. Push repository to GitHub (LF line endings protected via `.gitattributes`).
2. Optional repository secrets under **Settings -> Secrets and variables -> Actions**:
   - `SSL_CERT_PEM` and `SSL_KEY_PEM` (contents of `cert.pem` & `key.pem` for `*.bizrtc.com` / `bizagent.bizrtc.com`)
   - `HF_TOKEN` (optional if Hugging Face rate-limits downloads)
3. Run **Actions -> Build BizVoice Mac TTS (.pkg)** (`.github/workflows/build_tts_mac_pkg.yml`):
   - Installs relocatable `python-build-standalone` (`cpython-3.11.*-aarch64-apple-darwin-install_only.tar.gz` verified by `SHA256SUMS`)
   - Installs `tts_MAC/requirements_mac.txt` (includes `numpy==1.26.4`, `transformers==4.49.0`, `git+https://github.com/ai4bharat/IndicF5.git`)
   - Stages offline `hf_cache/` (`ai4bharat/IndicF5` + `charactr/vocos-mel-24khz` + cached `transformers_modules`)
   - Runs an offline (`HF_HUB_OFFLINE=1`) IndicF5 load & synthesis smoke test on CI
   - Uploads `BizVoiceTTS-Mac-arm64.pkg` + `.sha256`
4. Copy `BizVoiceTTS-Mac-arm64.pkg` to the Mac Studio and install:
   ```bash
   sudo installer -pkg BizVoiceTTS-Mac-arm64.pkg -target /
   ```

### Option B — Local Mac Build / Pre-Staged Models (No Internet on CI)
If migrating from the existing Windows dev machine:
- Cached weights on Windows currently live under:
  - `C:\Users\nsnha\.cache\huggingface\hub\models--ai4bharat--IndicF5`
  - `C:\Users\nsnha\.cache\huggingface\hub\models--charactr--vocos-mel-24khz`
- Copy either those `models--*` folders into `tts_MAC/hf_cache/hub/` OR their snapshot contents into `tts_MAC/models/indicf5/` + `tts_MAC/models/vocos/`, then on a Mac run:
  ```bash
  chmod +x tts_MAC/packaging/build_pkg.sh
  ./tts_MAC/packaging/build_pkg.sh
  ```
  (Or run `./tts_MAC/setup_mac.sh && ./tts_MAC/start_mac.sh` to run directly inside a local Mac `venv/` without `.pkg`.)

### Installed Layout & Management on Mac Studio
- **Runtime Root:** `/Library/Application Support/BizVoiceTTS/`
  - Editable live config: `/Library/Application Support/BizVoiceTTS/tts_config.json` *(preserved on `.pkg` upgrade)*
  - Custom voice clips: `/Library/Application Support/BizVoiceTTS/voices/` *(preserved on `.pkg` upgrade)*
  - SSL cert & private key: `/Library/Application Support/BizVoiceTTS/ssl/{cert.pem,key.pem}` *(preserved on `.pkg` upgrade)*
  - Service logs: `/Library/Application Support/BizVoiceTTS/logs/`
- **CLI Commands:**
  ```bash
  bizvoice-tts status          # Check LaunchAgent state + curl /health
  bizvoice-tts start|stop|restart
  bizvoice-tts reload          # POST /api/reload after editing tts_config.json or voices/
  bizvoice-tts logs            # Tail stdout + stderr logs
  bizvoice-tts install-daemon  # Switch to headless LaunchDaemon (CPU) if GUI login is disabled
  ```

---

## 8. Current Verification Status (Handoff Note)

- All source files, configs, packaging scripts, and GitHub Actions workflow under `tts_MAC/` and `.github/workflows/build_tts_mac_pkg.yml` were authored and inspected on Windows.
- Because `pkgbuild`/`productbuild` and Apple Silicon Metal (`mps`) require macOS `arm64`, the actual `.pkg` build and offline smoke test still need to run on GitHub Actions (`macos-latest`) or directly on the Mac Studio, followed by placing `ssl/cert.pem` + `ssl/key.pem` (if not injected via GitHub secrets) and custom `<name>.wav` + `<name>.txt` voices on the target Mac.
