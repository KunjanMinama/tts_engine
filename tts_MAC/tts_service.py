"""Port 5004 macOS Apple Silicon TTS Server (AI4Bharat IndicF5 only)."""

import asyncio
import base64
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import io
import json
import os
import re
import struct
import sys
import tempfile
import threading
import time
from typing import Any
import wave

# Configure Apple Silicon MPS fallback before any ML backend is imported
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("PYTOCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field
import uvicorn

from providers import (
    IndicF5Provider,
    TARGET_SAMPLE_RATE,
    TTSRegistry,
)

APP_DIR = os.path.dirname(os.path.abspath(__file__))
RUNTIME_DIR = os.path.abspath(os.getenv("BIZVOICE_TTS_HOME") or APP_DIR)


def _resolve_path(raw: str | None, default_rel: str) -> str:
    candidate = str(raw or "").strip() or default_rel
    if os.path.isabs(candidate):
        return candidate
    runtime_candidate = os.path.join(RUNTIME_DIR, candidate)
    if os.path.exists(runtime_candidate):
        return runtime_candidate
    app_candidate = os.path.join(APP_DIR, candidate)
    if os.path.exists(app_candidate):
        return app_candidate
    return runtime_candidate


CONFIG_PATH = os.getenv("TTS_CONFIG_PATH") or os.path.join(RUNTIME_DIR, "tts_config.json")
if not os.path.exists(CONFIG_PATH):
    fallback_cfg = os.path.join(APP_DIR, "tts_config.json")
    if os.path.exists(fallback_cfg):
        CONFIG_PATH = fallback_cfg


def load_tts_config() -> dict:
    """Load runtime configuration from tts_config.json if available."""
    if not os.path.exists(CONFIG_PATH):
        return {}
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as fp:
            return json.load(fp)
    except Exception as err:
        print(f"[Config Warning] Failed to read {CONFIG_PATH}: {err}")
        return {}


_boot_cfg = load_tts_config()
_indic_boot = _boot_cfg.get("indicf5", {}) if isinstance(_boot_cfg.get("indicf5"), dict) else {}

HOST = str(os.getenv("TTS_HOST") or _boot_cfg.get("host") or "0.0.0.0")
PORT = int(os.getenv("TTS_PORT", str(_boot_cfg.get("port", 5004))))
AUTO_BOT_ENABLED = bool(_boot_cfg.get("auto_bot_enabled", True))
CHUNK_BYTES = 1920  # 40ms @ 24kHz mono 16-bit PCM

LOCAL_MODELS_DIR = os.getenv("BIZVOICE_MODELS_DIR") or _resolve_path(
    _indic_boot.get("local_models_dir"), "models"
)
VOICES_DIR = os.getenv("VOICES_DIR") or _resolve_path(_indic_boot.get("voices_dir"), "voices")
HF_CACHE_DIR = os.getenv("HF_CACHE_DIR") or _resolve_path(_indic_boot.get("hf_cache_dir"), "hf_cache")
CACHE_DIR = os.getenv("PCM_CACHE_DIR") or os.path.join(RUNTIME_DIR, "pcm_cache")


class SpeakRequest(BaseModel):
    """Payload for single-utterance synthesis or cached greeting/fallback playback."""

    text: str = ""
    call_id: str = "default"
    extension: str | None = None
    lang: str = "hi"
    provider: str | None = None
    voice: str | None = None
    speed: float | None = None
    ref_audio: str | None = None
    ref_text: str | None = None
    nfe_step: int | None = None
    cfg_strength: float | None = None
    cache_key: str | None = None
    interrupt: bool = True


class IvrStep(BaseModel):
    """Single IVR announcement, prompt, or dynamic reply step sent to /api/speak_steps."""

    step: int = 1
    type: str = "announcement"
    text: str = ""
    reply_text: str | None = None
    pause_after_ms: int = 0

    @property
    def spoken_text(self) -> str:
        """Return text or reply_text cleanly."""
        return (self.text or self.reply_text or "").strip()


class SpeakStepsRequest(BaseModel):
    """Payload for ordered multi-step playback with interruption lock."""

    call_id: str = "default"
    extension: str | None = None
    lang: str = "hi"
    provider: str | None = None
    voice: str | None = None
    speed: float | None = None
    ref_audio: str | None = None
    ref_text: str | None = None
    nfe_step: int | None = None
    cfg_strength: float | None = None
    steps: list[IvrStep] = Field(default_factory=list)
    interrupt: bool = True
    emit_silence: bool = True


class CacheExtensionRequest(BaseModel):
    """Payload to pre-synthesize and cache extension greeting/fallback PCM on disk."""

    extension: str
    greeting_text: str | None = None
    fallback_text: str | None = None
    lang: str = "hi"
    provider: str | None = None
    voice: str | None = None
    speed: float | None = None
    ref_audio: str | None = None
    ref_text: str | None = None


class ClearChatRequest(BaseModel):
    """Payload to cancel active speech synthesis and flush AudioWorklet buffers."""

    call_id: str = "default"
    extension: str | None = None
    lang: str | None = None


class DirectTTSRequest(BaseModel):
    """Product-independent payload for direct HTTP audio synthesis (WAV or PCM)."""

    text: str = ""
    lang: str = "hi"
    voice: str | None = None
    speed: float | None = None
    extension: str | None = None
    ref_audio: str | None = None
    ref_audio_base64: str | None = None
    ref_text: str | None = None
    nfe_step: int | None = None
    cfg_strength: float | None = None
    format: str = "wav"


class OpenAISpeechRequest(BaseModel):
    """OpenAI-compatible /v1/audio/speech payload for standard TTS clients."""

    model: str = "indicf5"
    input: str = ""
    voice: str = "default"
    speed: float | None = None
    lang: str = "hi"
    response_format: str = "wav"
    ref_audio: str | None = None
    ref_audio_base64: str | None = None
    ref_text: str | None = None
    nfe_step: int | None = None
    cfg_strength: float | None = None


@dataclass
class CallSession:
    """Per-call runtime state isolating WebSockets, turn IDs, and IVR lock."""

    call_id: str
    extension: str | None = None
    clients: set[WebSocket] = field(default_factory=set)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    turn_id: int = 0
    tts_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    ivr_locked_until: float = 0.0


def get_ext_cfg(cfg: dict, extension: str | None) -> dict:
    """Look up extension config by exact key or base prefix (e.g. 85105-gaza -> 85105)."""
    if not extension:
        return {}
    ext_map = cfg.get("extensions", {})
    if not isinstance(ext_map, dict):
        return {}
    ext_str = str(extension).strip()
    if ext_str in ext_map:
        return ext_map[ext_str]
    base_ext = ext_str.split("-", 1)[0]
    val = ext_map.get(base_ext, {})
    return val if isinstance(val, dict) else {}


class ServerState:
    """Holds the IndicF5 provider, active WebSocket sessions, PCM cache, and live config."""

    def __init__(self) -> None:
        self.registry = TTSRegistry()
        self.sessions: dict[str, CallSession] = {}
        self.pcm_cache: dict[tuple[str, str], bytes] = {}
        self.config: dict = _boot_cfg
        self.config_mtime: float = (
            os.path.getmtime(CONFIG_PATH) if os.path.exists(CONFIG_PATH) else 0.0
        )

    def refresh_config_if_changed(self, force: bool = False) -> dict:
        """Hot-reload tts_config.json without restarting the service when modified."""
        if os.path.exists(CONFIG_PATH):
            mtime = os.path.getmtime(CONFIG_PATH)
            if force or mtime != self.config_mtime:
                self.config = load_tts_config()
                self.config_mtime = mtime
                self.pcm_cache.clear()
                self.registry.update_from_config(self.config)
                print(f"[Config] Reloaded {CONFIG_PATH}")
        return self.config

    def get_session(self, call_id: str | None, extension: str | None = None) -> CallSession:
        key = (call_id or "default").strip() or "default"
        session = self.sessions.get(key)
        if session is None:
            session = CallSession(call_id=key, extension=extension)
            self.sessions[key] = session
        elif extension and not session.extension:
            session.extension = extension
        return session

    def cleanup_if_empty(self, call_id: str) -> None:
        session = self.sessions.get(call_id)
        if session and not session.clients and call_id != "default":
            self.sessions.pop(call_id, None)


state = ServerState()


def _install_win_reset_filter() -> None:
    if sys.platform != "win32":
        return
    loop = asyncio.get_running_loop()
    default_handler = loop.get_exception_handler()

    def _ignore_win_reset(active_loop, context):
        exc = context.get("exception")
        if isinstance(exc, ConnectionResetError) and getattr(exc, "winerror", None) == 10054:
            return
        if default_handler is not None:
            default_handler(active_loop, context)
        else:
            active_loop.default_exception_handler(context)

    loop.set_exception_handler(_ignore_win_reset)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load AI4Bharat IndicF5 on startup and initialize voices and PCM cache."""
    _install_win_reset_filter()
    os.makedirs(CACHE_DIR, exist_ok=True)
    os.makedirs(VOICES_DIR, exist_ok=True)

    cfg = state.config
    indic_cfg = cfg.get("indicf5", {}) if isinstance(cfg.get("indicf5"), dict) else {}

    state.registry.register(
        IndicF5Provider(
            voices_dir=VOICES_DIR,
            local_models_dir=LOCAL_MODELS_DIR,
            hf_cache_dir=HF_CACHE_DIR,
            repo_id=str(indic_cfg.get("repo_id", "ai4bharat/IndicF5")),
            default_voice=indic_cfg.get("default_voice"),
            default_ref_audio=indic_cfg.get("default_ref_audio"),
            default_ref_text=indic_cfg.get("default_ref_text"),
            voices_map=indic_cfg.get("voices") if isinstance(indic_cfg.get("voices"), dict) else None,
            nfe_step=int(indic_cfg.get("nfe_step", 12)),
            cfg_strength=float(indic_cfg.get("cfg_strength", 2.0)),
            sway_sampling_coef=float(indic_cfg.get("sway_sampling_coef", -1.0)),
            speed=float(indic_cfg.get("speed", 1.05)),
            target_rms=float(indic_cfg.get("target_rms", 0.1)),
            cross_fade_duration=float(indic_cfg.get("cross_fade_duration", 0.12)),
            chunk_max_chars=int(indic_cfg.get("chunk_max_chars", 160)),
            device=str(indic_cfg.get("device", "auto")),
            vocoder_device=str(indic_cfg.get("vocoder_device", "auto")),
            dtype=str(indic_cfg.get("dtype", "float32")),
            compile_model=bool(indic_cfg.get("compile", False)),
            cache_ref_audio=bool(indic_cfg.get("cache_ref_audio", True)),
            warmup=bool(indic_cfg.get("warmup", True)),
            offline_only=bool(indic_cfg.get("offline_only", True)),
            cpu_threads=int(indic_cfg.get("cpu_threads", 8)),
            clear_mps_cache=bool(indic_cfg.get("clear_mps_cache", False)),
            transliterate_english=bool(indic_cfg.get("transliterate_english", True)),
            phonetic_map=indic_cfg.get("phonetic_map") if isinstance(indic_cfg.get("phonetic_map"), dict) else None,
        )
    )

    if not state.registry.providers:
        print("[TTS Warning] IndicF5 did not load! Check models/ or hf_cache/ and packages.")
    else:
        print(
            f"IndicF5 TTS server ready on port {PORT} | providers={list(state.registry.providers.keys())}"
        )

    yield
    state.sessions.clear()


app = FastAPI(title=f"BizVoice Mac IndicF5 Server (Port {PORT})", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    allow_private_network=True,
)


def clean_for_speech(text: str) -> str:
    """Remove markdown punctuation and redundant whitespace before synthesis."""
    cleaned = re.sub(r"[*_`#>]+", " ", text)
    return re.sub(r"\s+", " ", cleaned).strip()


def split_sentences(text: str) -> list[str]:
    """Split replies into sentence chunks to keep time-to-first-audio low."""
    parts = re.split(r"(?<=[.!?।])\s+|\n+", text)
    return [p.strip() for p in parts if p.strip()]


def make_silence_pcm(pause_ms: int) -> bytes:
    """Create 24kHz 16-bit mono silence for inter-step pauses."""
    if pause_ms <= 0:
        return b""
    num_samples = int(TARGET_SAMPLE_RATE * (pause_ms / 1000.0))
    return b"\x00" * (num_samples * 2)


async def send_flush(session: CallSession, turn_id: int | None = None) -> None:
    """Send flush command to connected browser AudioWorklet clients for this call."""
    payload: dict[str, object] = {"type": "flush"}
    if turn_id is not None:
        payload["turn_id"] = turn_id
    msg = json.dumps(payload)
    for ws in list(session.clients):
        try:
            await ws.send_text(msg)
        except Exception:
            session.clients.discard(ws)


async def stream_pcm_to_session(session: CallSession, pcm_bytes: bytes, my_turn: int) -> None:
    """Stream 24kHz int16 mono PCM audio frames to WebSockets subscribed to call_id."""
    if not session.clients:
        print(f"[TTS Warning] No /ws/tts client connected for call_id={session.call_id}")
        return

    for offset in range(0, len(pcm_bytes), CHUNK_BYTES):
        if session.cancel_event.is_set() or session.turn_id != my_turn:
            break

        chunk = pcm_bytes[offset : offset + CHUNK_BYTES]
        stale: list[WebSocket] = []
        for ws in list(session.clients):
            try:
                await ws.send_bytes(chunk)
            except Exception:
                stale.append(ws)

        for ws in stale:
            session.clients.discard(ws)

        await asyncio.sleep(0.005)


@dataclass
class ResolvedTTSSettings:
    """Effective IndicF5 synthesis settings resolved from request -> extension -> defaults."""

    provider: str
    voice: str | None
    speed: float
    ref_audio: str | None
    ref_text: str | None
    options: dict[str, Any]


def resolve_tts_settings(
    text: str,
    extension: str | None,
    req_voice: str | None,
    req_speed: float | None,
    req_ref_audio: str | None = None,
    req_ref_text: str | None = None,
    req_nfe_step: int | None = None,
    req_cfg_strength: float | None = None,
) -> ResolvedTTSSettings:
    """Resolve voice, reference clip, speed, and IndicF5 inference tuning parameters."""
    cfg = state.refresh_config_if_changed()
    defaults = cfg.get("defaults", {}) if isinstance(cfg.get("defaults"), dict) else {}
    indic_cfg = cfg.get("indicf5", {}) if isinstance(cfg.get("indicf5"), dict) else {}
    ext_cfg = get_ext_cfg(cfg, extension)

    ref_audio = req_ref_audio or ext_cfg.get("ref_audio")
    ref_text = req_ref_text or ext_cfg.get("ref_text")

    voice = (
        req_voice
        or ext_cfg.get("voice")
        or defaults.get("indicf5_voice")
        or indic_cfg.get("default_voice")
    )
    default_speed = ext_cfg.get("speed", indic_cfg.get("speed", defaults.get("speed", 1.05)))
    speed = float(req_speed if req_speed is not None else default_speed)

    options: dict[str, Any] = {
        "nfe_step": req_nfe_step or ext_cfg.get("nfe_step") or indic_cfg.get("nfe_step", 12),
        "cfg_strength": (
            req_cfg_strength
            if req_cfg_strength is not None
            else ext_cfg.get("cfg_strength", indic_cfg.get("cfg_strength", 2.0))
        ),
        "sway_sampling_coef": ext_cfg.get(
            "sway_sampling_coef", indic_cfg.get("sway_sampling_coef", -1.0)
        ),
        "target_rms": ext_cfg.get("target_rms", indic_cfg.get("target_rms", 0.1)),
        "cross_fade_duration": ext_cfg.get(
            "cross_fade_duration", indic_cfg.get("cross_fade_duration", 0.12)
        ),
        "chunk_max_chars": ext_cfg.get(
            "chunk_max_chars", indic_cfg.get("chunk_max_chars", 160)
        ),
    }

    return ResolvedTTSSettings(
        provider="indicf5",
        voice=voice,
        speed=speed,
        ref_audio=ref_audio,
        ref_text=ref_text,
        options=options,
    )


async def stream_text_for_session(
    session: CallSession,
    text: str,
    my_turn: int,
    lang: str,
    voice: str | None,
    speed: float | None,
    ref_audio: str | None = None,
    ref_text: str | None = None,
    nfe_step: int | None = None,
    cfg_strength: float | None = None,
    interrupt: bool = True,
) -> dict:
    """Synthesize text sentence-by-sentence via IndicF5 and stream PCM to call_id."""
    sentences = split_sentences(clean_for_speech(text))
    if not sentences:
        return {"status": "empty"}

    resolved = resolve_tts_settings(
        text=text,
        extension=session.extension,
        req_voice=voice,
        req_speed=speed,
        req_ref_audio=ref_audio,
        req_ref_text=ref_text,
        req_nfe_step=nfe_step,
        req_cfg_strength=cfg_strength,
    )
    provider = state.registry.get(resolved.provider)
    print(
        f"[speak] call_id={session.call_id} ext={session.extension} provider=indicf5 "
        f"voice={resolved.voice} speed={resolved.speed}"
    )

    async with session.tts_lock:
        if session.turn_id != my_turn:
            return {"status": "superseded"}
        session.cancel_event.clear()
        t0 = time.time()

        if interrupt:
            await send_flush(session, turn_id=my_turn)
            await stream_pcm_to_session(session, make_silence_pcm(120), my_turn)

        for sentence in sentences:
            if session.cancel_event.is_set() or session.turn_id != my_turn:
                break
            pcm_bytes = await asyncio.to_thread(
                provider.synthesize_pcm,
                sentence,
                lang,
                resolved.voice,
                resolved.speed,
                resolved.ref_audio,
                resolved.ref_text,
                **resolved.options,
            )
            if session.cancel_event.is_set() or session.turn_id != my_turn:
                break
            await stream_pcm_to_session(session, pcm_bytes, my_turn)

        return {
            "status": "ok",
            "call_id": session.call_id,
            "provider": provider.name,
            "voice": resolved.voice,
            "sentences": len(sentences),
            "tts_sec": round(time.time() - t0, 2),
        }


def _load_cached_pcm(extension: str, cache_key: str) -> bytes | None:
    key = (extension, cache_key)
    if key in state.pcm_cache:
        return state.pcm_cache[key]
    disk_path = os.path.join(CACHE_DIR, f"{extension}_{cache_key}.pcm")
    if os.path.exists(disk_path):
        with open(disk_path, "rb") as fp:
            pcm = fp.read()
        state.pcm_cache[key] = pcm
        return pcm
    return None


@app.get("/")
async def root():
    """Confirm BizVoice Mac IndicF5 service status."""
    return {
        "status": "running",
        "message": "BizVoiceAI Mac IndicF5 Agent is Running",
        "port": PORT,
        "default_provider": state.registry.default_provider,
        "providers": state.registry.list_all_voices(),
        "active_calls": len(state.sessions),
    }


@app.get("/health")
async def health():
    """Health telemetry reporting Apple Silicon device, model source, and loaded voices."""
    indic = state.registry.providers.get("indicf5")
    return {
        "status": "ok",
        "port": PORT,
        "sample_rate": TARGET_SAMPLE_RATE,
        "default_provider": state.registry.default_provider,
        "indicf5_device": getattr(indic, "device", None) if indic else None,
        "indicf5_source": getattr(indic, "load_source", None) if indic else None,
        "voices_dir": VOICES_DIR,
        "providers": state.registry.list_all_voices(),
        "active_calls": {cid: len(s.clients) for cid, s in state.sessions.items()},
    }


@app.get("/api/voices")
async def get_voices():
    """List prepared IndicF5 (<name>.wav) voices, rescanning voices/ first."""
    state.refresh_config_if_changed()
    indic = state.registry.providers.get("indicf5")
    if indic and hasattr(indic, "refresh_voices"):
        indic.refresh_voices()
    return {
        "default_provider": state.registry.default_provider,
        "voices_dir": VOICES_DIR,
        "providers": state.registry.list_all_voices(),
    }


@app.get("/api/config")
async def get_config():
    """Return active tts_config.json settings (auto-reloading if modified on disk)."""
    return state.refresh_config_if_changed()


@app.post("/api/reload")
async def reload_config():
    """Force reload of tts_config.json and voices/ directory without restarting."""
    cfg = state.refresh_config_if_changed(force=True)
    return {
        "status": "reloaded",
        "default_provider": state.registry.default_provider,
        "providers": state.registry.list_all_voices(),
        "config_path": CONFIG_PATH,
        "port": cfg.get("port", PORT),
    }


@app.get("/api/getautobot")
async def get_autobot(extension: str | None = None):
    """Return AutoBot flag globally or overridden per extension."""
    cfg = state.refresh_config_if_changed()
    ext_cfg = get_ext_cfg(cfg, extension)
    enabled = bool(ext_cfg.get("auto_bot_enabled", cfg.get("auto_bot_enabled", AUTO_BOT_ENABLED)))
    return {"is_autobot": enabled, "extension": extension}


@app.get("/api/fallback")
async def get_fallback(extension: str | None = None):
    """Return fallback filler text and delay (preserving explicit empty string '')."""
    cfg = state.refresh_config_if_changed()
    defaults = cfg.get("defaults", {}) if isinstance(cfg.get("defaults"), dict) else {}
    ext_cfg = get_ext_cfg(cfg, extension)

    if "fallback_text" in ext_cfg and ext_cfg["fallback_text"] is not None:
        text = str(ext_cfg["fallback_text"])
    elif "fallback_text" in defaults and defaults["fallback_text"] is not None:
        text = str(defaults["fallback_text"])
    else:
        text = "One moment please, I am checking that for you."

    delay_ms = int(ext_cfg.get("fallback_delay_ms", defaults.get("fallback_delay_ms", 3000)))
    return {"fallback_text": text, "fallback_delay_ms": delay_ms, "extension": extension}


@app.post("/api/clearchat")
async def clear_chat(req: ClearChatRequest):
    """Cancel in-flight speech for call_id and clear browser AudioWorklet queues."""
    session = state.get_session(req.call_id, req.extension)
    session.turn_id += 1
    session.ivr_locked_until = 0.0
    session.cancel_event.set()
    await send_flush(session)
    return {"status": "cleared", "call_id": session.call_id}


@app.post("/api/cache_extension")
async def cache_extension(req: CacheExtensionRequest):
    """Pre-synthesize greeting/fallback PCM for an extension to achieve <20ms playback."""
    resolved = resolve_tts_settings(
        text=req.greeting_text or req.fallback_text or "",
        extension=req.extension,
        req_voice=req.voice,
        req_speed=req.speed,
        req_ref_audio=req.ref_audio,
        req_ref_text=req.ref_text,
    )
    provider = state.registry.get(resolved.provider)
    cached_keys: list[str] = []

    for key, text in (("greeting", req.greeting_text), ("fallback", req.fallback_text)):
        if not text or not text.strip():
            continue
        clean = clean_for_speech(text)
        pcm = await asyncio.to_thread(
            provider.synthesize_pcm,
            clean,
            req.lang,
            resolved.voice,
            resolved.speed,
            resolved.ref_audio,
            resolved.ref_text,
            **resolved.options,
        )
        state.pcm_cache[(req.extension, key)] = pcm
        disk_path = os.path.join(CACHE_DIR, f"{req.extension}_{key}.pcm")
        with open(disk_path, "wb") as fp:
            fp.write(pcm)
        cached_keys.append(key)

    return {"status": "cached", "extension": req.extension, "keys": cached_keys, "provider": provider.name}


@app.post("/api/speak")
async def speak_direct(req: SpeakRequest):
    """Synthesize and stream text (or cached greeting/fallback) to the call's WebSocket."""
    session = state.get_session(req.call_id, req.extension)
    if not session.clients:
        return {"status": "no_client", "call_id": session.call_id}

    now = time.monotonic()
    if now < session.ivr_locked_until:
        remaining_ms = int((session.ivr_locked_until - now) * 1000)
        return {"status": "ivr_locked", "call_id": session.call_id, "remaining_ms": remaining_ms}

    session.turn_id += 1
    if req.interrupt:
        session.cancel_event.set()
    my_turn = session.turn_id

    if req.extension and req.cache_key:
        cached_pcm = _load_cached_pcm(req.extension, req.cache_key)
        if cached_pcm:
            async with session.tts_lock:
                if session.turn_id != my_turn:
                    return {"status": "superseded"}
                session.cancel_event.clear()
                if req.interrupt:
                    await send_flush(session, turn_id=my_turn)
                    await stream_pcm_to_session(session, make_silence_pcm(120), my_turn)
                await stream_pcm_to_session(session, cached_pcm, my_turn)
            return {"status": "ok", "call_id": session.call_id, "cached": req.cache_key}

    if not req.text.strip():
        return {"status": "empty"}

    result = await stream_text_for_session(
        session=session,
        text=req.text,
        my_turn=my_turn,
        lang=req.lang,
        voice=req.voice,
        speed=req.speed,
        ref_audio=req.ref_audio,
        ref_text=req.ref_text,
        nfe_step=req.nfe_step,
        cfg_strength=req.cfg_strength,
        interrupt=req.interrupt,
    )
    return {"text": req.text, **result}


@app.post("/api/speak_steps")
async def speak_steps(req: SpeakStepsRequest):
    """Speak ordered IVR/reply steps with pause_after_ms timing and interruption lock."""
    session = state.get_session(req.call_id, req.extension)
    if not session.clients:
        return {"status": "no_client", "total_audio_ms": 0, "remaining_audio_ms": 0}

    sorted_steps = sorted(req.steps, key=lambda s: s.step)
    if not any(clean_for_speech(s.spoken_text) for s in sorted_steps):
        return {"status": "empty", "total_audio_ms": 0, "remaining_audio_ms": 0}

    session.turn_id += 1
    if req.interrupt:
        session.cancel_event.set()
    my_turn = session.turn_id
    session.ivr_locked_until = time.monotonic() + 120.0

    first_text = next((s.spoken_text for s in sorted_steps if s.spoken_text), "")
    resolved = resolve_tts_settings(
        text=first_text,
        extension=session.extension,
        req_voice=req.voice,
        req_speed=req.speed,
        req_ref_audio=req.ref_audio,
        req_ref_text=req.ref_text,
        req_nfe_step=req.nfe_step,
        req_cfg_strength=req.cfg_strength,
    )
    provider = state.registry.get(resolved.provider)
    print(
        f"[speak_steps] call_id={session.call_id} ext={session.extension} "
        f"provider=indicf5 voice={resolved.voice} speed={resolved.speed}"
    )

    bytes_per_ms = (TARGET_SAMPLE_RATE * 2) / 1000.0
    total_pcm_bytes = 0
    total_pause_ms = 0
    playback_start: float | None = None

    async with session.tts_lock:
        if session.turn_id != my_turn:
            session.ivr_locked_until = 0.0
            return {"status": "superseded", "total_audio_ms": 0, "remaining_audio_ms": 0}
        session.cancel_event.clear()
        if req.interrupt:
            await send_flush(session, turn_id=my_turn)
            await stream_pcm_to_session(session, make_silence_pcm(120), my_turn)
        t0 = time.time()

        try:
            for step in sorted_steps:
                if session.cancel_event.is_set() or session.turn_id != my_turn:
                    break
                sentences = split_sentences(clean_for_speech(step.spoken_text))
                for sentence in sentences:
                    if session.cancel_event.is_set() or session.turn_id != my_turn:
                        break
                    pcm_bytes = await asyncio.to_thread(
                        provider.synthesize_pcm,
                        sentence,
                        req.lang,
                        resolved.voice,
                        resolved.speed,
                        resolved.ref_audio,
                        resolved.ref_text,
                        **resolved.options,
                    )
                    if session.cancel_event.is_set() or session.turn_id != my_turn:
                        break
                    if playback_start is None and pcm_bytes:
                        playback_start = time.monotonic()
                    total_pcm_bytes += len(pcm_bytes)
                    await stream_pcm_to_session(session, pcm_bytes, my_turn)

                if step.pause_after_ms > 0 and not session.cancel_event.is_set() and session.turn_id == my_turn:
                    if req.emit_silence:
                        silence_pcm = make_silence_pcm(step.pause_after_ms)
                        if playback_start is None and silence_pcm:
                            playback_start = time.monotonic()
                        total_pcm_bytes += len(silence_pcm)
                        await stream_pcm_to_session(session, silence_pcm, my_turn)
                    else:
                        total_pause_ms += step.pause_after_ms
        finally:
            total_audio_ms = int(round(total_pcm_bytes / bytes_per_ms)) if total_pcm_bytes else 0
            if playback_start is not None and (total_audio_ms > 0 or total_pause_ms > 0):
                session.ivr_locked_until = playback_start + ((total_audio_ms + total_pause_ms) / 1000.0)
                remaining_audio_ms = max(
                    0,
                    int(round((playback_start + (total_audio_ms / 1000.0) - time.monotonic()) * 1000)),
                )
            else:
                session.ivr_locked_until = 0.0
                remaining_audio_ms = 0

        return {
            "status": "ok",
            "call_id": session.call_id,
            "provider": provider.name,
            "voice": resolved.voice,
            "steps": len(sorted_steps),
            "total_audio_ms": total_audio_ms,
            "remaining_audio_ms": remaining_audio_ms,
            "pause_after_ms": total_pause_ms,
            "tts_sec": round(time.time() - t0, 2),
        }


@app.websocket("/ws/tts")
async def ws_tts(websocket: WebSocket, call_id: str = "default", extension: str | None = None):
    """WebSocket audio stream bound to call_id and extension."""
    await websocket.accept()
    session = state.get_session(call_id, extension)
    session.clients.add(websocket)
    print(f"[WS /ws/tts] call_id={session.call_id} connected (clients={len(session.clients)})")

    try:
        while True:
            msg = await websocket.receive()
            if msg.get("type") == "websocket.disconnect":
                break
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        session.clients.discard(websocket)
        print(f"[WS /ws/tts] call_id={session.call_id} disconnected (clients={len(session.clients)})")
        state.cleanup_if_empty(session.call_id)


def _require_api_key_if_configured(request: Request | None) -> None:
    """Enforce Bearer / X-API-Key auth only when TTS_API_KEY or config.api_key is set."""
    cfg = state.refresh_config_if_changed()
    expected = str(os.getenv("TTS_API_KEY") or cfg.get("api_key") or "").strip()
    if not expected or request is None:
        return
    auth_header = request.headers.get("authorization", "").strip()
    bearer = auth_header[7:].strip() if auth_header.lower().startswith("bearer ") else ""
    provided = request.headers.get("x-api-key", "").strip() or bearer
    if provided != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


def _pcm_to_wav_bytes(pcm_bytes: bytes, sample_rate: int = TARGET_SAMPLE_RATE) -> bytes:
    """Wrap 16-bit mono signed PCM bytes in a standard RIFF/WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def _streaming_wav_header(sample_rate: int = TARGET_SAMPLE_RATE) -> bytes:
    """Build a 44-byte streaming RIFF/WAV header with unknown-length placeholders."""
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        0xFFFFFFFF,
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        sample_rate,
        sample_rate * 2,
        2,
        16,
        b"data",
        0xFFFFFFFF,
    )


def _write_temp_ref_audio(ref_audio_base64: str) -> str:
    """Decode base64 reference audio (optional data URL prefix) to a temporary WAV file."""
    payload = ref_audio_base64.strip()
    if payload.startswith("data:") and "," in payload:
        payload = payload.split(",", 1)[1]
    try:
        raw = base64.b64decode(payload, validate=True)
    except Exception as err:
        raise HTTPException(status_code=400, detail=f"Invalid ref_audio_base64: {err}") from err
    if not raw:
        raise HTTPException(status_code=400, detail="Empty ref_audio_base64 payload")
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_fp:
        tmp_fp.write(raw)
        return tmp_fp.name


def _validate_direct_request(req: DirectTTSRequest) -> tuple[str, str]:
    clean_text = clean_for_speech(req.text)
    if not clean_text:
        raise HTTPException(status_code=400, detail="Field 'text' must be non-empty")
    fmt = str(req.format or "wav").strip().lower()
    if fmt not in {"wav", "pcm"}:
        raise HTTPException(status_code=400, detail=f"Unsupported format '{fmt}'. Use 'wav' or 'pcm'.")
    return clean_text, fmt


def _get_loaded_provider():
    try:
        return state.registry.get("indicf5")
    except RuntimeError as err:
        raise HTTPException(status_code=503, detail=str(err)) from err


async def _synthesize_direct_audio(
    req: DirectTTSRequest,
    request: Request | None = None,
) -> tuple[bytes, str, dict[str, str]]:
    """Synthesize speech directly for any HTTP caller without requiring WS /ws/tts."""
    _require_api_key_if_configured(request)
    clean_text, fmt = _validate_direct_request(req)
    provider = _get_loaded_provider()

    resolved = resolve_tts_settings(
        text=clean_text,
        extension=req.extension,
        req_voice=req.voice,
        req_speed=req.speed,
        req_ref_audio=req.ref_audio,
        req_ref_text=req.ref_text,
        req_nfe_step=req.nfe_step,
        req_cfg_strength=req.cfg_strength,
    )

    tmp_ref_path: str | None = None
    ref_audio_arg = resolved.ref_audio
    synth_options = dict(resolved.options)
    if req.ref_audio_base64:
        tmp_ref_path = _write_temp_ref_audio(req.ref_audio_base64)
        ref_audio_arg = tmp_ref_path
        synth_options["cache_ref"] = False

    t0 = time.time()
    try:
        pcm_bytes = await asyncio.to_thread(
            provider.synthesize_pcm,
            clean_text,
            req.lang,
            resolved.voice,
            resolved.speed,
            ref_audio_arg,
            resolved.ref_text,
            **synth_options,
        )
    except (FileNotFoundError, ValueError) as err:
        raise HTTPException(status_code=422, detail=str(err)) from err
    finally:
        if tmp_ref_path and os.path.exists(tmp_ref_path):
            try:
                os.remove(tmp_ref_path)
            except OSError:
                pass

    synth_sec = round(time.time() - t0, 3)
    duration_sec = round(len(pcm_bytes) / float(TARGET_SAMPLE_RATE * 2), 3)
    if fmt == "pcm":
        body = pcm_bytes
        media_type = f"audio/L16; rate={TARGET_SAMPLE_RATE}; channels=1"
    else:
        body = _pcm_to_wav_bytes(pcm_bytes, TARGET_SAMPLE_RATE)
        media_type = "audio/wav"

    headers = {
        "X-Sample-Rate": str(TARGET_SAMPLE_RATE),
        "X-Audio-Format": fmt,
        "X-TTS-Provider": provider.name,
        "X-TTS-Voice": str(resolved.voice or ""),
        "X-TTS-Duration-Sec": str(duration_sec),
        "X-TTS-Synth-Sec": str(synth_sec),
        "Content-Disposition": f'inline; filename="tts.{fmt}"',
    }
    return body, media_type, headers


@app.post("/api/tts")
async def tts_direct_post(req: DirectTTSRequest, request: Request):
    """Product-independent HTTP TTS endpoint returning a playable WAV or raw PCM audio body."""
    body, media_type, headers = await _synthesize_direct_audio(req, request=request)
    return Response(content=body, media_type=media_type, headers=headers)


@app.get("/api/tts")
async def tts_direct_get(
    request: Request,
    text: str = Query(..., min_length=1),
    lang: str = Query("hi"),
    voice: str | None = Query(None),
    speed: float | None = Query(None),
    extension: str | None = Query(None),
    nfe_step: int | None = Query(None),
    cfg_strength: float | None = Query(None),
    format: str = Query("wav"),
):
    """Browser/curl convenience endpoint returning WAV or PCM directly from query params."""
    req = DirectTTSRequest(
        text=text,
        lang=lang,
        voice=voice,
        speed=speed,
        extension=extension,
        nfe_step=nfe_step,
        cfg_strength=cfg_strength,
        format=format,
    )
    body, media_type, headers = await _synthesize_direct_audio(req, request=request)
    return Response(content=body, media_type=media_type, headers=headers)


@app.post("/api/tts/stream")
async def tts_direct_stream(req: DirectTTSRequest, request: Request):
    """Product-independent HTTP chunked audio stream (WAV or raw PCM) sentence by sentence."""
    _require_api_key_if_configured(request)
    clean_text, fmt = _validate_direct_request(req)
    provider = _get_loaded_provider()
    sentences = split_sentences(clean_text)

    resolved = resolve_tts_settings(
        text=clean_text,
        extension=req.extension,
        req_voice=req.voice,
        req_speed=req.speed,
        req_ref_audio=req.ref_audio,
        req_ref_text=req.ref_text,
        req_nfe_step=req.nfe_step,
        req_cfg_strength=req.cfg_strength,
    )
    tmp_ref_path = _write_temp_ref_audio(req.ref_audio_base64) if req.ref_audio_base64 else None
    ref_audio_arg = tmp_ref_path or resolved.ref_audio
    synth_options = dict(resolved.options)
    if tmp_ref_path:
        synth_options["cache_ref"] = False

    try:
        if hasattr(provider, "refresh_voices") and hasattr(provider, "_resolve_reference"):
            provider.refresh_voices()
            provider._resolve_reference(req.lang, resolved.voice, ref_audio_arg, resolved.ref_text)
    except (FileNotFoundError, ValueError) as err:
        if tmp_ref_path and os.path.exists(tmp_ref_path):
            try:
                os.remove(tmp_ref_path)
            except OSError:
                pass
        raise HTTPException(status_code=422, detail=str(err)) from err

    async def _generate():
        try:
            if fmt == "wav":
                yield _streaming_wav_header(TARGET_SAMPLE_RATE)
            for sentence in sentences:
                pcm_bytes = await asyncio.to_thread(
                    provider.synthesize_pcm,
                    sentence,
                    req.lang,
                    resolved.voice,
                    resolved.speed,
                    ref_audio_arg,
                    resolved.ref_text,
                    **synth_options,
                )
                if pcm_bytes:
                    yield pcm_bytes
        finally:
            if tmp_ref_path and os.path.exists(tmp_ref_path):
                try:
                    os.remove(tmp_ref_path)
                except OSError:
                    pass

    media_type = "audio/wav" if fmt == "wav" else f"audio/L16; rate={TARGET_SAMPLE_RATE}; channels=1"
    return StreamingResponse(
        _generate(),
        media_type=media_type,
        headers={
            "X-Sample-Rate": str(TARGET_SAMPLE_RATE),
            "X-Audio-Format": fmt,
            "X-TTS-Provider": provider.name,
            "X-TTS-Voice": str(resolved.voice or ""),
        },
    )


@app.post("/v1/audio/speech")
async def openai_compatible_speech(req: OpenAISpeechRequest, request: Request):
    """OpenAI-compatible speech endpoint accepting {'input', 'voice', 'speed', 'response_format'}."""
    direct_req = DirectTTSRequest(
        text=req.input,
        lang=req.lang,
        voice=req.voice,
        speed=req.speed,
        ref_audio=req.ref_audio,
        ref_audio_base64=req.ref_audio_base64,
        ref_text=req.ref_text,
        nfe_step=req.nfe_step,
        cfg_strength=req.cfg_strength,
        format=req.response_format,
    )
    body, media_type, headers = await _synthesize_direct_audio(direct_req, request=request)
    return Response(content=body, media_type=media_type, headers=headers)


def _find_ssl_paths() -> tuple[str | None, str | None]:
    env_cert = os.getenv("SSL_CERTFILE")
    env_key = os.getenv("SSL_KEYFILE")
    if env_cert and env_key and os.path.exists(env_cert) and os.path.exists(env_key):
        return env_cert, env_key

    for base in (RUNTIME_DIR, APP_DIR):
        c = os.path.join(base, "ssl", "cert.pem")
        k = os.path.join(base, "ssl", "key.pem")
        if os.path.exists(c) and os.path.exists(k):
            return c, k
    return None, None


if __name__ == "__main__":
    certfile, keyfile = _find_ssl_paths()
    scheme = "https" if (certfile and keyfile) else "http"
    if not certfile or not keyfile:
        print(
            "[SSL Warning] ssl/cert.pem or ssl/key.pem not found; running HTTP fallback. "
            "Place wildcard/bizagent SSL certs in ssl/ for https://bizagent.bizrtc.com:5004."
        )
    print(f"Starting BizVoice Mac IndicF5 server on {scheme}://{HOST}:{PORT} (runtime={RUNTIME_DIR})")

    uvicorn.run(
        app,
        host=HOST,
        port=PORT,
        ssl_certfile=certfile,
        ssl_keyfile=keyfile,
    )
