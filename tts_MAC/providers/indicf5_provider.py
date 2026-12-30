"""AI4Bharat IndicF5 provider optimized for Apple Silicon (MPS) & local/offline models."""

from dataclasses import dataclass
import inspect
import os
import tempfile
import threading
from typing import Any

import numpy as np

from .base import BaseTTSProvider, TARGET_SAMPLE_RATE, to_target_pcm_int16
from .en_to_devanagari import english_to_devanagari


@dataclass
class _PreparedRef:
    """Cached reference audio tensor and normalized prompt transcript in memory."""

    audio_tensor: Any
    sample_rate: int
    clean_ref_text: str
    mtime: float


class _SilentProgress:
    """Minimal no-op tqdm replacement to prevent console bar spam during live calls."""

    def __call__(self, iterable=None, *args, **kwargs):
        return iterable if iterable is not None else []

    @staticmethod
    def tqdm(iterable=None, *args, **kwargs):
        return iterable if iterable is not None else []


class IndicF5Provider(BaseTTSProvider):
    """Zero-shot voice cloning via AI4Bharat IndicF5 with cached .wav references and MPS tuning."""

    name = "indicf5"

    def __init__(
        self,
        voices_dir: str,
        local_models_dir: str | None = None,
        hf_cache_dir: str | None = None,
        repo_id: str = "ai4bharat/IndicF5",
        default_voice: str | None = None,
        default_ref_audio: str | None = None,
        default_ref_text: str | None = None,
        voices_map: dict[str, dict] | None = None,
        nfe_step: int = 12,
        cfg_strength: float = 2.0,
        sway_sampling_coef: float = -1.0,
        speed: float = 1.05,
        target_rms: float = 0.1,
        cross_fade_duration: float = 0.12,
        chunk_max_chars: int = 160,
        device: str = "auto",
        vocoder_device: str = "auto",
        dtype: str = "float32",
        compile_model: bool = False,
        cache_ref_audio: bool = True,
        warmup: bool = True,
        offline_only: bool = True,
        cpu_threads: int = 8,
        clear_mps_cache: bool = False,
        transliterate_english: bool = True,
        phonetic_map: dict[str, str] | None = None,
    ) -> None:
        self.voices_dir = voices_dir
        self.local_models_dir = local_models_dir
        self.hf_cache_dir = hf_cache_dir
        self.repo_id = repo_id
        self.default_voice = default_voice
        self.default_ref_audio = default_ref_audio
        self.default_ref_text = default_ref_text
        self.voices_map: dict[str, dict] = dict(voices_map or {})

        # Performance / quality tuning parameters
        self.nfe_step = int(nfe_step)
        self.cfg_strength = float(cfg_strength)
        self.sway_sampling_coef = float(sway_sampling_coef)
        self.default_speed = float(speed)
        self.target_rms = float(target_rms)
        self.cross_fade_duration = float(cross_fade_duration)
        self.chunk_max_chars = int(chunk_max_chars)
        self.device_pref = str(device or "auto").strip().lower()
        self.vocoder_device_pref = str(vocoder_device or "auto").strip().lower()
        self.dtype_pref = str(dtype or "float32").strip().lower()
        self.compile_model = bool(compile_model)
        self.cache_ref_audio = bool(cache_ref_audio)
        self.warmup = bool(warmup)
        self.offline_only = bool(offline_only)
        self.cpu_threads = max(1, int(cpu_threads))
        self.clear_mps_cache = bool(clear_mps_cache)
        self.transliterate_english = bool(transliterate_english)
        self.phonetic_map: dict[str, str] = (
            dict(phonetic_map) if isinstance(phonetic_map, dict) else {}
        )

        self.model: Any = None
        self.ema_model: Any = None
        self.vocoder: Any = None
        self.device = "cpu"
        self.torch_dtype: Any = None
        self.load_source = "unloaded"
        self._hub_dir: str | None = None
        self._infer_batch_process: Any = None
        self._preprocess_ref: Any = None
        self._chunk_text: Any = None
        self._infer_lock = threading.Lock()
        self._ref_cache: dict[tuple[str, float, str], _PreparedRef] = {}
        self._named_voices: dict[str, tuple[str, str]] = {}

    def _configure_environment(self) -> bool:
        """Set MPS fallback and offline HuggingFace cache variables before ML imports."""
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        os.environ.setdefault("PYTOCH_ENABLE_MPS_FALLBACK", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

        has_local_snapshots = False
        if self.hf_cache_dir and os.path.isdir(self.hf_cache_dir):
            hub_sub = os.path.join(self.hf_cache_dir, "hub")
            if os.path.isdir(hub_sub):
                hub_dir = hub_sub
                os.environ["HF_HOME"] = self.hf_cache_dir
            else:
                hub_dir = self.hf_cache_dir
                os.environ["HF_HOME"] = os.path.dirname(self.hf_cache_dir) or self.hf_cache_dir
            self._hub_dir = hub_dir
            os.environ["HF_HUB_CACHE"] = hub_dir
            os.environ["HUGGINGFACE_HUB_CACHE"] = hub_dir

            has_indic = os.path.isdir(os.path.join(hub_dir, "models--ai4bharat--IndicF5"))
            has_vocos = os.path.isdir(os.path.join(hub_dir, "models--charactr--vocos-mel-24khz"))
            has_local_snapshots = has_indic and has_vocos

        if has_local_snapshots and self.offline_only:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
        else:
            os.environ.pop("HF_HUB_OFFLINE", None)
            os.environ.pop("TRANSFORMERS_OFFLINE", None)

        return has_local_snapshots

    def _resolve_device(self, torch_mod: Any, pref: str, fallback: str = "cpu") -> str:
        if pref in {"mps", "cuda", "cpu"}:
            if pref == "mps" and not (
                getattr(torch_mod.backends, "mps", None) and torch_mod.backends.mps.is_available()
            ):
                return fallback
            if pref == "cuda" and not torch_mod.cuda.is_available():
                return fallback
            return pref
        if torch_mod.cuda.is_available():
            return "cuda"
        if getattr(torch_mod.backends, "mps", None) and torch_mod.backends.mps.is_available():
            return "mps"
        return "cpu"

    @staticmethod
    def _extract_sub_state_dict(state_dict: dict[str, Any], prefix: str) -> dict[str, Any]:
        """Extract submodule weights while stripping optional torch.compile _orig_mod. prefix."""
        compiled_prefix = f"{prefix}_orig_mod."
        extracted: dict[str, Any] = {}
        for key, value in state_dict.items():
            if key.startswith(compiled_prefix):
                extracted[key[len(compiled_prefix):]] = value
            elif key.startswith(prefix):
                sub_key = key[len(prefix):]
                if sub_key.startswith("_orig_mod."):
                    sub_key = sub_key[len("_orig_mod."):]
                extracted[sub_key] = value
        return extracted

    def _load_from_local_models_dir(self) -> tuple[Any, Any] | None:
        """Load pre-extracted models/indicf5 + models/vocos directly without HuggingFace Hub."""
        if not self.local_models_dir:
            return None

        indic_dir = os.path.join(self.local_models_dir, "indicf5")
        vocos_dir = os.path.join(self.local_models_dir, "vocos")
        safetensors_path = os.path.join(indic_dir, "model.safetensors")
        vocab_path = os.path.join(indic_dir, "checkpoints", "vocab.txt")
        vocos_cfg = os.path.join(vocos_dir, "config.yaml")
        vocos_bin = os.path.join(vocos_dir, "pytorch_model.bin")

        if not (os.path.isfile(safetensors_path) and os.path.isfile(vocab_path)):
            return None
        has_local_vocos = os.path.isfile(vocos_cfg) and os.path.isfile(vocos_bin)
        if not has_local_vocos and not (
            self._hub_dir and os.path.isdir(os.path.join(self._hub_dir, "models--charactr--vocos-mel-24khz"))
        ):
            return None

        from f5_tts.infer.utils_infer import load_model, load_vocoder
        from f5_tts.model import DiT
        from safetensors.torch import load_file

        if has_local_vocos:
            vocoder = load_vocoder(vocoder_name="vocos", is_local=True, local_path=vocos_dir, device="cpu")
        else:
            vocoder_kwargs: dict[str, Any] = {
                "vocoder_name": "vocos",
                "is_local": False,
                "local_path": "",
                "device": "cpu",
            }
            if "hf_cache_dir" in inspect.signature(load_vocoder).parameters and self._hub_dir:
                vocoder_kwargs["hf_cache_dir"] = self._hub_dir
            vocoder = load_vocoder(**vocoder_kwargs)

        ema_model = load_model(
            DiT,
            dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4),
            mel_spec_type="vocos",
            vocab_file=vocab_path,
            device="cpu",
        )

        state_dict = load_file(safetensors_path, device="cpu")
        ema_sd = self._extract_sub_state_dict(state_dict, "ema_model.")
        if not ema_sd:
            ema_sd = {
                (k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v
                for k, v in state_dict.items()
                if not k.startswith("vocoder.")
            }
        voc_sd = self._extract_sub_state_dict(state_dict, "vocoder.")
        ema_model.load_state_dict(ema_sd, strict=True)
        if voc_sd:
            vocoder.load_state_dict(voc_sd, strict=False)

        self.load_source = indic_dir
        return ema_model, vocoder

    def _load_from_hf_cache(self, torch_mod: Any, use_local_only: bool) -> tuple[Any, Any]:
        """Load AutoModel from local hf_cache/ while matching _orig_mod checkpoint keys without torch.compile."""
        from transformers import AutoModel

        orig_compile = getattr(torch_mod, "compile", None)
        if not self.compile_model and orig_compile is not None:
            class _NoOpCompiledModule(torch_mod.nn.Module):
                """Shim preserving the _orig_mod attribute expected by compiled IndicF5 checkpoints."""

                def __init__(self, orig_mod: Any) -> None:
                    super().__init__()
                    self._orig_mod = orig_mod

                def forward(self, *args: Any, **kwargs: Any) -> Any:
                    return self._orig_mod(*args, **kwargs)

                def __getattr__(self, name: str) -> Any:
                    try:
                        return super().__getattr__(name)
                    except AttributeError:
                        orig_mod = self._modules.get("_orig_mod")
                        if orig_mod is not None:
                            return getattr(orig_mod, name)
                        raise

            def _noop_compile(obj: Any = None, *args: Any, **kwargs: Any) -> Any:
                if obj is None:
                    return lambda fn: _noop_compile(fn)
                if isinstance(obj, torch_mod.nn.Module):
                    return _NoOpCompiledModule(obj)
                return obj

            torch_mod.compile = _noop_compile

        try:
            loaded_model, loading_info = AutoModel.from_pretrained(
                self.repo_id,
                trust_remote_code=True,
                local_files_only=use_local_only,
                output_loading_info=True,
            )
        finally:
            if orig_compile is not None:
                torch_mod.compile = orig_compile

        ema = getattr(loaded_model, "ema_model", None)
        voc = getattr(loaded_model, "vocoder", None)
        if ema is None or voc is None:
            raise RuntimeError("Loaded IndicF5 model is missing 'ema_model' or 'vocoder'")

        # If checkpoint keys lacked _orig_mod. (or differed), load weights explicitly with prefix normalization
        missing_ema = [
            k for k in loading_info.get("missing_keys", []) if k.startswith("ema_model.")
        ]
        if missing_ema:
            from huggingface_hub import hf_hub_download
            from safetensors.torch import load_file

            safetensors_path = hf_hub_download(
                self.repo_id,
                filename="model.safetensors",
                local_files_only=use_local_only,
            )
            state_dict = load_file(safetensors_path, device="cpu")
            ema_unwrapped = getattr(ema, "_orig_mod", ema)
            voc_unwrapped = getattr(voc, "_orig_mod", voc)
            ema_sd = self._extract_sub_state_dict(state_dict, "ema_model.")
            voc_sd = self._extract_sub_state_dict(state_dict, "vocoder.")
            if not ema_sd:
                raise RuntimeError(
                    f"IndicF5 checkpoint missing expected ema_model weights (missing={missing_ema[:5]})"
                )
            ema_unwrapped.load_state_dict(ema_sd, strict=True)
            if voc_sd:
                voc_unwrapped.load_state_dict(voc_sd, strict=False)
            ema, voc = ema_unwrapped, voc_unwrapped

        self.model = loaded_model
        self.load_source = self.hf_cache_dir or self.repo_id
        return ema, voc

    def _wrap_cpu_vocoder_decode(self, torch_mod: Any, vocoder_obj: Any, model_device: str) -> Any:
        """Wrap vocoder.decode so optional CPU vocoder runs seamlessly after MPS DiT output."""
        orig_decode = vocoder_obj.decode

        def _cpu_safe_decode(mel_spec, *args, **kwargs):
            out = orig_decode(mel_spec.to("cpu", dtype=torch_mod.float32), *args, **kwargs)
            return out.to(model_device) if hasattr(out, "to") else out

        vocoder_obj.decode = _cpu_safe_decode
        return vocoder_obj

    def load(self) -> None:
        has_local_snapshots = self._configure_environment()

        import soundfile as sf
        import torch
        import torchaudio
        from f5_tts.infer.utils_infer import chunk_text, infer_batch_process, preprocess_ref_audio_text

        def _soundfile_load(uri, *args, **kwargs):
            data, sr = sf.read(str(uri), dtype="float32", always_2d=True)
            return torch.from_numpy(data.T.copy()), sr

        torchaudio.load = _soundfile_load
        torch.set_num_threads(self.cpu_threads)

        self._infer_batch_process = infer_batch_process
        self._preprocess_ref = preprocess_ref_audio_text
        self._chunk_text = chunk_text

        self.device = self._resolve_device(torch, self.device_pref)
        if self.dtype_pref == "float16" and self.device in {"cuda", "mps"}:
            self.torch_dtype = torch.float16
        elif self.dtype_pref == "bfloat16" and self.device in {"cuda", "mps"}:
            self.torch_dtype = torch.bfloat16
        else:
            # float32 avoids NaN / distorted metallic artifacts in Metal flow-matching
            self.torch_dtype = torch.float32

        local_pair = self._load_from_local_models_dir()
        if local_pair is not None:
            ema, voc = local_pair
        else:
            use_local_only = self.offline_only and has_local_snapshots
            ema, voc = self._load_from_hf_cache(torch, use_local_only=use_local_only)

        ema = getattr(ema, "_orig_mod", ema).to(device=self.device, dtype=self.torch_dtype).eval()
        voc_base = getattr(voc, "_orig_mod", voc)
        voc_dev = (
            self._resolve_device(torch, self.vocoder_device_pref, fallback=self.device)
            if self.vocoder_device_pref != "auto"
            else self.device
        )
        voc_base = voc_base.to(device=voc_dev, dtype=torch.float32).eval()
        if voc_dev != self.device:
            voc_base = self._wrap_cpu_vocoder_decode(torch, voc_base, self.device)

        self.ema_model = ema
        self.vocoder = voc_base

        self.refresh_voices()
        if self.warmup and self._named_voices:
            self._run_warmup()

        print(
            f"[IndicF5Provider] Ready | source={self.load_source} device={self.device} "
            f"dtype={self.torch_dtype} nfe={self.nfe_step} cfg={self.cfg_strength} "
            f"compile={self.compile_model} voices={self.list_voices()}"
        )

    def _resolve_audio_path(self, audio_path: str | None) -> str | None:
        if not audio_path:
            return None
        candidate = str(audio_path).strip()
        if not candidate:
            return None
        if os.path.isabs(candidate) and os.path.exists(candidate):
            return candidate
        in_voices = os.path.join(self.voices_dir, candidate)
        if os.path.exists(in_voices):
            return os.path.abspath(in_voices)
        return os.path.abspath(candidate) if os.path.exists(candidate) else None

    @staticmethod
    def _read_sidecar_text(wav_path: str) -> str:
        stem, _ = os.path.splitext(wav_path)
        for ext in (".txt", ".transcript.txt"):
            txt_path = stem + ext
            if os.path.exists(txt_path):
                with open(txt_path, "r", encoding="utf-8") as fp:
                    return fp.read().strip()
        return ""

    def refresh_voices(self) -> None:
        """Scan voices/ folder and config entries for <name>.wav + transcript pairs."""
        discovered: dict[str, tuple[str, str]] = {}

        if os.path.isdir(self.voices_dir):
            for fname in sorted(os.listdir(self.voices_dir)):
                if not fname.lower().endswith(".wav"):
                    continue
                voice_id = os.path.splitext(fname)[0]
                wav_path = os.path.abspath(os.path.join(self.voices_dir, fname))
                cfg_entry = self.voices_map.get(voice_id, {})
                transcript = str(cfg_entry.get("ref_text") or self._read_sidecar_text(wav_path)).strip()
                if transcript:
                    discovered[voice_id] = (wav_path, transcript)

        for voice_id, cfg_entry in self.voices_map.items():
            if not isinstance(cfg_entry, dict):
                continue
            resolved = self._resolve_audio_path(cfg_entry.get("ref_audio"))
            transcript = str(cfg_entry.get("ref_text") or "").strip()
            if resolved and not transcript:
                transcript = self._read_sidecar_text(resolved)
            if resolved and transcript:
                discovered[voice_id] = (resolved, transcript)

        self._named_voices = discovered
        if self.cache_ref_audio:
            for voice_id, (wav_path, transcript) in list(discovered.items()):
                try:
                    self._get_prepared_reference(wav_path, transcript)
                except Exception as err:
                    print(f"[IndicF5Provider] Pre-cache skipped for '{voice_id}': {err}")

    def apply_config(self, cfg: dict) -> None:
        """Apply hot-reloaded IndicF5 tuning parameters and new voices without restart."""
        indic_cfg = cfg.get("indicf5", {}) if isinstance(cfg.get("indicf5"), dict) else {}
        if not indic_cfg:
            self.refresh_voices()
            return

        self.nfe_step = int(indic_cfg.get("nfe_step", self.nfe_step))
        self.cfg_strength = float(indic_cfg.get("cfg_strength", self.cfg_strength))
        self.sway_sampling_coef = float(indic_cfg.get("sway_sampling_coef", self.sway_sampling_coef))
        self.default_speed = float(indic_cfg.get("speed", self.default_speed))
        self.target_rms = float(indic_cfg.get("target_rms", self.target_rms))
        self.cross_fade_duration = float(indic_cfg.get("cross_fade_duration", self.cross_fade_duration))
        self.chunk_max_chars = int(indic_cfg.get("chunk_max_chars", self.chunk_max_chars))
        self.default_voice = indic_cfg.get("default_voice", self.default_voice)
        self.default_ref_audio = indic_cfg.get("default_ref_audio", self.default_ref_audio)
        self.default_ref_text = indic_cfg.get("default_ref_text", self.default_ref_text)
        self.cache_ref_audio = bool(indic_cfg.get("cache_ref_audio", self.cache_ref_audio))
        self.clear_mps_cache = bool(indic_cfg.get("clear_mps_cache", self.clear_mps_cache))
        self.transliterate_english = bool(
            indic_cfg.get("transliterate_english", self.transliterate_english)
        )
        if isinstance(indic_cfg.get("phonetic_map"), dict):
            self.phonetic_map = dict(indic_cfg["phonetic_map"])
        if isinstance(indic_cfg.get("voices"), dict):
            self.voices_map = dict(indic_cfg["voices"])
        self.refresh_voices()

    def list_voices(self) -> list[str]:
        return list(self._named_voices.keys())

    def _resolve_reference(
        self,
        lang: str,
        voice: str | None,
        ref_audio: str | None,
        ref_text: str | None,
    ) -> tuple[str, str]:
        """Pick (wav_path, transcript) from explicit request -> named voice -> lang/default."""
        if ref_audio:
            resolved_path = self._resolve_audio_path(ref_audio)
            if not resolved_path:
                raise FileNotFoundError(f"IndicF5 ref_audio not found: {ref_audio}")
            transcript = str(ref_text or self._read_sidecar_text(resolved_path) or self.default_ref_text or "").strip()
            if not transcript:
                raise ValueError(f"Missing ref_text (or .txt sidecar) for ref_audio: {resolved_path}")
            return resolved_path, transcript

        if voice:
            clean_voice = os.path.splitext(str(voice).strip())[0]
            if clean_voice in self._named_voices:
                return self._named_voices[clean_voice]
            as_path = self._resolve_audio_path(voice)
            if as_path:
                transcript = str(ref_text or self._read_sidecar_text(as_path)).strip()
                if transcript:
                    return as_path, transcript

        lang_prefix = (lang or "").strip().lower()[:2]
        if lang_prefix:
            for vid, pair in self._named_voices.items():
                if vid.lower().startswith(f"{lang_prefix}_") or vid.lower() == lang_prefix:
                    return pair

        if self.default_voice and self.default_voice in self._named_voices:
            return self._named_voices[self.default_voice]
        if self.default_ref_audio:
            resolved = self._resolve_audio_path(self.default_ref_audio)
            transcript = str(self.default_ref_text or (self._read_sidecar_text(resolved) if resolved else "")).strip()
            if resolved and transcript:
                return resolved, transcript
        if self._named_voices:
            return next(iter(self._named_voices.values()))

        raise FileNotFoundError(
            f"No prepared .wav + .txt reference voices found in '{self.voices_dir}'. "
            "Drop <voice>.wav and <voice>.txt into voices/ or set indicf5.default_ref_audio/ref_text."
        )

    def _get_prepared_reference(
        self,
        wav_path: str,
        transcript: str,
        use_cache: bool = True,
    ) -> _PreparedRef:
        """Trim, resample on CPU to 24kHz, and cache the reference tensor in RAM."""
        mtime = os.path.getmtime(wav_path)
        cache_key = (wav_path, mtime, transcript)
        if use_cache and self.cache_ref_audio and cache_key in self._ref_cache:
            return self._ref_cache[cache_key]

        import soundfile as sf
        import torch
        import torchaudio

        # Convert any WAV variant (24-bit/float32/stereo) to temp PCM_16 WAV so pydub needs no ffmpeg
        samples, src_sr = sf.read(wav_path, dtype="float32", always_2d=True)
        mono = np.mean(samples, axis=1)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_in:
            tmp_in_path = tmp_in.name
        proc_audio_path = None
        try:
            eff_transcript = (
                english_to_devanagari(transcript, phonetic_map=self.phonetic_map)
                if self.transliterate_english
                else transcript
            )
            sf.write(tmp_in_path, mono, int(src_sr), subtype="PCM_16")
            proc_audio_path, clean_ref_text = self._preprocess_ref(
                tmp_in_path,
                eff_transcript,
                show_info=lambda *_a, **_kw: None,
                device=self.device,
            )
            audio_data, proc_sr = sf.read(proc_audio_path, dtype="float32", always_2d=True)
            audio_tensor = torch.from_numpy(audio_data.T.copy())
            if audio_tensor.shape[0] > 1:
                audio_tensor = torch.mean(audio_tensor, dim=0, keepdim=True)
            # Perform resampling strictly on CPU to avoid macOS MPS interpolation artifacts
            if int(proc_sr) != TARGET_SAMPLE_RATE:
                audio_tensor = torchaudio.functional.resample(audio_tensor, int(proc_sr), TARGET_SAMPLE_RATE)
            audio_tensor = audio_tensor.to(device=self.device, dtype=self.torch_dtype)
        finally:
            for p in (tmp_in_path, proc_audio_path):
                if p and os.path.exists(p):
                    try:
                        os.remove(p)
                    except OSError:
                        pass

        prepared = _PreparedRef(
            audio_tensor=audio_tensor,
            sample_rate=TARGET_SAMPLE_RATE,
            clean_ref_text=clean_ref_text,
            mtime=mtime,
        )
        if use_cache and self.cache_ref_audio:
            stale = [k for k in self._ref_cache if k[0] == wav_path and k != cache_key]
            for k in stale:
                self._ref_cache.pop(k, None)
            self._ref_cache[cache_key] = prepared
        return prepared

    def _run_warmup(self) -> None:
        try:
            first_voice = next(iter(self._named_voices.keys()))
            self.synthesize_pcm("Hello.", lang="en", voice=first_voice, speed=self.default_speed)
            print(f"[IndicF5Provider] Warm-up completed using '{first_voice}'")
        except Exception as err:
            print(f"[IndicF5Provider] Warm-up skipped: {err}")

    def synthesize_pcm(
        self,
        text: str,
        lang: str = "hi",
        voice: str | None = None,
        speed: float = 1.0,
        ref_audio: str | None = None,
        ref_text: str | None = None,
        **options: object,
    ) -> bytes:
        if self.ema_model is None or self.vocoder is None:
            raise RuntimeError("IndicF5Provider is not loaded")

        clean_text = str(text or "").strip()
        if not clean_text:
            return b""
        if self.transliterate_english:
            clean_text = english_to_devanagari(clean_text, phonetic_map=self.phonetic_map)
        if not clean_text:
            return b""

        import torch

        self.refresh_voices()
        wav_path, transcript = self._resolve_reference(lang, voice, ref_audio, ref_text)

        nfe_step = max(4, min(64, int(options.get("nfe_step") or self.nfe_step)))
        cfg_strength = float(options.get("cfg_strength") if options.get("cfg_strength") is not None else self.cfg_strength)
        sway_coef = float(options.get("sway_sampling_coef") if options.get("sway_sampling_coef") is not None else self.sway_sampling_coef)
        target_rms = float(options.get("target_rms") if options.get("target_rms") is not None else self.target_rms)
        cross_fade = float(options.get("cross_fade_duration") if options.get("cross_fade_duration") is not None else self.cross_fade_duration)
        chunk_max = max(40, int(options.get("chunk_max_chars") or self.chunk_max_chars))
        eff_speed = max(0.6, min(1.8, float(speed if speed is not None else self.default_speed)))
        use_cache = bool(options.get("cache_ref", True))

        with self._infer_lock:
            prepared = self._get_prepared_reference(wav_path, transcript, use_cache=use_cache)
            if not prepared.clean_ref_text.endswith((" ", "\n")):
                prompt_text = prepared.clean_ref_text + " "
            else:
                prompt_text = prepared.clean_ref_text

            if not clean_text.endswith((".", "!", "?", "।")):
                clean_text = clean_text + "."

            if self._chunk_text is not None:
                batches = [b.strip() for b in self._chunk_text(clean_text, max_chars=chunk_max) if b.strip()]
            else:
                batches = [clean_text]
            if not batches:
                batches = [clean_text]

            with torch.inference_mode():
                final_wave, target_sr, _ = self._infer_batch_process(
                    (prepared.audio_tensor, prepared.sample_rate),
                    prompt_text,
                    batches,
                    self.ema_model,
                    self.vocoder,
                    mel_spec_type="vocos",
                    progress=_SilentProgress(),
                    target_rms=target_rms,
                    cross_fade_duration=cross_fade,
                    nfe_step=nfe_step,
                    cfg_strength=cfg_strength,
                    sway_sampling_coef=sway_coef,
                    speed=eff_speed,
                    device=self.device,
                )

            if self.clear_mps_cache and self.device == "mps" and hasattr(torch, "mps"):
                torch.mps.empty_cache()

        audio_np = np.asarray(final_wave, dtype=np.float32)
        if audio_np.size > 0:
            peak = float(np.max(np.abs(audio_np)))
            if peak > 0.99:
                audio_np = (audio_np / peak) * 0.95
        return to_target_pcm_int16(audio_np, int(target_sr))
