"""Base interface and 24kHz PCM audio utilities shared by macOS TTS providers."""

from abc import ABC, abstractmethod
import numpy as np

TARGET_SAMPLE_RATE = 24000


def to_target_pcm_int16(
    samples: np.ndarray,
    src_rate: int,
    dst_rate: int = TARGET_SAMPLE_RATE,
) -> bytes:
    """Convert float32/int16 mono audio arrays into 24kHz signed 16-bit PCM bytes."""
    arr = np.asarray(samples)
    if arr.size == 0:
        return b""

    if arr.ndim > 1:
        arr = np.mean(arr, axis=-1 if arr.shape[-1] <= 8 else 0)

    if np.issubdtype(arr.dtype, np.integer):
        float_audio = arr.astype(np.float32) / 32768.0
    else:
        float_audio = arr.astype(np.float32)

    if src_rate != dst_rate and float_audio.size > 1:
        dst_len = max(1, int(round(float_audio.size * dst_rate / src_rate)))
        src_x = np.linspace(0.0, 1.0, float_audio.size, endpoint=False)
        dst_x = np.linspace(0.0, 1.0, dst_len, endpoint=False)
        float_audio = np.interp(dst_x, src_x, float_audio).astype(np.float32)

    int16_audio = (np.clip(float_audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    return int16_audio.tobytes()


class BaseTTSProvider(ABC):
    """Unified provider contract implemented by macOS TTS backends."""

    name: str

    @abstractmethod
    def load(self) -> None:
        """Load model weights and voice assets into memory at server startup."""

    @abstractmethod
    def list_voices(self) -> list[str]:
        """Return currently available voice IDs for this provider."""

    def apply_config(self, cfg: dict) -> None:
        """Apply hot-reloaded tts_config.json changes without restarting the service."""
        return None

    @abstractmethod
    def synthesize_pcm(
        self,
        text: str,
        lang: str = "en",
        voice: str | None = None,
        speed: float = 1.0,
        ref_audio: str | None = None,
        ref_text: str | None = None,
        **options: object,
    ) -> bytes:
        """Synthesize text into 24kHz 16-bit mono PCM bytes."""
