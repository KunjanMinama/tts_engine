"""IndicF5-only TTS provider registry for macOS Apple Silicon deployment."""

from .base import BaseTTSProvider, TARGET_SAMPLE_RATE, to_target_pcm_int16
from .indicf5_provider import IndicF5Provider


class TTSRegistry:
    """Thread-safe registry managing loaded TTS providers."""

    def __init__(self) -> None:
        self.providers: dict[str, BaseTTSProvider] = {}
        self.default_provider: str | None = None

    def register(self, provider: BaseTTSProvider) -> bool:
        """Load and register a provider; log clearly on failure."""
        try:
            provider.load()
            self.providers[provider.name] = provider
            if self.default_provider is None:
                self.default_provider = provider.name
            print(f"[TTSRegistry] Loaded provider '{provider.name}' with voices: {provider.list_voices()}")
            return True
        except Exception as err:
            print(f"[TTSRegistry] Skipping '{provider.name}': {err}")
            return False

    def get(self, name: str | None = None) -> BaseTTSProvider:
        """Return the named loaded provider or fall back to the active default provider."""
        if name and name in self.providers:
            return self.providers[name]
        if self.default_provider and self.default_provider in self.providers:
            return self.providers[self.default_provider]
        raise RuntimeError("No IndicF5 TTS provider is currently loaded")

    def update_from_config(self, cfg: dict) -> None:
        """Propagate hot-reloaded configuration changes to loaded providers."""
        for provider in self.providers.values():
            updater = getattr(provider, "apply_config", None)
            if callable(updater):
                try:
                    updater(cfg)
                except Exception as err:
                    print(f"[TTSRegistry] Config reload failed for '{provider.name}': {err}")

    def list_all_voices(self) -> dict[str, list[str]]:
        """Return available voice IDs grouped by provider name."""
        return {name: prov.list_voices() for name, prov in self.providers.items()}


__all__ = [
    "BaseTTSProvider",
    "IndicF5Provider",
    "TARGET_SAMPLE_RATE",
    "TTSRegistry",
    "to_target_pcm_int16",
]
