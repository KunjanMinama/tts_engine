"""Verify local pre-staged IndicF5 models or cache HuggingFace snapshots for offline macOS builds."""

import argparse
import os


def has_local_indicf5_dir(models_dir: str) -> bool:
    """Return True if extracted IndicF5 weights already exist in models/indicf5."""
    indic_dir = os.path.join(models_dir, "indicf5")
    return all(
        os.path.isfile(path)
        for path in (
            os.path.join(indic_dir, "model.safetensors"),
            os.path.join(indic_dir, "checkpoints", "vocab.txt"),
        )
    )


def has_local_vocos_dir(models_dir: str) -> bool:
    """Return True if extracted Vocos weights already exist in models/vocos."""
    vocos_dir = os.path.join(models_dir, "vocos")
    return all(
        os.path.isfile(path)
        for path in (
            os.path.join(vocos_dir, "config.yaml"),
            os.path.join(vocos_dir, "pytorch_model.bin"),
        )
    )


def has_local_extracted_models(models_dir: str) -> bool:
    """Return True if local models/indicf5 + models/vocos weights are already present."""
    return has_local_indicf5_dir(models_dir) and has_local_vocos_dir(models_dir)


def has_local_hf_cache(hf_cache_dir: str) -> bool:
    """Return True if hf_cache already contains IndicF5, Vocos, and remote model code."""
    hub_dir = os.path.join(hf_cache_dir, "hub")
    modules_dir = os.path.join(hf_cache_dir, "modules", "transformers_modules", "ai4bharat")
    return (
        os.path.isdir(os.path.join(hub_dir, "models--ai4bharat--IndicF5"))
        and os.path.isdir(os.path.join(hub_dir, "models--charactr--vocos-mel-24khz"))
        and os.path.isdir(modules_dir)
    )


def ensure_indicf5_offline_bundle(models_dir: str, hf_cache_dir: str) -> None:
    """Use already-downloaded local IndicF5 models if present; otherwise populate hf_cache."""
    if has_local_extracted_models(models_dir):
        print(f"[prepare_models] Found pre-staged extracted models in {models_dir}; skipping download.")
        return

    if has_local_hf_cache(hf_cache_dir):
        print(f"[prepare_models] Found pre-staged offline hf_cache in {hf_cache_dir}; skipping download.")
        return

    indic_local = has_local_indicf5_dir(models_dir)
    vocos_cached = os.path.isdir(os.path.join(hf_cache_dir, "hub", "models--charactr--vocos-mel-24khz"))
    if indic_local and vocos_cached:
        print(f"[prepare_models] Found local models/indicf5 + cached Vocos in {hf_cache_dir}; skipping download.")
        return

    os.makedirs(hf_cache_dir, exist_ok=True)
    os.environ["HF_HOME"] = hf_cache_dir
    os.environ["HF_HUB_CACHE"] = os.path.join(hf_cache_dir, "hub")
    os.environ["HUGGINGFACE_HUB_CACHE"] = os.environ["HF_HUB_CACHE"]
    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("TRANSFORMERS_OFFLINE", None)
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel

    print(f"[prepare_models] Staging charactr/vocos-mel-24khz into {hf_cache_dir}...")
    snapshot_download(repo_id="charactr/vocos-mel-24khz")

    if indic_local:
        print(f"[prepare_models] Found local models/indicf5 in {models_dir}; skipped IndicF5 re-download.")
        return

    print(f"[prepare_models] Staging ai4bharat/IndicF5 into {hf_cache_dir}...")
    snapshot_download(repo_id="ai4bharat/IndicF5")

    # Instantiate once with _orig_mod shim so transformers caches dynamic model.py under HF_HOME/modules
    orig_compile = getattr(torch, "compile", None)
    if orig_compile is not None:
        class _NoOpCompiledModule(torch.nn.Module):
            def __init__(self, orig_mod):
                super().__init__()
                self._orig_mod = orig_mod

        torch.compile = (
            lambda obj=None, *a, **kw: (
                _NoOpCompiledModule(obj)
                if isinstance(obj, torch.nn.Module)
                else (obj if obj is not None else (lambda fn: fn))
            )
        )
    try:
        model = AutoModel.from_pretrained("ai4bharat/IndicF5", trust_remote_code=True)
        del model
    finally:
        if orig_compile is not None:
            torch.compile = orig_compile
    print("[prepare_models] IndicF5 snapshot and remote module cache ready for offline startup.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify or stage offline IndicF5 + Vocos models.")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--hf-cache", default="hf_cache")
    args = parser.parse_args()
    ensure_indicf5_offline_bundle(args.models_dir, args.hf_cache)


if __name__ == "__main__":
    main()
