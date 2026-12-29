# Local Pre-Downloaded Models (`models/`)

`tts_MAC` supports **two** ways to ship already-downloaded **IndicF5 + Vocos** weights inside the macOS service without downloading at runtime:

1. **Direct extracted folders (`tts_MAC/models/`)**:
   - `tts_MAC/models/indicf5/` containing:
     - `model.safetensors`
     - `checkpoints/vocab.txt`
   - `tts_MAC/models/vocos/` containing:
     - `config.yaml`
     - `pytorch_model.bin`

   *(Copy contents from your Hugging Face snapshot folders:*
   - `...\models--ai4bharat--IndicF5\snapshots\<hash>\*` -> `tts_MAC/models/indicf5/`
   - `...\models--charactr--vocos-mel-24khz\snapshots\<hash>\*` -> `tts_MAC/models/vocos/` *)*

2. **Hugging Face cache (`tts_MAC/hf_cache/hub/`)**:
   - Copy `models--ai4bharat--IndicF5` and `models--charactr--vocos-mel-24khz` from `~/.cache/huggingface/hub/` into `tts_MAC/hf_cache/hub/`.
   - When building via **GitHub Actions** (because GitHub rejects pushing >100 MB raw weight files directly in Git), the workflow automatically preloads `hf_cache/` onto the runner before packaging `BizVoiceTTS-Mac-arm64.pkg` so the target Mac Studio needs zero downloads.
