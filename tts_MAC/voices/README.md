# Custom Voice Reference Folder (`voices/`)

Drop custom `.wav` clips here for **zero-shot AI4Bharat IndicF5 voice cloning** (no server restart needed).

## How to add a voice
1. Record or export a clean **5–12 second** reference clip (minimal background noise) as `<voice_name>.wav` (e.g., `agent_hindi.wav` or `default.wav`).
2. Create a matching UTF-8 text file `<voice_name>.txt` in this same folder containing the **exact transcript** of what is spoken in the `.wav` file.
   - Alternative: configure `"ref_text"` under `"indicf5.voices.<voice_name>"` inside `tts_config.json`.

## Selecting voices
- **Default clone:** name it `default.wav` + `default.txt` (matches `"default_voice": "default"` in `tts_config.json`).
- **Auto language prefix match:** name files `hi_<name>.wav` / `hi_<name>.txt` or `en_<name>.wav` / `en_<name>.txt`.
- **Per-extension voice:** set `"provider": "indicf5"` and `"voice": "<voice_name>"` under `"extensions.<ext>"` in `tts_config.json`.

## Installed Mac location (`.pkg`)
When installed via `BizVoiceTTS-Mac-arm64.pkg`, this folder lives at:
`/Library/Application Support/BizVoiceTTS/voices/`
Upgrading the `.pkg` **preserves** your `.wav` and `.txt` files here automatically.
