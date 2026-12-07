# Thorsten German Native LoRA for Humaneness Voice Large 1.7 (`v3-prefix-epoch-2`)

This directory contains the verified best German speaker LoRA for **[Humaneness Voice Large 1.7](https://huggingface.co/laion/Humaneness-Voice-Large-1.7)**, trained with **Prefix-Conditioned Continuation SFT** (`1,400` single takes + `1,200` `AssistantPrefix` continuation pairs, 65% conditioned on the normalized 8.86 s reference) starting from the filtered 6.11 h Thorsten v2 corpus.

## Contents

| File | Description |
| --- | --- |
| `v3-prefix-epoch-2.safetensors` | Native Humaneness rank-32 FP32 LoRA (`91.9 MiB`, 146 semantic + local attention layers) |
| `contract.json` | Exact base revision pin (`80973b899d203ecce852298e71ed7a3ecf11ac8d`) and training hyperparameters |
| `thorsten-reference-8s.wav` | Normalized `8.86 s` (`110` frames, `-17 LUFS / -1 dBTP`, 48 kHz mono) CC0 Thorsten reference |
| `voice_adapter.py` | Standalone native loader that validates metadata and merges the LoRA into the in-memory BF16 model |

## Compatibility & Licensing

- **Required base checkpoint:** `laion/Humaneness-Voice-Large-1.7` at exact revision `80973b899d203ecce852298e71ed7a3ecf11ac8d`.
- **Format:** Native `humaneness-native-lora` (`a`/`b` FP32 tensors), **not** Hugging Face PEFT. Never stack this on Small RL or Large 1.5/1.6.
- **License:** Base Large 1.7 weights are CC BY 4.0; the Thorsten reference audio (`thorsten-reference-8s.wav`) is derived from [Thorsten-Voice](https://github.com/thorstenMueller/Thorsten-Voice) (CC0 1.0).

## Quick Start: Standalone Python Inference

```python
from pathlib import Path
import soundfile as sf
from large17_engine import Large17Engine
from prompting import build
from voice_adapter import apply_native_adapter

BASE_REV = "80973b899d203ecce852298e71ed7a3ecf11ac8d"
ADAPTER_DIR = Path("adapters/thorsten-large17-v3-prefix")

# 1. Load Humaneness Voice Large 1.7 and merge the native Thorsten LoRA in memory
engine = Large17Engine()
info = apply_native_adapter(
    engine.model,
    ADAPTER_DIR / "v3-prefix-epoch-2.safetensors",
    BASE_REV,
)
print("Loaded adapter:", info)

# 2. Prepare a calm German prompt (CFG 1.0, T=0.66 gives maximum consistency)
text = (
    "Am frühen Morgen liegt noch ein feiner Nebel über den kleinen Gassen der Altstadt. "
    "In der Bäckerei an der Ecke riecht es schon nach warmem Brot und frischem Kaffee."
)
prompt = (
    "GENERAL: Use the same speaker as the reference audio. Preserve that speaker's voice identity. "
    "Warm, gentle, attentive conversation with one close listener. Clean close-mic studio acoustics. "
    "Maintain the exact same resonant vocal timbre, steady volume, and smooth unhurried flow throughout.\n"
    "SCRIPT:\n"
    "(Warm, soft, grounded conversational delivery with steady breath.) "
    "[5.90 seconds duration] Am frühen Morgen liegt noch ein feiner Nebel über den kleinen Gassen der Altstadt.\n"
    "(Continue seamlessly in the exact same warm, resonant voice and relaxed cadence.) "
    "[5.40 seconds duration] In der Bäckerei an der Ecke riecht es schon nach warmem Brot und frischem Kaffee."
)
spec = build({"text": text, "script": text, "general": ""}, "structured", "de", seconds=11.3, literal=prompt, reference_identity=True)

# 3. Synthesize WITH the 8.86 s normalized reference (recommended for maximum persistence)
#    or pass reference_path=None for standalone zero-reference Thorsten output.
chunks = []
engine.generate(
    spec,
    streaming=True,
    guidance=1.0,
    temperature=0.66,
    reference_path=ADAPTER_DIR / "thorsten-reference-8s.wav",
    on_audio=lambda w: (chunks.append(w.copy()), False)[1],
)
import numpy as np
sf.write("thorsten_out.wav", np.concatenate(chunks), 48000)
```

## Quick Start: Robby / Live Streaming Deployment

Set the adapter and 8.86 s reference via environment variables (or systemd drop-in):

```ini
[Service]
Environment=ROBBY_LARGE17_LORA=/path/to/adapters/thorsten-large17-v3-prefix/v3-prefix-epoch-2.safetensors
Environment=ROBBY_TTS_REFERENCE=/path/to/adapters/thorsten-large17-v3-prefix/thorsten-reference-8s.wav
Environment=ROBBY_CHORUS=1 ROBBY_CHORUS_REWARD=speaker_wer
Environment=ROBBY_CODEC_PRIME=1 ROBBY_CHORUS_CONTINUITY=1 ROBBY_TURN_VOICE_ANCHOR=1
Environment=ROBBY_PRELOAD_CONVERTER=0 ROBBY_CONVERTER_DEFAULT=0
```

## Measured Performance (`v3-prefix-epoch-2` + `thorsten-reference-8s.wav`, No Voice Conversion)

- **Held-out multilingual evaluation (`evaluation_v3_summary.json`, without Chorus):**
  - With-ref: **`0.000` WER**, `8/8` complete tails, **`0` extra words**, `cos_ref_8s = 0.1881`, `pairwise = 0.3276`.
  - No-ref: **`0.000` WER**, `8/8` complete tails, **`0` extra words**, `cos_ref_8s = 0.1689`.
- **Live 8-scenario Robby streaming benchmark (`live_after_v4.json`, with Chorus Search, no VC):**
  - **`8/8` complete endings**, **`0` unverified takes**, **`mean_wer = 0.0113`** (-63% vs v2), **non-shout `AdjMin mean = 0.748` / worst-case `0.661`**, `04_fixed_5s_neutral` **`AdjMed 0.903 / AllMin 0.519 / WER 0.000 / 0 fallbacks`**.
- Full training & evaluation protocols: [`experiments/large17-speaker-persistence/`](../../experiments/large17-speaker-persistence/README.md).
