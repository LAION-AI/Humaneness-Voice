# Small Acting on Apple Silicon

Generate one 48 kHz mono WAV on a Mac with MLX. This standalone example targets **Small Acting, step 1725**. It uses the published checkpoint with BF16 inference and the original FP32 MOSS Audio Tokenizer v2 weights through MLX-Audio. It does not run Hub Python code or change the server environment.

## Run

From this directory on Apple Silicon, use a separate Python 3.12 environment. Allow about 11 GiB for model data plus space for packages. The setup uses curl and verifies each file against a pinned SHA-256 digest.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python assets.py weights
```

After setup, synthesis runs offline. Use a fresh output filename for each run.

```sh
python generate.py --weights weights \
  --text 'We finally made it home.' \
  --instruction 'GENERAL: relieved and warm, natural close-mic speech.\nSCRIPT:\n(relieved, exhaling) [2.7 seconds duration] We finally made it home.' \
  --alias Alice --frames 34 --seed 777 --output home.wav
```

Keep the transcript in `--text` and acting directions in `--instruction`. Language defaults to English. Use `--language de` for German. The frame count is a target at 12.5 frames per second (2–500). The binary stop head can end early. The example warns if generation hits the target plus 45 frames. Peaks above full scale are attenuated before PCM24 export.

With no alias, the prompt uses `None` in the reference field. Passing `--alias Alice` explicitly inserts `Speaker: Alice`. The [published launcher](https://huggingface.co/laion/Humaneness-Voice-Small-Acting/blob/95d0bff7da24729d5a7c9c9d88986d52ed8c939c/infer.py) edits message content, while the [direct processor](https://huggingface.co/laion/Humaneness-Voice-Small-Acting/blob/95d0bff7da24729d5a7c9c9d88986d52ed8c939c/assets/sft3/processing_moss_tts.py) appears to reconstruct the no-audio field separately. Exact alias behavior and speaker identity across scripts are unverified. Reference recordings and streaming are out of scope.

Sampling uses temperature 1, top-k 50 and top-p 0.95 for audio codes. Use `--greedy` for argmax decisions. A fixed seed supports repeat runs on the same stack. Different runtimes can sample different codes.

## Verify

```sh
# Six checks without weights or network access
python -m unittest -v checks
# Verify local files, then include checkpoint and waveform checks
python assets.py weights --check-only
SMALL_ACTING_WEIGHTS="$PWD/weights" python -m unittest -v checks
```

Tests exercise prompt fields, stop behavior, sampling, input validation, file integrity and both rotary layouts. Checkpoint tests check the first stop logits and all twelve codebook rankings against an independent FP32 calculation for one fixed history. They also compare cached decoding against full prefixes with fixed audio histories and validate a generated waveform. These checks do not establish CUDA parity. Listen for omissions, repetitions and changes in expressiveness before using the audio.

## Attribution

Independent MLX adaptation of [LAION Humaneness Voice Small Acting](https://huggingface.co/laion/Humaneness-Voice-Small-Acting/tree/95d0bff7da24729d5a7c9c9d88986d52ed8c939c) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Adapted the Small projection layers, tied audio heads, prompt packing and generation loop. The frozen training score conditioner is unused. The [OpenMOSS codec](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-v2/tree/f6e20e543b33d2c252a7ef71bdf8aa71e5ff9169) is distributed separately under Apache 2.0. [MLX-Audio](https://github.com/Neywa-Labs/mlx-audio/tree/v0.6.13) provides the codec runtime under MIT.
