# Humaneness Voice 1.8 Streaming GRPO v4 on Apple Silicon

This standalone example runs the original FullFT speech weights in BF16 with MLX. It takes a transcript and acting directions separately. It can write a complete WAV or accept text incrementally and emit 48 kHz mono PCM. It runs one turn at a time and leaves the server unchanged.

## Setup

Use an Apple Silicon Mac with Metal, Python 3.12 and curl. Run the following from `examples/mlx_hv18`. Allow about 16 GiB for the main data files and 2 GiB more for optional transcription and search. Tests on an M5 Max with 64 GiB used roughly 16–19 GiB of peak MLX allocations on short examples. Full history grows with the turn.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v selftest
python assets.py
```

The tests run without weights and skip one tokenizer check until setup finishes. The downloader checks SHA-256 against pinned revisions. It fails on a mismatched file. Move the damaged file aside before retrying. Set `HV18_WEIGHTS` in the shell before setup to use another directory. All scripts default to `weights/` beside this file. Inference reads local data files without executing checkpoint Python.

## Generate speech

Choose fresh output names. The following command creates a synthetic reference for the other examples.

```sh
python generate.py baseline --text 'We finally made it home.' \
  --instruction 'Warm, natural adult voice.' --cue relieved \
  --seed 777 --output home.wav
```

Baseline mode decodes one complete utterance to a mono PCM24 WAV. Use `--text-file` for UTF-8 input. Languages are `en`, `de`, `es`, `fr` and `nl`. Use `--instruction` for general direction and a short `--cue` for delivery. Keep cues brief because the model can speak lengthy instructions aloud.

## Stream one turn

Send one JSON object per line on stdin. Each line commits a phrase. The last phrase needs `"final":true`, which ends the turn without waiting for EOF.

```sh
python generate.py stream --jsonl --pcm --output scene.wav > scene.raw <<'TEXT'
{"text":"Do you see that light?","style":"curious"}
{"text":"I think they found us!","style":"relieved","pace":"fast","final":true}
TEXT
```

Read stdout continuously while writing stdin. Each block contains signed 16-bit little-endian mono samples at 48 kHz without a header. Diagnostics go to stderr. Specify either `--pcm`, `--output` or both. An interrupted turn can leave partial audio. The default `--first 3 --stride 6` emits 240 ms of audio first and up to 480 ms per later block. These are buffer sizes, independent of wall-clock latency.

Without `--jsonl`, stream mode accepts plain UTF-8 from stdin, `--text` or `--text-file`. Its simple splitter waits for the next word or EOF before committing a sentence and may split long clauses. Prefer JSON lines for exact boundaries. The speech model retains two completed phrases by default. The codec retains its own state when the text history rolls over.

```sh
printf '%s' 'Wir sind endlich zu Hause. Das Licht ist noch an.' | \
  python generate.py stream --language de --cue 'leise und erleichtert' --output german.wav
```

## References and acting

Use recordings you have permission to use. Supply a clean 1–15 second mono or stereo clip with `--reference-wav`. Without a recording, the model generates a synthetic voice. A fixed seed cannot guarantee identity across different scripts.

| `--placement` | Conditioning |
| --- | --- |
| `header` | Reference in the user header. Default for single takes. |
| `in-stream` | Reference transcript and audio as a completed assistant phrase. |
| `dual` | Both placements. Default for Chorus Search. |

The prior phrase stays in the prefix and never enters the output decoder. For in-stream and dual references, supply the exact `--reference-text` or install the optional scorers for local transcription in the requested language.

```sh
python generate.py stream --placement in-stream --reference-wav home.wav \
  --reference-text 'We finally made it home.' --adaptive \
  --text '[fear] Are you sure? [elation] [giggle] Are you sure?' --output acting.wav
```

Use `--adaptive` for inline tags, or set `style`, `pace` and `effect` in JSON events. Styles and paces persist until changed. Effects apply once. Put style and pace tags at phrase starts. Adaptive profiles adjust guidance, temperature, general direction and header reference length. By default, the neutral guidance branch and word scoring see the clean words. Run `python generate.py stream --help` for choices.

## Optional contrastive acting

Use `--contrastive` in stream mode to enable adaptive directions and the three controls from [LAION’s v4 acting update](https://github.com/LAION-AI/Humaneness-Voice/commit/07605a7840a6c7dd5b92d3c2353f2ffc9d6868ac). The opposing prompts and profile settings come from LAION. The MLX implementation retains this example’s positive cues and reference layouts.

```sh
python generate.py stream --contrastive --placement dual --reference-wav home.wav \
  --reference-text 'We finally made it home.' --metadata \
  --text '[whisper] Can you hear me? [shout] I am over here!' --output change.wav
```

- Strong directions such as whisper and shout use an opposing prompt in the comparison branch with up to 100 frames of the voice reference. The selected placement controls the positive branch. Without a reference the comparison stays neutral. With `--cfg 1` there is only one branch.
- The stop decision uses guidance up to 2.0. Audio sampling keeps the selected strength, for example 2.9 for a shout.
- Abrupt transitions clear previous generated phrases and their attention caches before sampling. This also applies with `--window 0`. The voice reference and continuous audio decoder survive. Shouting and anger share a regime, so switching between them retains history.

Chorus scores only the spoken words. Inspect `bucket`, `negative`, `stop_cfg` and `pivot` in the metadata for each phrase. Delivery and word accuracy can vary. Use `--adaptive` alone for the original behavior.

## Optional Chorus Search

```sh
python assets.py --with-search
python generate.py stream --reference-wav home.wav --chorus 4 \
  --text 'I knew you would come back.' --metadata --output chorus.wav
```

Chorus generates two to four candidates sequentially per phrase. **It waits for a complete phrase before emitting audio.** Use the default single take for incremental output during synthesis. Four candidates use temperatures 0.68, 0.72, 0.76 and 0.82 at the default settings. The ranking multiplies speaker similarity (70% EARS identity cosine and 30% timbre cosine) by one minus Whisper word error rate. Only the winner's language and codec state survives. Search rejects silent, truncated and entirely mismatched takes and fails if none qualify. ASR errors can influence selection.

Search defaults to full history. Set `--window 2` for bounded history. Check frame-limit warnings and split long lines. The optional JSON sidecar retains audio codes, directions, candidate transcripts and scores. Treat it as sensitive and omit `--metadata` for long streams. Candidate indices start at zero.

## Verification

```sh
python assets.py --check-only
python -m unittest -v selftest
python checks.py
python integration.py
# After installing optional scorer data
python assets.py --with-search --check-only
python integration.py --with-search
python integration.py --contrastive
```

The numerical check compares a fixed first frame and forced code history with NumPy FP32. The pipe test waits for PCM before sending the last phrase. The integration checks also compare single-event codes and waveforms. The optional test synthesizes a reference, runs two Chorus decisions and independently replays the winners through a fresh streaming decoder. Sampling can vary across hardware and versions.

## Attribution

Independent MLX adaptation of work by LAION e.V. and Humaneness Labs under [CC BY 4.0](../../LICENSE). The [v4 FullFT release](https://huggingface.co/laion/Humaneness-Voice-1.8-Streaming-GRPO-v4-FullFT/tree/ce9c153494cc2e1c37977c2d8efea74d41e6c2c6), [streaming reference](../../experiments/large17-speaker-persistence/reference_code/hv18_streaming.py), [reference placement](https://huggingface.co/laion/Humaneness-Voice-1.8-Streaming-GRPO-v2-FullFT/blob/d1e4afaa58620ed13cb876d51fb059b77e99575f/inference_code/ref_history_infer.py) and [evaluation recipes](https://huggingface.co/laion/Humaneness-Voice-1.8-Streaming-GRPO-v4-FullFT/blob/ce9c153494cc2e1c37977c2d8efea74d41e6c2c6/training_code/eval_hv18_v4_complete.py) inform this implementation. Changes include native MLX inference, separate guidance caches, a single prior reference event, original acting cues and sequential candidate evaluation.

The [OpenMOSS Audio Tokenizer v2](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-v2/tree/f6e20e543b33d2c252a7ef71bdf8aa71e5ff9169) (Apache 2.0) runs through [MLX-Audio](https://github.com/Neywa-Labs/mlx-audio/tree/v0.6.13) (MIT). Search uses the pinned decoder's internal cache layout. Recheck branch isolation before upgrading. Optional local scoring uses [Humaneness EARS Medium](https://huggingface.co/laion/humaneness-ears-base-medium/tree/818506970d93c809a3295a0a02c40dee8ff2bfc3) (CC BY 4.0) and [Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo/tree/41f01f3fe87f28c78e2fbf8b568835947dd65ed9) (MIT). Model weights are distributed separately.
