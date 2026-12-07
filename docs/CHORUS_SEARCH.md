# Chorus Search — blockwise best-of-N for streaming speech

Robby samples four ways to say the next 800 ms of a line. It listens to each continuation in the context of what it has already generated, keeps the one that best follows the script and voice direction, and starts the next four continuations from that winner. The listener hears one continuous voice.

**Chorus Search** is the project name used in this guide. The descriptive term is *verifier-guided, blockwise best-of-N sampling with one surviving prefix*. Four is the sampling population. The retained beam width is one. A full-utterance best-of-four system makes its first choice after four complete takes. Here the choice recurs during synthesis, so a good opening from one draw can acquire a better ending from a later draw. Related work includes blockwise controlled decoding for text and inference-time verifier search for speech. [Mudgal et al., ICML 2024](https://proceedings.mlr.press/v235/mudgal24a.html) · [Ye et al., Llasa](https://arxiv.org/abs/2502.04128)

## Run the Small 1.1 Alpha reference

Use the Robby TTS worker for the exact `search_quality` behavior below. Its release ID is `small_rl`, the Small 1.1 Alpha RL r128 checkpoint at revision `182bc700cac29b2d69295a33398b13e1ca7fba69`. Run the worker in its speech environment with the reference voice, timestamped ASR, VoiceCLAP assets and ECAPA speaker service available. The Robby snapshot includes source and setup notes. Weights, the local profile catalog and recordings are separate assets. [Checkpoint](https://huggingface.co/laion/Humaneness-Voice-Small-1.1-Alpha-RL-r128-v1/tree/182bc700cac29b2d69295a33398b13e1ca7fba69) · [Worker setup and dependencies][setup] · [ASR worker][asr-worker] · [Speaker worker][speaker-worker]

From a checkout of the pinned implementation, this runs the regression tests and a paired request against a ready local speech worker. The benchmark writes each emitted WAV, timings, candidate scores and recognition evidence to `logs/candidate-search/chorus-check/` under `robby/voice-assistant/`. To exercise a known installation, run the benchmark on the worker host after `/api/state` reports `ready=true` and `busy=false`.

```sh
git clone https://github.com/christophschuhmann/cartoon-face-generator.git
cd cartoon-face-generator
git checkout --detach 901489b709d16a070bb1ee689556ebde088b38c9
cd robby/voice-assistant
(cd tts-runtime/humaneness-small && python -m unittest test_asr_chunk_search test_quality_chunk_search)
curl -fsS http://127.0.0.1:8792/api/state
python candidate_search_benchmark.py --label chorus-check \
  --modes single search_quality --prompts negation --seeds 777 778 779
```

The client posts JSON to `/api/turn` and consumes server-sent events. Below is a request using the same profile and search settings. For your own reference, upload one clean speaker clip through `/api/reference?slot=A`, retain the session cookie, use `"voice_mode":"custom"` with the returned `reference_id`, and omit `voice_profile`. Use the reference that actually conditions the generator as the speaker scoring target. [Runnable benchmark client][bench] · [Reference upload and session handling](PLAYGROUND_API.md)

```json
{
  "model": "small_rl",
  "input_mode": "manual",
  "format": "structured",
  "message": "GENERAL: Gentle, natural conversation.\nSCRIPT:\n(gently) Bitte öffne die Tür nicht. Warte hier, bis ich wieder zurück bin.",
  "language": "de",
  "generation": "search_quality",
  "n": 1,
  "search_n": 4,
  "batch_size": 4,
  "search_chunk_frames": 10,
  "search_seconds": 30,
  "temperature": 0.8,
  "guidance": 2.0,
  "seed": 777,
  "voice_mode": "profile",
  "voice_profile": "emolia_c1699",
  "dynamic_reference": false,
  "voice_conversion": false,
  "speaker_steering": false,
  "streaming": true,
  "live_only": true,
  "stream_transport": "pcm_f32"
}
```

Here `n: 1` requests one final performance and `search_n: 4` sets the number of children per decision. The Robby endpoint accepts search populations of 1, 3 or 4. Ten acoustic frames give 800 ms of generated speech, and twenty give 1,600 ms. A playback chunk can be shorter when the final word of a block still needs evidence. Read each `audio_chunk.pcm_f32` as Base64-encoded little-endian float32 mono at 48 kHz. Inspect the terminal `result.live_stream` for `end_verified`, `ordered_target_words` and `emitted_seconds`. Handle an `error` event even if the HTTP status was 200. [Request schema and event producer][handler]

## How one decision works

1. **Generate.** Pack the script, acting direction and fixed speaker reference into one model with N batch rows. Sample independently from the shared prefix. Each acoustic frame contains 12 codebook entries and represents 80 ms. Keep each row's codec running across blocks.
2. **Listen.** Decode the new audio for each row and append it to the common history. Transcribe the candidates together with word timestamps. Ignore the last 100 ms of unfinished speech when deciding which words are stable. For long utterances, start from the latest 12 seconds, extend back for a three-word overlap, and cap a decode at 27 seconds. Merge with the winning transcript history. This bounds repeated ASR work.
3. **Rank.** Compare the recognized words with the intended spoken text. Performance directions belong to the style scorer. Use the ordered-prefix rule and the reward below to select one row.
4. **Commit and fork.** Keep the winner's audio and synthesis state. Publish audio supported by the ordered word evidence. Copy the winning state to all child rows and sample again. An ASR error can hold back good audio. A pronunciation accepted in an earlier round can no longer be revised once played.

```python
# Pseudocode. Each batch contains independent random draws from one winning prefix.
while generation_budget_remains:
    children = sample_and_decode_block(batch, frames=10)
    scores = score_accumulated_audio(children, target_words, style, reference_voice)
    winner = min(range(len(children)), key=lambda i: (
        scores[i].terminal and not scores[i].complete,
        -scores[i].ordered_words,
        -scores[i].reward,
        scores[i].prefix_wer,
        i,
    ))
    commit_winner_and_release_supported_pcm(children[winner], scores[winner])
    if end_of_generation:
        process_final_word_evidence_even_if_no_new_pcm()
        break
    batch = fork_winning_state(children[winner], copies=len(children))
```

Fork the conditional transformer KV rows **and** the unconditional rows when classifier-free guidance is active. Apply the same parent indices to masks, next model input, acoustic code history, finished flags, PCM history and per-row streaming codec tensors. Carry the winner's ASR history and opening anchor forward. Child rows need independent writable buffers and fresh random draws. Reinitializing the codec at each boundary loses its acoustic history. With captured CUDA graphs, copy into the preallocated cache and codec tensors so their addresses stay valid. [Generator and state reordering][generator] · [ASR history and audio release][alignment]

## Exact reward and word ordering

Let the recognized words be H and the expected words be T. On a partial take choose the target prefix T[:k] with the smallest word edit count against H (insertions, deletions and substitutions each cost one). Ties favor a length closest to the length of H, then the longer prefix. At end of generation use the entire target. Divide the edit count by max(1, k). This *prefix WER* avoids penalizing words still ahead in the script. It can exceed one.

```python
gate = 1 - clip(prefix_wer, 0, 1)
style01 = clip((voiceclap_cosine + 1) / 2, 0, 1)
speaker01 = clip((ecapa_cosine + 1) / 2, 0, 1)
reward = gate * (0.40 * style01 + 0.60 * speaker01)
```

“Inverse WER” here means the bounded complement above. A perfect transcript gets a gate of one and WER of one or more gets zero. VoiceCLAP compares the centered candidate audio embedding to the requested speaking style. ECAPA compares the candidate voice with a cached 192-dimensional embedding of the conditioning reference. For these two quality scores the worker uses up to the latest 15 seconds of candidate audio, resampled to 16 kHz. ASR and VoiceCLAP process candidates in batches. This worker calls ECAPA once per candidate. [Reward implementation][quality]

The scalar reward breaks ties **after** script progress. First deprioritize terminal candidates with missing words. Next prefer the longest contiguous recognized opening at an original written-word boundary. Then maximize reward, then minimize prefix WER. For example, with “Please do **not** open it”, hearing “please do open it” cannot take credit for the words after the missing “not”. At equal progress, a candidate with WER 0.25, style 0.80 and speaker 0.90 gets 0.645. A candidate with the same WER, style 0.95 and speaker 0.60 gets 0.555. A stalled or silent row may score well against an empty prefix, which is why the ordered-word count matters. [Ranking][quality] · [Ordered word matching][boundaries]

**Earlier Studio recipes.** The Studio score without reference identity used the same WER gate times `0.50 × style01 + 0.25 × clip(genuineness/6, 0, 1) + 0.25 × clip(blend/10, 0, 1)`. Enabling reference identity with its default weight replaces that blend with the 40/60 style–speaker mixture when the identity score is available. Robby's older ASR-only mode used `(matched_words − 2 × edit_errors) / target_words`. For a speaker-only ablation, keep the same word-order rules and substitute `gate × speaker01` for the quality reward. Label this as a separate experiment. [Studio scorer](../playground/runtime/search_scoring.py) · [Studio identity weighting](../playground/runtime/speaker_reward.py)

## What the listener actually hears

Selection and playback use different boundaries. The selected branch may already have generated a partial word. Robby buffers that audio, starts near the recognized opening with a 100-ms fade-in, and releases through the latest confirmed word. It reuses the candidate ASR timestamps for playback. Once all target words have been recognized it keeps the natural tail through EOS or the configured generation limit. This protects final syllables and can also let a trailing sound through. The EOS step can supply better alignment even when it adds zero audio. If the script remains incomplete, the caller can retry the exact unheard suffix without repeating released words. [Streaming committer][alignment] · [Recovery behavior][notes]

## Using Humaneness Voice Large 1.7

There are two useful starting points. **For an existing Large block-search baseline**, the Voice Acting Playground exposes `model: "large17"`, `generation: "search_winner"`, `search_n: 4`, `search_chunk_frames: 10`, `streaming: true`, `live_only: false`, and `speaker: {"method":"ecapa","weight":0.6}`. Select the Large checkpoint through the model selector first, set a reference, disable voice conversion for the comparison, and consume the Playground's `search_chunk` events. This path uses the Studio scorer and its own playback cutoff. The Studio can also keep two surviving hypotheses via `search_beam`, in which case only their common acoustic-token prefix is safe to play before the final choice. [Playground API](PLAYGROUND_API.md) · [Large engine](../playground/runtime/large17_engine.py) · [Large 1.7 checkpoint](https://huggingface.co/laion/Humaneness-Voice-Large-1.7)

**For production Large 1.7 ordered Chorus Search & speaker persistence (December 2026 update)**, the full Large 1.7 `speaker_wer` Chorus implementation has been validated on both **unmodified Base Large 1.7 (zero LoRA)** across four speakers and live streaming Robby deployments (no voice conversion). Reference implementation: [`experiments/large17-speaker-persistence/reference_code/chorus_large17.py`](../experiments/large17-speaker-persistence/reference_code/chorus_large17.py) · [Full Speaker Persistence Guide](SPEAKER_PERSISTENCE_LARGE17.md).

### Continuity-aware `speaker_wer` reward for Large 1.7

To prevent subtle take-to-take timbre, pitch, or loudness jumps across multi-sentence turns without post-hoc voice conversion, Large 1.7 Chorus Search extends the basic ECAPA reference score with three short-term anchors and four acoustic continuity penalties:

```python
# Multi-anchor speaker score (ECAPA 192-d cosine against 16 kHz candidate audio):
#   same-style continuation:  0.25 * ref + 0.40 * prev_take + 0.20 * turn_first + 0.15 * session_anchor
#   cross-style transition:   0.45 * ref + 0.15 * prev_take + 0.20 * turn_first + 0.20 * session_anchor
# Same-style acoustic penalties (subtracted from voice_score, floored at 0):
#   - RMS jump > 1.5 dB:               up to -0.24
#   - Spectral centroid jump > 110 Hz: up to -0.20
#   - Calm F0 pitch jump > 1.8 st:     up to -0.18  (neutral/warm)
#   - Intra-take timbre drift (<0.72): up to -0.20  (first 2 s vs last 2 s on takes >= 4 s)
reward = (1 - clip(prefix_wer, 0, 1)) * max(0.0, voice_score - penalty)
```

Key Large 1.7 production additions verified in live benchmarks:

1. **Ranking order (`selection_key`):** Deprioritize incomplete terminal branches first, then high-WER branches (`prefix_wer > 0.18`, relaxed to `0.28` for expressive `shout`/`angry`/`whisper`/`sad` takes where ASR noise is naturally higher), then stalled rows (`ordered_words == 0` at `>= 2.2 s`), and rank live valid candidates **primarily by `-reward`** rather than raw word speed (which previously favored rushed, brighter off-timbre candidates).
2. **Stop-head stabilization (`STOP_TEMPERATURE = 0.25`):** Sample the binary stop-or-continue token at `text_temperature = 0.25` inside Chorus while keeping calm audio sampling at `0.66` (`0.72` for expressive styles). This eliminates random mid-sentence premature EOS.
3. **Compound-aware & phonetic fuzzy ASR alignment:** Merge split German compounds (`merge_german_compounds`) and rescue single-slot phonetic ASR quirks (`"Waldpfad" → "Waldpad"`, `"weckst" → "wächst"`) via `_rescue_fuzzy_matches`, while **strictly rejecting clipped word prefixes** (`"Roll"` never matches `"Roller"`).
4. **Energy-valley tail trimming (`_valley_tail_cap`):** On verified EOS, preserve natural final-consonant decay (`+0.10..0.55 s`) while scanning 20 ms RMS frames for a ≥ 60 ms silence valley (`rms < 0.018`) followed by a new vocal spike (`rms > 0.055`), trimming post-EOS extra babble cleanly with a 25 ms fade-out.
5. **Verified `AssistantPrefix` + `codec_prefix` (never dual-reference splicing):** Combine Chorus with `AssistantPrefix` (`CONTINUATION_FRAMES = 185`, `TOTAL_ASSISTANT_MAX_FRAMES = 275`) and 25-frame `codec_prefix` priming. Never concatenate `recent_voice` onto an existing conditioning reference (`C12` dual-reference chimera failure), and never chain unverified `AssistantPrefix` without Chorus on an unadapted base model.
6. **Blackwell CUDA graph synchronization:** Keep `engine.fast.graph_limit >= 32` and `HVS_SEMANTIC_BANKS >= 12`, and call `torch.cuda.synchronize()` before creating/evicting `SemanticBank` CUDA graphs or capturing a new decode graph to prevent async `CUDA_ERROR_ILLEGAL_ADDRESS`.

### Measured Large 1.7 Chorus Search Results (RTX PRO 6000 Blackwell, BF16)

**Base Humaneness Voice Large 1.7 (ZERO LoRA, 4-speaker mean on `9s_norm` references — DE male, DE female, EN male, EN female; Turn 1 5 sentences + Turn 2 4 sentences):**

| Mode | `ref_cos_mean` | `ref_cos_min` | `adj_mean` | `adj_min` | `cross_turn` | `WER` | `Tails OK` | `Fallbacks` | `RTF` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive Direct (`CFG 2.0, T=0.80`) | 0.3856 | 0.2968 | 0.6186 | 0.5322 | 0.7529 | 0.0235 | 19/20 | 0 | 0.212 |
| Calm Prompt Direct (`CFG 1.0, T=0.66`, no prefix) | 0.4173 | 0.3498 | 0.6623 | 0.6201 | **0.7972** | **0.0000** | **20/20** | 0 | **0.193** |
| **Chorus Search N=4 + Prefix + Codec (`CFG 1.0, T=0.66`)** | 0.4313 | 0.3354 | 0.6997 | 0.6127 | 0.7865 | 0.0018 | **20/20** | **0** | 0.819 |
| **Chorus Search N=4 + Prefix + Codec (`CFG 1.5, T=0.66`)** | **0.4491** | **0.3539** | **0.7364** | **0.6847** | 0.7665 | 0.0036 | **20/20** | **0** | 0.874 |

**Live Robby WebSocket 8-scenario suite (`Large 1.7 + Thorsten v3-prefix LoRA + 8.86 s normalized reference`, Chorus `N=4`, no voice conversion, [`live_after_v4.json`](../experiments/large17-speaker-persistence/measurements/live_after_v4.json)):**
- **`8/8` complete endings**, **`0` unverified takes**, **`mean_wer = 0.0113`** (`5/8` scenarios at `0.000` WER), **non-shout `AdjMin mean = 0.748` / worst-case `0.661`**, `04_fixed_5s_neutral` **`AdjMed 0.903 / AllMin 0.519 / WER 0.000 / 0 fallbacks`**, `check_joins.py sentence_join median 0.538` (`0` fallbacks).
- Full experiment protocols & scripts: [Large 1.7 Speaker Persistence Guide](SPEAKER_PERSISTENCE_LARGE17.md) · [`experiments/large17-speaker-persistence/`](../experiments/large17-speaker-persistence/README.md).

## What we measured

On December 6, 2026 the paired command above ran on the two-RTX-3090 Robby workstation with Small RL resident and the four-row search already warm. Each row below is one local HTTP request. Time to first PCM starts when the client sends the request and ends when it receives the first audio event. Wall time includes the remaining generation and scoring. Real-time factor (RTF) is wall seconds divided by emitted audio seconds.

| Mode | Seed | First PCM | Wall time | Emitted audio | RTF |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single + parallel ASR | 777 | 1,024 ms | 1.028 s | 4.88 s | 0.21 |
| Single + parallel ASR | 778 | 579 ms | 0.584 s | 5.06 s | 0.12 |
| Single + parallel ASR | 779 | 533 ms | 0.537 s | 4.72 s | 0.11 |
| Chorus Search, N=4 | 777 | 453 ms | 2.704 s | 4.90 s | 0.55 |
| Chorus Search, N=4 | 778 | 810 ms | 2.607 s | 4.66 s | 0.56 |
| Chorus Search, N=4 | 779 | 435 ms | 2.620 s | 4.72 s | 0.56 |

All three search runs confirmed 12 ordered words, including “nicht”, through their own scorer. Each returned natural-tail playback with the separate post-check disabled. Candidate scoring took 1.39–1.41 s per search request and TTS plus codec took 1.06–1.12 s of device time. These six requests on one text establish that the example runs. Estimating a quality gain requires held-out scripts and independent scoring. Cold graph capture and competition for the GPU can change the timing substantially. [Earlier cold and warm runs, plus an independent transcript check][notes]

For a transfer or a quality claim, use the same scripts, fixed reference clips and seeds across all modes. Include names, negations, repeated words, contractions and long lines. Score **the PCM the listener actually received** using a different ASR, count lost openings and endings, and blind-listen for speaker likeness, acting and audible joins. Log cold and warm first PCM, total wall time, emitted duration, scorer time and peak VRAM separately. This reveals where another candidate or a longer block earns its cost.

[setup]: https://github.com/christophschuhmann/cartoon-face-generator/blob/901489b709d16a070bb1ee689556ebde088b38c9/robby/voice-assistant/tts-runtime/README.md
[asr-worker]: https://github.com/christophschuhmann/cartoon-face-generator/blob/901489b709d16a070bb1ee689556ebde088b38c9/robby/voice-assistant/photon_asr_worker.py
[speaker-worker]: https://github.com/christophschuhmann/cartoon-face-generator/blob/901489b709d16a070bb1ee689556ebde088b38c9/robby/voice-assistant/ecapa_gpu_worker.py
[bench]: https://github.com/christophschuhmann/cartoon-face-generator/blob/901489b709d16a070bb1ee689556ebde088b38c9/robby/voice-assistant/candidate_search_benchmark.py
[handler]: https://github.com/christophschuhmann/cartoon-face-generator/blob/901489b709d16a070bb1ee689556ebde088b38c9/robby/voice-assistant/tts-runtime/humaneness-small/small_app.py
[generator]: https://github.com/christophschuhmann/cartoon-face-generator/blob/901489b709d16a070bb1ee689556ebde088b38c9/robby/voice-assistant/tts-runtime/humaneness-small/beam_search.py
[alignment]: https://github.com/christophschuhmann/cartoon-face-generator/blob/901489b709d16a070bb1ee689556ebde088b38c9/robby/voice-assistant/tts-runtime/humaneness-small/asr_chunk_search.py
[quality]: https://github.com/christophschuhmann/cartoon-face-generator/blob/901489b709d16a070bb1ee689556ebde088b38c9/robby/voice-assistant/tts-runtime/humaneness-small/quality_chunk_search.py
[boundaries]: https://github.com/christophschuhmann/cartoon-face-generator/blob/901489b709d16a070bb1ee689556ebde088b38c9/robby/voice-assistant/tts-runtime/humaneness-small/streaming_boundaries.py
[notes]: https://github.com/christophschuhmann/cartoon-face-generator/blob/901489b709d16a070bb1ee689556ebde088b38c9/robby/voice-assistant/STREAMING_BEST_OF_N.md
