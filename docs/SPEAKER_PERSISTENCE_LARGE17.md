# Speaker Persistence & Voice Consistency for Humaneness Voice Large 1.7

This guide documents measured, reproducible techniques for keeping a **single, stable speaker identity** across long multi-sentence responses, multi-turn conversations, and expressive mood transitions on **[Humaneness Voice Large 1.7](https://huggingface.co/laion/Humaneness-Voice-Large-1.7)** (`revision 80973b899d203ecce852298e71ed7a3ecf11ac8d`), **without requiring post-hoc voice conversion**.

It covers two complementary tracks:

1. **Base Model (Zero LoRA — Works for Any Speaker):** Reference audio length & loudness normalization, calm prompting & CFG/temperature calibration, `AssistantPrefix` + `codec_prefix` continuation, and **Chorus Search (`N=4`)** verified across four diverse open-license speakers (German & English, male & female).
2. **Optional Speaker Specialization (Native LoRA):** Prefix-conditioned continuation SFT (`v3-prefix-epoch-2`) and 3-axis Joint DPO (`speaker + anti_cutoff + anti_babble`), plus the ready-to-use **[Thorsten German LoRA](../adapters/thorsten-large17-v3-prefix/README.md)**.

All raw JSON measurements, scripts, and experiment protocols are archived in [`experiments/large17-speaker-persistence/`](../experiments/large17-speaker-persistence/README.md).

---

## 1. Quick-Start Recommendations (Base Model, No Adapter)

| Goal | Recommended Base Large 1.7 Recipe | Measured 4-Speaker Mean (No LoRA) | On-Device RTF |
| --- | --- | --- | ---: |
| **Lowest latency, zero search overhead** (`M1`) | **9–14.5 s `-17 LUFS / -1 dBTP`** single-speaker reference + explicit speaker-identity line in `GENERAL` + calm close-mic multi-line `SCRIPT` + **CFG 1.0**, **T = 0.66**, no blind prefix chaining | `ref_cos 0.417` (`min 0.350`), `adj_min 0.620`, `cross_turn 0.797`, `F0 jump 1.08 st`, **`WER 0.000`** | **0.193** |
| **Highest speaker persistence & zero drift** (`M5` / `M4`) | Same reference & prompt + **`AssistantPrefix`** (`185` / `275` frames) + **`codec_prefix`** (`25` frames) + **Chorus Search (`N=4`, 800 ms blocks, `speaker_wer` + turn/session anchors + acoustic penalties, `STOP_TEMP=0.25`)** at **CFG 1.5** (or **CFG 1.0** for lower compute) | **`ref_cos 0.449`** (`min 0.354`), **`adj_mean 0.736`**, **`adj_min 0.685`**, `20/20` complete endings, `0` fallbacks (`WER 0.004`) | **0.819–0.874** |

---

## 2. Base-Model Study: Reference Audio Length & Loudness (No LoRA)

Large 1.7 accepts **63–187 reference frames (5.04–14.96 seconds)** at 12.5 Hz. Using clips near the 5-second floor or with low/uncalibrated loudness is one of the largest avoidable sources of speaker drift and word errors.

We benchmarked **four distinct open-license human speakers** on unmodified **Base Large 1.7 (zero LoRA)** across 5 reference variants (Turn 1: 5 sentences across 3 takes; Turn 2: 4 sentences across 2 takes; evaluated against each speaker's canonical 9 s normalized reference via ECAPA cosine similarity and Parakeet Ultra ASR):

- `de_male_thorsten` — German male studio narrator (Thorsten CC0)
- `de_female_mls` — German female audiobook narrator (MLS `spk 8125`, CC-BY-4.0)
- `en_male_libri` — English male audiobook narrator (LibriSpeech `spk 1272`, CC-BY-4.0)
- `en_female_libri` — English female audiobook narrator (LibriSpeech `spk 3575`, CC-BY-4.0)

### 4-Speaker Mean: Reference Length & Normalization (`Part A`)

| Reference Variant | Duration Range | Loudness | `ref_cos_mean` | `ref_cos_min` | `adj_mean` | `adj_min` | `cross_turn_cos` | `mean_wer` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `5s_raw` | 5.18–6.08 s | Raw original | 0.2863 | 0.1254 | 0.4913 | 0.2377 | 0.6104 | 0.1468 |
| `5s_norm` | 5.18–6.08 s | `-17 LUFS / -1 dBTP` | 0.3250 | 0.2186 | **0.6782** | **0.5799** | 0.7248 | 0.0107 |
| `9s_raw` | 7.94–9.39 s | Raw original | 0.3307 | 0.2082 | 0.5887 | 0.5328 | **0.7343** | **0.0023** |
| `9s_norm` | 7.94–9.39 s | `-17 LUFS / -1 dBTP` | 0.3616 | 0.2219 | 0.6466 | 0.4955 | 0.6859 | 0.0500 |
| **`14s_norm`** | **13.08–14.83 s** | **`-17 LUFS / -1 dBTP`** | **0.4098** | **0.3125** | 0.6446 | 0.5158 | 0.7145 | 0.0227 |

### Key Takeaways on Reference Preparation

1. **Normalize every reference clip to `-17 LUFS / -1 dBTP`, 48 kHz mono:**
   ```bash
   ffmpeg -y -i input.wav -af "loudnorm=I=-17:TP=-1.0:LRA=7" -ar 48000 -ac 1 reference-norm.wav
   ```
   On 5 s clips alone, loudness normalization raised worst-case adjacent consistency (`adj_min`) by **+0.342** (`0.238 → 0.580`), raised worst-case speaker retention (`ref_cos_min`) by **+0.093**, and cut WER by **93%** (`14.7% → 1.1%`).
2. **Use 9–14.5 seconds of clean, complete sentences (never a 5.0 s edge clip):**
   Moving from `5s_raw` → `9s_norm` → `14s_norm` monotonically increased true speaker identity (`ref_cos_mean`: `0.286 → 0.362 → 0.410`, **+0.124**) and raised worst-case `ref_cos_min` from `0.125 → 0.313` (**+0.187**). Always cut at clean silence boundaries so the reference never ends mid-word.
3. **Never concatenate two unrelated recordings into the reference buffer:**
   Splicing a recent generated clip onto the conditioning reference (`recent_voice` + `reference`) creates a dual-speaker chimera that causes severe pitch/timbre jumps (up to 10.9 semitones in live Robby tests) and degrades reference similarity (`ref_cos_mean` drops from `0.417` in `M1` to `0.375` in `M3`).

---

## 3. Base-Model Study: Prompting, Continuation & Chorus Search (No LoRA)

Holding the reference fixed at `9s_norm` across all four speakers on pure Base Large 1.7 (zero LoRA), we compared six inference strategies (`Part B`, [`base_model_summary.json`](../experiments/large17-speaker-persistence/measurements/base_model_summary.json)):

| Method (4-Speaker Mean on `9s_norm`) | `ref_cos_mean` | `ref_cos_min` | `adj_mean` | `adj_min` | `all_min` | `cross_turn` | `F0 max jump` | `WER` | `Tails OK` | `RTF` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M0_naive_cfg20` (CFG 2.0, T=0.80, plain prompt, no prefix) | 0.3856 | 0.2968 | 0.6186 | 0.5322 | 0.4664 | 0.7529 | 3.74 st | 0.0235 | 19/20 | 0.212 |
| **`M1_calm_prompt_cfg10`** (CFG 1.0, T=0.66, ID prompt + multi-line SCRIPT, no prefix) | 0.4173 | 0.3498 | 0.6623 | 0.6201 | **0.5071** | **0.7972** | **1.08 st** | **0.0000** | **20/20** | **0.193** |
| `M2_prefix_codec_cfg10` (Direct + unverified `AssistantPrefix` + `codec_prefix`) | 0.3616 | 0.2219 | 0.6466 | 0.4955 | 0.3669 | 0.6859 | 2.77 st | 0.0500 | 19/20 | 0.198 |
| `M3_dual_ref_chimera` (Direct + `recent_voice` spliced onto reference) | 0.3751 | 0.2700 | 0.6664 | 0.6134 | 0.4969 | 0.7545 | 3.14 st | 0.0000 | **20/20** | 0.194 |
| **`M4_chorus_n4_cfg10`** (**Chorus N=4** + `AssistantPrefix` + `codec_prefix`, CFG 1.0) | 0.4313 | 0.3354 | 0.6997 | 0.6127 | 0.4901 | 0.7865 | 3.25 st | 0.0018 | **20/20** | 0.819 |
| **`M5_chorus_n4_cfg15`** (**Chorus N=4** + `AssistantPrefix` + `codec_prefix`, **CFG 1.5**) | **0.4491** | **0.3539** | **0.7364** | **0.6847** | 0.5035 | 0.7665 | 3.05 st | 0.0036 | **20/20** | 0.874 |

### Critical Findings for Base Large 1.7

1. **Calm prompting + CFG 1.0 + T = 0.66 (`M1`) beats naive CFG 2.0 (`M0`) on every single axis at zero extra cost:**
   - Include an explicit speaker-identity directive at the start of `GENERAL:` in **both** the conditional and neutral prompts:
     ```text
     GENERAL: Use the same speaker as the reference audio. Preserve that speaker's voice identity. Warm, gentle, attentive conversation with one close listener. Clean close-mic studio acoustics. Maintain the exact same resonant vocal timbre, steady volume, and smooth unhurried flow throughout without wavering.
     SCRIPT:
     (Warm, soft, grounded conversational delivery with steady breath.) [4.10 seconds duration] First sentence here.
     (Continue seamlessly in the exact same warm, resonant voice and relaxed cadence.) [4.45 seconds duration] Second sentence here.
     ```
   - Lowering calm temperature from `0.80` → `0.66` and using `CFG 1.0` dropped cross-take pitch jumps from `3.74 st` to **`1.08 st`**, achieved **`0.0000` WER (20/20 complete)**, and raised `ref_cos_mean` from `0.386` → **`0.417`**.
2. **Never use unverified `AssistantPrefix` chaining without Chorus (`M2` failure mode):**
   - Feeding generated acoustic codes back as `AssistantPrefix` without blockwise verification can **compound a single bad draw** into all subsequent takes (e.g. on `en_male_libri`, one drifted Take 1 dragged `adj_min` down to `0.027` and `WER` to `0.200`).
   - Pairing `AssistantPrefix` + `codec_prefix` with **Chorus Search (`M4` / `M5`)** completely eliminates drift compounding: on that exact same `en_male_libri` speaker, Chorus lifted `adj_min` from `0.027 → 0.680` (**+0.653**), `ref_cos_mean` from `0.248 → 0.379`, and dropped WER from `0.200 → 0.007`!
3. **Chorus Search (`N=4`) + `AssistantPrefix` + `codec_prefix` (`M5` / `M4`) delivers peak speaker persistence on Base Large 1.7:**
   - **`M5` (CFG 1.5, T=0.66)** achieved the highest overall speaker retention (**`ref_cos_mean = 0.449`, `ref_cos_min = 0.354`**) and strongest take-to-take continuity (**`adj_mean = 0.736`, `adj_min = 0.685`**, `20/20` complete endings, `0` fallbacks). On German female (`de_female_mls`) it reached **`ref_cos_mean = 0.599`** without any fine-tuning.
   - **`M4` (CFG 1.0, T=0.66)** avoids the unconditional CFG pass (`nb=1`, 4 semantic rows instead of 8), runs slightly faster (`RTF 0.819`), and achieves the highest cross-turn Chorus score (`0.787`) and lowest Chorus WER (`0.0018`).
   - Combining **`14s_norm`** with `M4`/`M5` further strengthens reference grounding.

---

## 4. Production Rules: Avoiding Cutoffs, Extra Babble & Expressive Collapses

These failure modes appeared during live streaming and were solved systematically (all reference implementations are in [`experiments/large17-speaker-persistence/reference_code/`](../experiments/large17-speaker-persistence/reference_code/)):

1. **Never pass ALL-CAPS text to Large 1.7 (especially for `[shout]` / `[angry]`):**
   - Continuous uppercase German (`"STOPPT SOFORT DIE MASCHINE!"`, `"WARMLUFT-ABENDE!"`) fragments the Qwen/Large tokenizer into English/acronym subwords, causing gibberish pronunciation and 30–50% sentence cutoffs.
   - **Fix:** Forbid ALL-CAPS in the director LLM prompt *and* apply programmatic sentence-case normalization (`normalize_tts_case()` in [`performance_large17.py`](../experiments/large17-speaker-persistence/reference_code/performance_large17.py)) while preserving real acronyms (`ICE`, `NRW`, `USA`, `GPU`).
2. **Keep `[shout]` / `[angry]` takes ≤ 16 words (< 10 s) and give duration breathing room (`1.30×`):**
   - Screamed vowels stretch ~1.3× longer than neutral speech. Gluing 25–32 shouted words into one take pushes past Chorus's 12 s ASR window and causes premature EOS or mid-word fallback chops.
   - Calm takes (`neutral` / `warm`) work best coalesced up to **2 sentences / ≤ 26 words**, staying comfortably inside `CONTINUATION_FRAMES = 185` / `TOTAL_ASSISTANT_MAX_FRAMES = 275`.
3. **Stabilize the binary stop head inside Chorus (`STOP_TEMPERATURE = 0.25`):**
   - Sampling the binary stop-or-continue token at `text_temperature = 1.0` causes random mid-sentence premature EOS on expressive lines. Lowering `text_temperature` to `0.25` inside Chorus eliminates random stop flips without changing audio sampling diversity.
4. **Use German-phonetic fuzzy ASR alignment + energy-valley tail trimming:**
   - Screamed/whispered speech increases ASR noise (`"Waldpfad" → "Waldpad"`, `"weckst" → "wächst"`). Phonetically tolerant alignment (`_rescue_fuzzy_matches` in [`chorus_large17.py`](../experiments/large17-speaker-persistence/reference_code/chorus_large17.py)) prevents false mid-word fallbacks while strictly rejecting clipped prefixes (`"Roll"` ≠ `"Roller"`).
   - `_valley_tail_cap()` preserves natural final-consonant decay while cutting off post-EOS extra babble bursts that appear after a ≥ 60 ms silence valley (`rms < 0.018` followed by a new burst `> 0.055`).
5. **Synchronize CUDA graph bank creation/eviction on Blackwell GPUs (`sm_120`):**
   - Evicting `SemanticBank` or `FastGenerator` CUDA graphs asynchronously under load can trigger sticky `CUDA_ERROR_ILLEGAL_ADDRESS`. Keep `engine.fast.graph_limit >= 32`, `HVS_SEMANTIC_BANKS >= 12`, call `torch.cuda.synchronize()` before graph capture/eviction, and exit-on-sticky-CUDA-error so systemd restarts cleanly.

---

## 5. Optional Speaker Specialization: Native LoRA Training (Thorsten Case Study)

When you need **zero-reference identity** or maximum studio consistency for a dedicated persona, a native rank-32 LoRA on top of Large 1.7 (`146` semantic + local attention modules, ~91.9 MiB) stacks cleanly with Chorus Search.

### What Worked (and What Didn't) Across v1 → v3 + DPO

| Stage | Dataset & Objective | Key Finding |
| --- | --- | --- |
| **v1 SFT** | 2,800 synthetic takes (1 epoch) | Good baseline, occasional multi-sentence break on sentence 4. |
| **v2 SFT (`epoch-4`)** | 3,365 ASR+speaker-filtered takes (6.11 h, `mean_wer=0.0054`) | Big jump in live consistency (`04_fixed_5s_neutral AdjMin 0.812`). |
| **v2 DPO (`dpo-epoch-2`)** | 117 same-prompt pairs mined from 2,025 rejected takes (speaker + intra-sample stability) | Highest `no-ref pairwise` (`0.342`), halved tongue-twister WER, but unmasked channel-0 stop token caused slight early endings without Chorus. |
| **v3 Prefix-SFT (`v3-prefix-epoch-2`, LIVE winner)** | **1,400 single + 1,200 `AssistantPrefix` continuation pairs** (65% with 8.86 s ref, 2 epochs) | **`0.000` WER & `0` extra words on both with-ref and no-ref holdout**, highest `shout_recover` & `sad_kuschel` speaker similarity (`ref8s 0.228`), live 8-scenario benchmark **`mean_wer 0.0113` (-63%), Chorus fallbacks `3` (down from `8`), non-shout `AdjMin mean 0.748 / min 0.661`**. |
| **v3 3-Axis Joint DPO (`v3-joint-dpo-epoch-1`)** | 117 audio-only speaker pairs (stop masked) + 130 anti-cutoff + 130 anti-babble pairs | Boosted direct 5-sentence `story_5s_warm adj_min` to **`0.626`** (+0.166 vs v2) in epoch 1, but epoch 2 over-penalized EOS (`11` extra words) and epoch 1 still clipped quiet whispered endings without Chorus. |

See [`adapters/thorsten-large17-v3-prefix/README.md`](../adapters/thorsten-large17-v3-prefix/README.md) for download and usage instructions for `v3-prefix-epoch-2.safetensors`.
