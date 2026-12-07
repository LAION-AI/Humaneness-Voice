# Scaling Plan: Large-Scale General-Purpose 50/50 Speech-DPO Dataset & LoRA for Humaneness Voice Large 1.7

This document summarizes the measured results from **Pilot A** (`1,000` diverse voices, `5,902` mined DPO pairs, archived at [`TTS-AGI/humaneness-large17-gp-dpo-pilot-1k`](https://huggingface.co/datasets/TTS-AGI/humaneness-large17-gp-dpo-pilot-1k)) and lays out the exact engineering plan to scale to a **6k–15k voice General-Purpose Speaker-Persistence + Anti-Cutoff/Anti-Babble LoRA**.

---

## 1. Empirical Baseline: What Pilot A Proved & What It Revealed

### Pilot A Setup
- **Voices:** 1,000 highest-DNSMOS (`mean 3.561`) diverse voices from [`laion/6k-diverse-reference-voices`](https://huggingface.co/datasets/laion/6k-diverse-reference-voices) (`en 619`, `de 300`, `nl 28`, `es 27`, `fr 26`; `5.32–14.50 s`, `-17 LUFS / -1 dBTP`).
- **Mining:** `2` batches × `8` candidates/batch (`16,000` takes in `1 h 41 m` on 1× RTX PRO 6000 Blackwell) → **`5,902` raw pairs** (`21 MB` as compact int16 MOSS-v2 codec tokens).
- **Balanced 50/50 Training (`5,668` pairs, 1 epoch, rank 32, `32.9 min`):**
  - 50% Speaker Consistency (`1,417` Easy + `1,417` Hard, **Channel-0 stop token masked**), `beta_audio = 2.0`.
  - 25% Anti-Cutoff (`1,417`) + 25% Anti-Babble (`1,417`), `beta_stop = 0.16`, `nll_weight = 0.25`, `peak_lr = 1.0e-5`.
  - Final training accuracy: `anti_cutoff = 97.32%`, `anti_babble = 98.52%`, `speaker_easy = 60.69%`, `speaker_hard = 56.95%`.

### Measured Transfer to 4 Completely Unseen Speakers (`de_male`, `de_female`, `en_male`, `en_female`)

| Mode | Model | `ref_cos` | `adj_min` | `cross_turn` | `WER` | `Tails OK` | `Extra Words` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `M4` Chorus N=4 + Prefix (CFG 1.0) | `base_large17` | 0.4313 | 0.6127 | 0.7865 | 0.0018 | 20/20 | 0 |
| `M4` Chorus N=4 + Prefix (CFG 1.0) | **`gp-dpo-epoch-1`** | **0.4432 (+0.012)** | **0.6403 (+0.028)** | **0.8026 (+0.016)** | **0.0000** | **20/20** | **0** |
| `M2` Direct Prefix+Codec (no Chorus) | `base_large17` | 0.3743 | 0.6685 | 0.6859 | 0.0500 | 19/20 | 0 |
| `M2` Direct Prefix+Codec (no Chorus) | **`gp-dpo-epoch-1`** | 0.3706 | 0.5991 | **0.7878 (+0.102)** | **0.0000** | **20/20** | **0** |
| `M1` Direct Calm (no Prefix, no Chorus) | `base_large17` | **0.4173** | 0.6201 | 0.7972 | **0.0000** | **20/20** | 0 |
| `M1` Direct Calm (no Prefix, no Chorus) | `gp-dpo-epoch-1` | 0.3658 | **0.6237** | **0.7986** | 0.0023 | 19/20 | 0 |
| `STRESS` 20 hard expressive prompts (no Chorus) | `gp-dpo-epoch-1` | 0.2971 | — | — | 0.0077 | **20/20 (0 cut / 0 babble)** | **0** |

### Four Exact Diagnostic Takeaways Driving the Scaling Plan
1. **Speaker axis was under-trained relative to the stop axis (`60.7%` vs `98.5%` train acc):** Because a single stop token has a much sharper logit gradient than 12 averaged audio codebooks over 80 frames, `beta_audio=2.0` + `1e-5` LR over 1 epoch only barely moved the audio margin (`+0.0086` easy / `+0.0044` hard).
2. **Real on-policy cutoff/babble yield was too low (`1` real cutoff + `27` real babbles out of 16,000 takes):** Calibrated short single-sentence prompts at `T=0.78` almost never fail, leaving >98% of length negatives as synthetic counterfactuals.
3. **`M1` single-take `ref_cos` slightly dipped (`0.417 → 0.366`) while `M4` Chorus rose (`0.431 → 0.443`):** Accepting `chosen` takes down to `cos_ref >= 0.22` (plus relying on a single ECAPA encoder) let medium-similarity takes enter the `chosen` pool and slightly pulled unguided single takes toward the dataset average.
4. **Non-English coverage (`de/es/fr/nl`) was thin outside German (`113–181` pairs each):** `laion/6k-diverse-reference-voices` is ~70% English / 8% German.

---

## 2. Two-Tier Scaling Plan for a Stronger General-Purpose DPO LoRA

### Tier 1 — Full 6k Single-GPU Overnight Dataset (`~32,000` Balanced DPO Pairs)
* **Compute:** 1× RTX PRO 6000 Blackwell (96 GB), **~12–14 h mining** + **~3 h training** (total storage **< 200 MB** as int16 codec tokens).
* **Voices:** All `6,064` voices from `laion/6k-diverse-reference-voices` (filtered to `DNSMOS >= 3.0`, duration `5.2–14.8 s`, `-17 LUFS / -1 dBTP`).
* **3 Parallel 8-Candidate Batches per Voice (`~145,000` takes total):**
  1. **Batch 1 — Calm & Multi-Length Reference Grounding (`CFG 1.0`, `T = 0.80`):** Randomly crop/use `5.5 s`, `9.0 s`, or `13.5 s` normalized reference per voice so the LoRA learns strong speaker lock even on short 5.5 s user uploads.
  2. **Batch 2 — `AssistantPrefix` Multi-Sentence & Cross-Style Recovery (`CFG 1.0` / `1.8`, `T = 0.80`):**
     - 60% same-style 2-sentence `AssistantPrefix` continuation (directly trains take-to-take continuity).
     - 40% **cross-style recovery** (`[shout]/[angry]/[sad]` → `[warm]/[neutral]` continuation with `AssistantPrefix`, directly solving post-scream speaker drift!).
  3. **Batch 3 — Intentional Cutoff & Babble Stress Mining (`T = 0.92`, `CFG 1.6–2.4`):**
     - Long 2–3 sentence blocks (`24–36` words), compound tongue-twisters, whispers, shouts, short 3-word exclamations, AND **deliberate duration-tag stress** (`0.84×` tight duration to induce real cutoffs, `1.22×` loose duration to induce real babbling!).
     - Expected yield: **2,000–4,000+ genuine on-policy `anti_cutoff_real` and `anti_babble_real` pairs** alongside exact counterfactuals.

### Tier 2 — 15,000-Voice Multilingual Flagship Dataset (`~60,000` Balanced DPO Pairs)
* **Compute:** 4× H100 / Blackwell GPUs (shard-parallel), **~9–12 h mining** + **~4 h training** (~450 MB codec tokens).
* **Multi-Source Voice Pool (true balance across all 5 Large 1.7 languages):**
  - `laion/6k-diverse-reference-voices` (`6,064` CC-BY-4.0 voices: diverse synthetic + Emilia EN/DE)
  - `facebook/multilingual_librispeech` (`~4,000` real human speakers across **German, Spanish, French, Dutch**, CC-BY-4.0)
  - `LibriTTS-R` / `VCTK` clean speakers (`~5,000` real studio English speakers, CC-BY-4.0)
  - **Target language mix:** `35% EN`, `20% DE`, `15% ES`, `15% FR`, `15% NL` (eliminating English dominance).

---

## 3. Scoring, Filtering & Training Upgrades (Fixing Every Pilot A Bottleneck)

### A. Dual-Encoder Consensus Scoring (Prevents Single-Encoder Reward Hacking)
- Score every candidate with **two independent speaker encoders**:
  - **ECAPA-TDNN** (`192-d`) + **WeSpeaker / WavLM-SV** (`256-d` or `512-d`).
  - `cos_ref_consensus = 0.5 * cos_ecapa + 0.5 * cos_wespeaker`
- **Strict `chosen` gate:**
  - `WER <= 0.03` (calm) / `<= 0.08` (expressive), `tail_ok == True`, `extra_words == 0`, `trailing_s <= 0.85 s`.
  - **Tighter speaker floor:** `cos_ref_consensus >= 0.35` (calm) / `>= 0.24` (expressive) AND `intra_cos >= 0.72` (eliminates the `M1` pull-toward-mean!).
  - **Acoustic consistency bonus:** Include `-0.03 * max(0, |dB_cand - dB_ref| - 2.0)` and F0 stability on `prefix_cont` batches.

### B. Curriculum Easy + Hard Speaker Mining & Real On-Policy Length Negatives
- **55% Speaker Consistency** (25% `speaker_easy` `margin >= 0.14` + 30% `speaker_hard` `0.06 <= margin < 0.14`, **Channel-0 stop head masked**).
- **22.5% Anti-Cutoff** (prioritize all `anti_cutoff_real` from Batch 3; supplement with exact-prefix counterfactuals cutting at `65%–92%` — including **last-word clipping**, not just mid-sentence cuts!).
- **22.5% Anti-Babble** (prioritize all `anti_babble_real` from Batch 3; supplement with same-voice appended babble of `8–40` frames, including **short 1-word extra bursts** as well as long overruns!).

### C. Decoupled Multi-Axis DPO Loss + Two-Round Online Iteration
- **Fix the Speaker-vs-Stop gradient imbalance seen in Pilot A:**
  - Speaker pairs: `beta_audio = 3.5`, loss weight `w_speaker = 1.5`, Channel 0 = `0.0`.
  - Cutoff/Babble pairs: `beta_stop = 0.14`, `beta_audio_len = 0.25`, loss weight `w_stop = 0.6` (prevents stop head from saturating at 99% while speaker margins are still small!).
  - SFT NLL anchor on `chosen`: `nll_weight = 0.22`.
  - **Rank 32 vs Rank 64 ablation**, `2` epochs, cosine LR (`peak_lr = 1.5e-5`, `effective_batch = 16`), **curriculum ordering** (first 30% steps emphasize `speaker_easy`, last 70% ramp up `speaker_hard` + `prefix_cont`).
- **Round 2 Online DPO (optional boost):**
  - Take the Round-1 GP-DPO checkpoint, re-mine `2,000` hardest voices (8 candidates/batch) to collect **on-policy Round-2 hard negatives**, and run `0.5` epoch of low-LR (`5e-6`) refinement.

---

## 4. Mandatory Release Gate (Before Publishing Any General-Purpose LoRA)

Every candidate checkpoint (`0.5 ep`, `1.0 ep`, `1.5 ep`, `2.0 ep`) must be evaluated on **100% unseen speakers across all 5 languages (10 speakers: 2 per language, male + female)** and pass ALL four gates vs unmodified Base Large 1.7:

1. **`M1` Direct Calm (no Chorus, no Prefix):** `ref_cos >= base`, `adj_min > base`, `WER <= base`, `0` extra words.
2. **`M2` Direct `AssistantPrefix` + `codec_prefix`:** `cross_turn > base + 0.05`, `WER < base`, `tails_ok >= 98%`.
3. **`M4` Chorus Search (`N=4`, CFG 1.0):** `ref_cos > base`, `adj_min > base`, `cross_turn > base`, `WER <= 0.002`, `0` fallbacks.
4. **50-Case Multilingual Cutoff/Babble Stress Suite (no Chorus — shouts, whispers, sad, angry, 3-word exclamations, 30-word compound paragraphs):** strictly lower `cutoff_rate` AND `babble_rate` than Base Large 1.7, plus blind human listening across all 5 languages verifying zero loss of acting expressiveness.
