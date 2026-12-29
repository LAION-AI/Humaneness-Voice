# Humaneness Voice 1.8 Streaming (GRPO v4) — Production & Expressive Prompting Guide

> **Model:** [`laion/Humaneness-Voice-1.8-Streaming-GRPO-v4-FullFT`](https://huggingface.co/laion/Humaneness-Voice-1.8-Streaming-GRPO-v4-FullFT) (`hv18_interleaved_stream_v1`)  
> **Live Engine:** [`hv18_streaming.py`](hv18_streaming.py) · **LLM Prompt & Grammar:** [`performance.py`](performance.py) · **40-Emotion Recipes:** [`assets/large17_recipes.json`](assets/large17_recipes.json)

This guide summarizes our empirically verified production best practices and ablation breakthroughs for getting **studio-grade aesthetics (`PQ 7.75–8.05`), rock-solid speaker consistency (`WSpk 0.80–0.89`), near-zero WER (`0.0–0.7%`), and cinema-grade emotional realism** (desperate sobbing, full-throated screaming, uncontrollable giggling/laughing, startled terror, and all 40 emotions) out of **Humaneness Voice 1.8 Streaming GRPO v4** in a live LLM voice agent.

---

## 1. The 5 Core Production Rules (Proven by 4-Phase Ablations)

| Pillar | What Fails | Winning Production Recipe | Measured Gain |
|---|---|---|---|
| **1. Codec Streaming** | Stateless overlap decode (`stride=4, tail=3`) resets MOSS-v2 KV every 320 ms → audible 3 Hz warble | **Per-session stateful `StreamingCodec`** (`_init_streaming_state(1)` + `_decode_frame`, 3fr TTFB then 6fr batches) | `corr_vs_full 0.072 → 0.99996`, **`WSpk +0.203`**, **`PQ +0.15`**, **`Qz +0.33`** |
| **2. Text Chunking** | Mid-sentence 4-word splits (`"Nummer \| sieben"`) cause pitch drops and choppy cadence | **Sentence-preserving chunking:** Chunk 0 flushes at sentence end or comma `>= 6w`; Chunks `1+` stay **whole sentences** (except `[very_fast]` coalescing short exclamations) | **`ChMin 0.494 → 0.775`**, `Intra 0.94 → 0.96`, `WER → 0.0–0.7%` |
| **3. Ref Placement & Sliding Window** | In-stream `DUAL` with a fast news-reader ref pulls cadence into rushed reading (`17.6 c/s`) | **Header-Only `<VOICE_REF>` + Sliding Window `W=2`** (`P5`) | Best `PQ` (`7.65–7.90`), lowest drift (`-0.058`), fastest `xRT` (`1.95×`) |
| **4. Dynamic `GENERAL:` + Rotating Per-Chunk Cues** | Clinical narrator `GENERAL:` (*"clear articulation, steady volume"*) flattens emotion; empty `GENERAL=""` decays on 10× angry turns | **Hybrid `ROBBY_HV18_GENERAL_MODE=dynamic`:** `GENERAL=""` (Mode 4) for calm everyday chat; **vocal-physics `GENERAL:` refreshed every `W=2` chunks & on every style switch** for expressive emotions + **fresh rotating English inline cues on EVERY chunk** | Calm chat `PQ 7.85+`; 10× angry stays hot to Sentence 10 (`-17.8 → -14.4 dB`, `Gen 4.22`) |
| **5. Adaptive Expressive Tiers** | Fixed `CFG=2.0` + 8s calm reference suppresses raw screaming, sobbing, and laughing | **3-tier adaptive `(CFG, Temp, RefLen)`** + **in-place mid-sentence vocal bursts** (never split a sentence before `[sob]`/`[giggle]`/`[gasp]`) | Crying **`EmoZ +4.26`** (`PQ 7.86`), Screaming **`Anger +6.25`** (`PQ 7.90`), Shock **`PQ 8.05`**, all **`0.0% WER`** |

---

## 2. Adaptive Expressive Tiers (`expressive_profile_for`)

Calm studio reference clips (like `thorsten-reference-8s.wav`) carry strong acoustic gravity toward polite, composed reading. Scaling `CFG`, `temperature`, and `<VOICE_REF>` slice length dynamically by emotional intensity preserves rock-solid speaker identity in normal chat while letting extreme emotions erupt naturally:

| Tier | Trigger Styles / Bursts | `GENERAL:` | `<VOICE_REF>` | `cfg_scale` | `temperature` | Target Feel |
|---|---|---|---|---:|---:|---|
| **Tier 0 · Calm** | `neutral`, `warm`, `conversational`, `casual`, `storytelling`, `news`, `narration`, `technical`, `monotone`, `contentment`, `interest`, `concentration` (`pace=normal`) | `""` *(Mode 4 omitted)* | Full `8–15 s` | `2.0` | `0.76` | Silky, warm, natural everyday human speech (`14.5–15.5 c/s`, `PQ 7.80–7.90`) |
| **Tier 1 · Moderate Expressive / Pace** | `formal`, `informal`, `slurred`, `whisper`, `asmr`, `relieved`, `teasing`, `playful`, `intoxicated`, `dramatic`, `exhausted`, or explicit `[fast]`/`[slow]`/`[very_fast]`/`[very_slow]` | Dynamic vocal-physics `GENERAL:` refreshed every `W=2` | `5.04 s` (`63 fr`; full ref for `formal`/`authoritative`) | `2.2` | `0.78` | Crisp style contrast, clear breathing & articulation |
| **Tier 2 · Peak Expressive** | `crying`, `distress`, `sad`, `fear`, `angry`, `rant`, `pain`, `helplessness`, `amused`, `surprised`, `ecstasy`, `elation`, `disgust`, `cartoon`, or bursts `[sob]`, `[sniffle]`, `[giggle]`, `[laugh]`, `[gasp]` | Dynamic vocal-physics `GENERAL:` refreshed every `W=2` | `5.04 s` (`63 fr`) | `2.5` | `0.80` | Real choked sobbing, trembling fear, infectious laughing through words |
| **Tier 3 · Full-Lungs Roar** | `shout` or `[scream]` | Full-throated roaring vocal-physics `GENERAL:` | `3.20 s` (`40 fr`) | `2.6` | `0.82` | True hoarse, straining, full-volume screaming (`Anger +6.25`, `PQ 7.90`, `0% WER`) |

---

## 3. Vocal-Production Physics: How to Prompt Extreme Emotions

> **Golden Rule:** Always write inline `(...)` cues and `GENERAL:` in **English** even for German dialogue (German inline cues cause ~10.5% WER because the model occasionally reads cue words aloud). Describe **physical vocal anatomy** (breath support, vocal fold tension, throat constriction, cracking pitch, airflow) rather than vague adjectives like *"very emotional"*.

### 3.1 Desperate Crying & Sobbing (`[crying]` + `[sob]` / `[sniffle]`)
- **LLM output:** `[crying] Bitte, [sob] geh jetzt nicht einfach weg, ich halte das wirklich nicht mehr aus! Es tut so unglaublich weh, [sniffle] bitte lass mich jetzt nicht allein!`
- **Rendered HV 1.8 chunk:** `(desperate choked sob, voice cracking and trembling uncontrollably in tears, gasping for air between broken words) Bitte, (choked wet trembling sob) geh jetzt nicht einfach weg, ich halte das wirklich nicht mehr aus!`
- **Key trick:** Never use *"restrained"* in sob labels, and keep `[sob]` / `[sniffle]` **inside the same sentence chunk** (do NOT split the sentence at the burst!).

### 3.2 Full-Throated Screaming & Fury (`[shout]` + `[scream]` / `[angry]` / `[rant]`)
- **LLM output:** `[shout] [scream] Hör sofort auf damit! Lass endlich die Finger davon! [rant] Jeden verdammten Tag derselbe Mist!`
- **Rendered HV 1.8 chunk:** `(screaming at the top of his lungs, hoarse roaring furious shouting, maximum vocal volume and force) (sharp intense scream) Hör sofort auf damit! Lass endlich die Finger davon!`
- **Key trick:** Leading with the official `(sharp intense scream)` burst + `3.2 s` `<VOICE_REF>` + `CFG=2.6` lifts EARS Anger from `+1.16` to **`+6.25`** (`+5.09 σ`) with `0.0% WER`! Always write spoken text in normal German casing (never ALL-CAPS).

### 3.3 Natural Giggling & Uncontrollable Laughing (`[amused]` / `[ecstasy]` + `[giggle]` / `[laugh]` / `[chuckle]`)
- **LLM output:** `[amused] [giggle] Nein, warte mal, [laugh] das hast du jetzt nicht wirklich vor allen Leuten gesagt?!`
- **Key trick:** Place `[giggle]` / `[chuckle]` / `[laugh]` **both** at chunk start and between clauses so laughter naturally bleeds right through the spoken words.

### 3.4 Startled Shock & Terror (`[fear]` / `[surprised]` + `[gasp]`)
- **LLM output:** `[fear] [gasp] Oh Gott, was war das gerade?! Da bewegt sich wirklich jemand hinter der Tür, [gasp] und die Klinke drückt sich runter!`
- **Key trick:** Combine `(sharp startled terrified gasp)` with tight, brittle, high-tension throat physics and shallow panicked breaths.

---

## 4. 5-Level Pace Control (Strictly User-Gated)

Pace tags are gated by `allowed_paces_for_user(user_text)` in [`performance.py`](performance.py) so Robby never randomly speeds up or slows down unless asked:

| Tag | Target Speed | HV 1.8 Rendering Strategy | Verified Live Result |
|---|---:|---|---|
| `[very_slow]` | `~8.0 c/s` | Slow-motion cue + native HV 1.8 duration hint `len / 8.0 s` | `8.1 c/s` velvety slow-motion |
| `[slow]` | `~10.5 c/s` | Calm deliberate cue + native HV 1.8 duration hint `len / 10.5 s` | `10.8 c/s`, `0.0% WER` |
| `[normal]` *(default)* | `~14.5–15.5 c/s` | **NO duration tag** — natural prosody flows freely | `14.5–15.5 c/s`, `PQ 7.85+` |
| `[fast]` | `~18.0 c/s` | Brisk energetic cue + dynamic `GENERAL:` (no duration clamp) | `18.3 c/s`, `PQ 7.73–7.93` |
| `[very_fast]` | `~18–23 c/s` | Blazing rapid-fire cue + short-exclamation coalescing + `len / 22.0 s` hint | `18.3+ c/s` crisp rapid-fire |

---

## 5. Complete Tag Reference (40 Emotions · 18 Styles · 22 Vocal Bursts)

- **All 40 Emo-Taxonomy Emotions:** `affection`, `amused`, `angry`, `awe`, `bitterness`, `concentration`, `confusion`, `contemplation`, `contempt`, `contentment`, `disappointment`, `disgust`, `distress`, `doubt`, `ecstasy`, `elation`, `embarrassment`, `exhausted`, `fear`, `gratitude`, `helplessness`, `hope`, `impatient`, `infatuation`, `interest`, `intoxicated`, `jealousy`, `longing`, `lust`, `malice`, `numbness`, `pain`, `pride`, `relieved`, `sad`, `shame`, `sourness`, `surprised`, `teasing`, `triumph`.
- **All 18 Speaking Styles:** `asmr`, `authoritative`, `cartoon`, `casual`, `conversational`, `crying`, `dramatic`, `formal`, `informal`, `monotone`, `narration`, `news`, `playful`, `rant`, `shout`, `slurred`, `storytelling`, `technical`, `whisper` *(plus `warm` / `neutral`)*.
- **All 22 Vocal Bursts (usable at start OR mid-sentence!):** `chuckle`, `laugh`, `giggle`, `gasp`, `sigh`, `relief_sigh`, `exasperated_sigh`, `sob`, `sniffle`, `scream`, `yawn`, `groan`, `exhausted_groan`, `ahem`, `hum`, `soft_hum`, `panting`, `heavy_breathing`, `deep_breath`, `mumble`, `grunt`, `pause`.
- **Unconditional CFG Branch:** Always strip `(...)` and `[...]` from `clean_text` and set `uncond_empty_lang=True` (`LANGUAGE: ` empty in uncond prefix), matching `eval_hv18_v4_complete.py`. Always send `TEXT_FINAL` (`151661`) + `final_stop_thresh = 0.65` on the terminal chunk.
