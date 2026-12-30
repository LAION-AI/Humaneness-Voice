# Humaneness Voice 1.8 Streaming (GRPO v4) — Production & Extreme Acting Prompting Guide

> **Model:** [`laion/Humaneness-Voice-1.8-Streaming-GRPO-v4-FullFT`](https://huggingface.co/laion/Humaneness-Voice-1.8-Streaming-GRPO-v4-FullFT) (`hv18_interleaved_stream_v1`)  
> **Live Engine:** [`hv18_streaming.py`](hv18_streaming.py) · **LLM Prompt & Grammar:** [`performance.py`](performance.py) · **40-Emotion Recipes:** [`assets/large17_recipes.json`](assets/large17_recipes.json)

This guide summarizes our empirically verified production best practices and EARS-Medium ablation breakthroughs for getting **studio-grade aesthetics (`PQ 7.6–8.05`), rock-solid speaker consistency (`WSpk 0.80–0.89`), near-zero WER (`0.0–0.7%`), and cinema-grade extreme acting** (aggressive full-lungs screaming, devastated sobbing, ultra-quiet voiceless whispering, abrupt loud startled shrieks followed by organic trembling breathing recovery, uncontrollable laughing, and all 40 emotions) out of **Humaneness Voice 1.8 Streaming GRPO v4** — while keeping normal everyday chat warm, calm, and completely un-overacted.

---

## 1. The 7 Core Production Rules (Proven by Multi-Phase & EARS-Medium Ablations)

| Pillar | What Fails | Winning Production Recipe | Measured Gain |
|---|---|---|---|
| **1. Codec Streaming** | Stateless overlap decode (`stride=4, tail=3`) resets MOSS-v2 KV every 320 ms → audible 3 Hz warble | **Per-session stateful `StreamingCodec`** (`_init_streaming_state(1)` + `_decode_frame`, 3fr TTFB then 6fr batches) | `corr_vs_full 0.072 → 0.99996`, **`WSpk +0.203`**, **`PQ +0.15`**, **`Qz +0.33`** |
| **2. Text Chunking** | Mid-sentence 4-word splits (`"Nummer \| sieben"`) cause pitch drops and choppy cadence | **Sentence-preserving chunking:** Chunk 0 flushes at sentence end or comma `>= 6w`; Chunks `1+` stay **whole sentences** (except `[very_fast]` coalescing short exclamations) | **`ChMin 0.494 → 0.775`**, `Intra 0.94 → 0.96`, `WER → 0.0–0.7%` |
| **3. Ref Placement & Sliding Window** | In-stream `DUAL` with a fast news-reader ref pulls cadence into rushed reading (`17.6 c/s`) | **Header-Only `<VOICE_REF>` + Sliding Window `W=2`** (`P5`) | Best `PQ` (`7.65–7.90`), lowest drift (`-0.058`), fastest `xRT` (`1.95–3.0×`) |
| **4. Dynamic `GENERAL:` + Rotating Per-Chunk Cues** | Clinical narrator `GENERAL:` flattens emotion; empty `GENERAL=""` decays on 10× angry turns | **Hybrid `ROBBY_HV18_GENERAL_MODE=dynamic`:** `GENERAL=""` (Mode 4) for calm everyday chat; **vocal-physics `GENERAL:` refreshed every `W=2` chunks & on style switches** + **fresh rotating English inline cues on EVERY chunk** | Calm chat `PQ 7.85+`; 10× angry stays hot to Sentence 10 (`-17.8 → -14.4 dB`, `Gen 4.22`) |
| **5. Style-Specific Contrastive Negative Prompting (`B=2`, Zero Extra Latency!)** | Standard empty `uncond` (`ref=None`) amplifies the calm studio `<VOICE_REF>` equally with the acting cue → screaming/whispering stay moderate | For intense acting tiers ONLY, put **`<VOICE_REF>` + an acoustically OPPOSITE `GENERAL:` & inline cue** into the `B=2` unconditional branch (`contrastive_profile_for`) | Screaming **`+8.8 dB` (`Anger +7.16`, `Tension +3.83`)**, Whisper **`-28.9..-30.5 dB` (`WHIS +0.96`)**, Crying **`Pain +4.91`, `PQ 7.86`**, all **`0% WER`** |
| **6. Stop-Head CFG Cap (`<= 2.0`) + Timed Bursts** | High acting CFG (`2.6–2.9`) on the binary stop head causes premature EOS when `cond` has a burst that `uncond` omits | Cap stop-head CFG at **`min(cfg_scale, 2.0)`** while audio codebooks get full `cfg_scale`; keep mid-sentence bursts **in-place** & attach natural durations (`0.65–0.95 s`) to `[scream]`, `[shriek]`, `[sob]`, `[deep_breath]`, `[relief_sigh]` | Eliminates truncation at high contrastive CFG; gives full raw shrieks & deep calming breaths |
| **7. KV-History Emotional Pivot Flush** | Keeping calm Chunk 0 audio in `W=2` KV cache drags an abrupt jump-scare shriek down (`ACT +1.45`) | **Automatically clear `self.history`** when transitioning across contrasting acoustic regimes (`is_abrupt_emotional_pivot`, e.g. `calm → shriek → relief`) | Startled shriek + calm-down jumps **`ACT +1.45 → +3.93..+4.32`**, **`+7.9 dB`** onset jump, **`dArou +2.81`** calm recovery |

---

## 2. Style-Specific Contrastive Acting Tiers (`contrastive_profile_for`)

Everyday calm conversation stays **100% untouched in Tier 0** (empty `uncond`, Mode 4 `GENERAL=""`, `CFG=2.0`, `T=0.76`) so Robby NEVER overacts by default. When strong emotion or acting is requested, `HV18StreamSession` switches seamlessly in the same `B=2` batch:

| Bucket / Tier | Trigger Styles / Bursts | Unconditional (`B=2`) Contrastive Repulsion | `cfg` (Audio / Stop) | `T` | `<VOICE_REF>` | Verified EARS-Medium Result |
|---|---|---|---:|---:|---:|---|
| **Tier 0 · Calm Default** | `neutral`, `warm`, `conversational`, `casual`, `storytelling`, `news`, `narration`, `technical`, `monotone`, `contentment`, `interest`, `concentration` (`pace=normal`) | *None* (standard empty `uncond`, `ref=None`, `GENERAL=""`) | `2.0 / 2.0` | `0.76` | Full | Natural everyday speech (`14.5–15.5 c/s`, `PQ 7.85+`, `WSpk 0.85+`) |
| **Tier 1 · Moderate / Pace** | Other non-calm styles or explicit pace `[fast]`/`[slow]`/`[very_fast]`/`[very_slow]` | *None* (standard empty `uncond`, dynamic `GENERAL:`) | `2.2–2.4 / 2.0` | `0.78` | `63 fr` *(full for `formal`)* | Crisp style & pace control (`8.1–22 c/s`) |
| **`scream` (Roar / Shriek)** | `shout`, or bursts `[scream]`, `[shriek]` | `<VOICE_REF>` + *"calm, quiet, soft, whispered, gentle, polite, flat, steady, unemotional monotone studio reading voice"* | **`2.9 / 2.0`** | `0.78` | `100 fr` (`8 s`) | Full-lungs hoarse roaring (**`Anger +7.16`**, **`Tension +3.83`**, **`+8.8 dB`**, `0% WER`) |
| **`anger`** | `angry`, `rant` | Same calm/quiet repulsion | **`2.6 / 2.0`** | `0.78` | `100 fr` (`8 s`) | Fierce pressurized furious rant through 10+ sentences |
| **`whisper`** | `whisper`, `asmr` | `<VOICE_REF>` + *"loud, booming, projected, resonant full-voiced normal speaking voice, shouting, firm broadcast narration"* | **`2.5 / 2.0`** | `0.78` | `100 fr` (`8 s`) | True voiceless close-mic whisper (**`-28.9` to `-30.5 dB`**, **`WHIS +0.61..+0.96`**, **`ASMR +1.18`**) |
| **`cry`** | `crying`, `distress`, `pain`, `helplessness`, or `[sob]`/`[sniffle]` | `<VOICE_REF>` + *"calm, cheerful, composed, steady, dry, confident, flat unemotional studio news reading voice"* | **`2.6 / 2.0`** | `0.78` | `100 fr` (`8 s`) | Heartbreaking wet choking sobs (**`Pain +4.66..+4.91`**, **`Distress +4.34`**, **`PQ 7.86`**, `0% WER`) |
| **`fear`** | `fear`, `surprised`, or `[gasp]` | `<VOICE_REF>` + *"calm, quiet, relaxed, bored, flat, steady, unemotional monotone studio reading voice"* | **`2.6 / 2.0`** | `0.78` | `100 fr` (`8 s`) | Sharp terrified gasp + trembling panic (**`Surprise +5.34..+5.81`**, `PQ 7.73–8.05`) |
| **`laugh`** | `ecstasy`, `elation`, or `[giggle]`/`[laugh]` (or `amused`+`[chuckle]`) | `<VOICE_REF>` + *"serious, stern, flat, deadpan, solemn, sad, monotone unamused studio reading voice"* | **`2.7 / 2.0`** | `0.78` | `100 fr` (`8 s`) | Infectious natural giggling & laughing right through words (**`Amusement +3.83`**, **`Gen 4.37`**, `0% WER`) |
| **`relief`** | `relieved` + `[deep_breath]`/`[relief_sigh]`/`[sigh]`/`[panting]`/`[heavy_breathing]` | `<VOICE_REF>` + *"loud, shouting, angry, rushed, stiff, robotic, breathless panicked screaming"* | **`2.5 / 2.0`** | `0.78` | `100 fr` (`8 s`) | Deep organic shaky exhale & heart-slowing calm recovery (**`dArou +2.81`**) |

---

## 3. Vocal-Production Physics: Winning Acting Recipes

> **Golden Rule:** Always write inline `(...)` cues and `GENERAL:` in **English** even for German dialogue (German inline cues cause ~10.5% WER because the model occasionally reads cue words aloud). Describe **physical vocal anatomy** (breath support, vocal fold tension, throat constriction, voiceless airflow, cracking pitch) rather than vague adjectives like *"very emotional"*.

### 3.1 Aggressive Full-Lungs Screaming (`[shout]` + `[scream]`)
- **LLM output:** `[shout] [scream] Hör sofort auf damit! Lass endlich die verdammten Finger davon! [rant] Ich hab dir hundertmal gesagt, dass du das nicht anfassen sollst, raus hier, sofort!`
- **Key tricks:** Contrastive `scream` repulsion (`CFG=2.9`), timed `(loud intense scream, 0.65 seconds)`, normal German casing (never ALL-CAPS!).

### 3.2 Devastated Desperate Crying (`[crying]` + `[sob]` / `[sniffle]`)
- **LLM output:** `[crying] Bitte, [sob] geh jetzt nicht einfach weg! Ich halte das wirklich nicht mehr aus, [sniffle] es tut so unfassbar weh, bitte lass mich jetzt nicht ganz allein!`
- **Key tricks:** Contrastive `cry` repulsion (`CFG=2.6`), timed `(choked wet trembling sob, 0.70 seconds)` rendered **in-place** inside the sentence chunk without splitting the sentence!

### 3.3 Extreme Voiceless Close-Mic Whispering (`[whisper]` / `[asmr]`)
- **LLM output:** `[whisper] Pssst, sag kein einziges Wort! Direkt hinter der Tür steht jemand und lauscht, wenn wir jetzt atmen, hört er uns sofort.`
- **Key tricks:** Contrastive `whisper` repulsion (repelling *loud, booming, resonant full-voiced speaking* — **never** repel "calm/quiet"!), vocal-physics cue emphasizing *completely voiceless airy breath over silent vocal cords*.

### 3.4 Loud Abrupt Startled Shriek → Organic Shaky Breathing Calm-Down
- **LLM output:** `[warm] Alles ist ganz ruhig hier im Flur, ich schalte nur schnell das Licht an. [fear] [shriek] Aaah!! Um Himmels willen, was zum Teufel ist das denn?! [relieved] [deep_breath] Oh Gott, mein Herz rast wie verrückt... [relief_sigh] okay, ganz ruhig, tief durchatmen, das war ja nur mein eigener Mantel am Haken.`
- **Key tricks:**
  1. Combine `[shriek]` (`(loud abrupt terrified shriek, 0.75 seconds)`) with a real vocalized German shock interjection (`Aaah!!`) so the model has an explicit vowel to shriek at full volume!
  2. Automatic **KV-history pivot flush** clears calm Chunk 0 before the shriek AND clears the shriek before the `[relieved] [deep_breath]` recovery!
  3. Timed organic breathing bursts (`(shaky deep inhale and long calming exhale, 0.95 seconds)` + `(long deep shaky relief sigh, 0.85 seconds)`) deliver genuine human decompression.

### 3.5 Natural Giggling & Uncontrollable Laughing (`[amused]` / `[ecstasy]` + `[giggle]` / `[laugh]`)
- **LLM output:** `[amused] [giggle] Nein, warte mal, [laugh] ich kann nicht mehr! Der Hund ist wirklich mit der ganzen Geburtstagstorte im Maul quer durchs Wohnzimmer gerannt!`
- **Key tricks:** Contrastive `laugh` repulsion (`CFG=2.7`, repelling *serious, deadpan, solemn*), in-place `[giggle]`/`[laugh]` woven right into the clauses.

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

## 5. Complete Tag Reference (40 Emotions · 18 Styles · 23 Vocal Bursts · 6 Voices)

- **6 Selectable Webdemo Voices (all 48 kHz mono, `-17 LUFS / -1 dBTP` normalized):** `thorsten` (Standard), `chris` (Christoph), `fairy` (Fairy/Fee), `goblin` (School Goblin), `charming_woman` (Charming Woman), `spongebob` (SpongeBob).
- **All 40 Emo-Taxonomy Emotions:** `affection`, `amused`, `angry`, `awe`, `bitterness`, `concentration`, `confusion`, `contemplation`, `contempt`, `contentment`, `disappointment`, `disgust`, `distress`, `doubt`, `ecstasy`, `elation`, `embarrassment`, `exhausted`, `fear`, `gratitude`, `helplessness`, `hope`, `impatient`, `infatuation`, `interest`, `intoxicated`, `jealousy`, `longing`, `lust`, `malice`, `numbness`, `pain`, `pride`, `relieved`, `sad`, `shame`, `sourness`, `surprised`, `teasing`, `triumph`.
- **All 18 Speaking Styles:** `asmr`, `authoritative`, `cartoon`, `casual`, `conversational`, `crying`, `dramatic`, `formal`, `informal`, `monotone`, `narration`, `news`, `playful`, `rant`, `shout`, `slurred`, `storytelling`, `technical`, `whisper` *(plus `warm` / `neutral`)*.
- **All 23 Vocal Bursts (usable at start OR mid-sentence!):** `chuckle`, `laugh`, `giggle`, `gasp`, `shriek`, `scream`, `sigh`, `relief_sigh`, `exasperated_sigh`, `sob`, `sniffle`, `yawn`, `groan`, `exhausted_groan`, `ahem`, `hum`, `soft_hum`, `panting`, `heavy_breathing`, `deep_breath`, `mumble`, `grunt`, `pause`.
- **Unconditional CFG Branch:** Strip `(...)` and `[...]` from `clean_text`; use empty `uncond` (`uncond_empty_lang=True`, `ref=None`) for calm/moderate styles, and `<VOICE_REF>` + style-specific opposite `neg_general`/`neg_inline` for extreme acting tiers (`stop_cfg = min(cfg_scale, 2.0)`). Always send `TEXT_FINAL` (`151661`) + `final_stop_thresh = 0.65` on the terminal chunk.
