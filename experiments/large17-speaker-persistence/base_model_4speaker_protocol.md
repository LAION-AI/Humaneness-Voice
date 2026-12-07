# Experiment Protocol: Base Large 1.7 Speaker Persistence (No LoRA, 4 Open-License Speakers)

**Date:** 2026-12-07  
**Hardware:** Single NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM), CUDA 12.8, BF16 merged weights  
**Model:** `laion/Humaneness-Voice-Large-1.7`, exact revision `80973b899d203ecce852298e71ed7a3ecf11ac8d` (**unmodified base model — zero LoRA, zero voice conversion**)  
**Evaluators:** ECAPA speaker embeddings (`SpeakerModel`, 192-d L2-normalized cosine) + Parakeet Ultra ASR (`http://127.0.0.1:8822/batch/parakeet_ultra`, batch ≤ 4)  
**Script:** [`run_base_persistence_study.py`](run_base_persistence_study.py)  
**Raw results:** [`measurements/base_model_summary.json`](measurements/base_model_summary.json)

## 1. Reference Speakers (4 Diverse Voices)

| ID | Language & Voice | Source & License | Clean Cuts (`5s` / `9s` / `14s`) |
| --- | --- | --- | --- |
| `de_male_thorsten` | German male | Thorsten-Voice Neutral (CC0 1.0) | `5.18 s` / `8.86 s` / `13.88 s` |
| `de_female_mls` | German female | Multilingual LibriSpeech German test `spk 8125` (CC-BY-4.0) | `6.08 s` / `7.94 s` / `13.08 s` |
| `en_male_libri` | English male | LibriSpeech `dev-clean` `spk 1272` (CC-BY-4.0) | `5.19 s` / `9.39 s` / `14.83 s` |
| `en_female_libri` | English female | LibriSpeech `test-clean` `spk 3575` (CC-BY-4.0) | `5.85 s` / `9.18 s` / `13.09 s` |

Normalized variants (`*_norm`) were processed with:
```bash
ffmpeg -y -i raw.wav -af "loudnorm=I=-17:TP=-1.0:LRA=7" -ar 48000 -ac 1 norm.wav
```

All `ref_cos_mean` and `ref_cos_min` scores are evaluated against each speaker's canonical `9s_norm` reference embedding.

## 2. Evaluation Task

Each speaker × condition runs a **2-turn, 9-sentence, 5-take streaming dialogue**:
- **Turn 1 (`warm`, 5 sentences across 3 takes):** Take 1 (1 sentence) → Take 2 (2 sentences) → Take 3 (2 sentences)
- **Turn 2 (`neutral`, 4 sentences across 2 takes):** Take 1 (2 sentences) → Take 2 (2 sentences)
- Fixed seeds per take (`777 + take_idx`) across all conditions.

## 3. Part A — Reference Length & Loudness Normalization (Fixed `M2`: Prefix + Codec, CFG 1.0, T = 0.66)

### 4-Speaker Mean

| Reference | `ref_cos_mean` | `ref_cos_min` | `adj_mean` | `adj_min` | `all_min` | `cross_turn` | `dB max` | `F0 max` | `WER` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `5s_raw` | 0.2863 | 0.1254 | 0.4913 | 0.2377 | 0.1462 | 0.6104 | 2.91 | 3.28 st | 0.1468 |
| `5s_norm` | 0.3250 | 0.2186 | 0.6782 | 0.5799 | 0.4437 | 0.7248 | 3.60 | 2.97 st | 0.0107 |
| `9s_raw` | 0.3307 | 0.2082 | 0.5887 | 0.5328 | 0.4383 | 0.7343 | 3.95 | 4.17 st | 0.0023 |
| `9s_norm` | 0.3616 | 0.2219 | 0.6466 | 0.4955 | 0.3669 | 0.6859 | 2.39 | 2.77 st | 0.0500 |
| **`14s_norm`** | **0.4098** | **0.3125** | 0.6446 | 0.5158 | 0.4102 | 0.7145 | 4.05 | 3.58 st | 0.0227 |

### Per-Speaker Breakdown (`5s_raw` vs `14s_norm`)

| Speaker | `5s_raw` `ref_cos` / `adj_min` / `WER` | `14s_norm` `ref_cos` / `adj_min` / `WER` |
| --- | --- | --- |
| `de_male_thorsten` | `0.295` / `0.289` / `0.080` | **`0.503`** / **`0.538`** / **`0.000`** |
| `de_female_mls` | `0.470` / `0.582` / `0.000` | **`0.536`** / `0.377` / **`0.000`** |
| `en_male_libri` | `0.177` / `0.064` / `0.300` | **`0.294`** / **`0.651`** / **`0.091`** |
| `en_female_libri` | `0.203` / `0.016` / `0.207` | **`0.306`** / **`0.498`** / **`0.000`** |

## 4. Part B — Conditioning, Prompting & Chorus Search (`9s_norm`, All 4 Speakers)

### 4-Speaker Mean

| Method | `ref_cos_mean` | `ref_cos_min` | `adj_mean` | `adj_min` | `all_min` | `cross_turn` | `F0 max` | `dB max` | `WER` | `FB` | `RTF` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M0_naive_cfg20` | 0.3856 | 0.2968 | 0.6186 | 0.5322 | 0.4664 | 0.7529 | 3.74 st | 2.89 | 0.0235 | 0 | 0.212 |
| `M1_calm_prompt_cfg10` | 0.4173 | 0.3498 | 0.6623 | 0.6201 | **0.5071** | **0.7972** | **1.08 st** | 3.21 | **0.0000** | 0 | **0.193** |
| `M2_prefix_codec_cfg10` | 0.3616 | 0.2219 | 0.6466 | 0.4955 | 0.3669 | 0.6859 | 2.77 st | 2.39 | 0.0500 | 0 | 0.198 |
| `M3_dual_ref_chimera` | 0.3751 | 0.2700 | 0.6664 | 0.6134 | 0.4969 | 0.7545 | 3.14 st | **1.99** | 0.0000 | 0 | 0.194 |
| `M4_chorus_n4_cfg10` | 0.4313 | 0.3354 | 0.6997 | 0.6127 | 0.4901 | 0.7865 | 3.25 st | 3.72 | 0.0018 | 0 | 0.819 |
| **`M5_chorus_n4_cfg15`** | **0.4491** | **0.3539** | **0.7364** | **0.6847** | 0.5035 | 0.7665 | 3.05 st | 4.86 | 0.0036 | 0 | 0.874 |

### Per-Speaker Breakdown (`M0` vs `M1` vs `M4` vs `M5`)

| Speaker | `M0` (`ref`/`adjMin`/`WER`) | `M1` (`ref`/`adjMin`/`WER`) | `M4` Chorus CFG 1.0 (`ref`/`adjMin`/`WER`) | `M5` Chorus CFG 1.5 (`ref`/`adjMin`/`WER`) |
| --- | --- | --- | --- | --- |
| `de_male_thorsten` | `0.438` / `0.388` / `0.094` | `0.440` / `0.654` / `0.000` | `0.464` / `0.465` / `0.000` | **`0.478` / `0.724` / `0.000`** |
| `de_female_mls` | `0.475` / `0.704` / `0.000` | `0.490` / `0.659` / `0.000` | `0.567` / `0.649` / `0.000` | **`0.599`** / `0.595` / `0.014` |
| `en_male_libri` | `0.342` / `0.524` / `0.000` | **`0.396`** / `0.552` / `0.000` | `0.379` / `0.680` / `0.007` | `0.316` / **`0.759` / `0.000`** |
| `en_female_libri` | `0.287` / `0.512` / `0.000` | `0.342` / `0.616` / `0.000` | `0.314` / `0.656` / `0.000` | **`0.403` / `0.661` / `0.000`** |

## 5. Listening Verification Notes

Direct human/audio inspection of `M0_naive_cfg20` vs `M4_chorus_n4_cfg10` on `de_female_mls` and `en_female_libri` confirmed the objective metrics:
- `M0_naive_cfg20` exhibited audible breath/timbre shifts and slight register drift between takes.
- `M4_chorus_n4_cfg10` sounded like a single uninterrupted studio narrator across all five sentences with zero word errors, zero cutoffs, and zero extra babble — purely on unmodified Base Large 1.7.
- All 44 runs completed with **zero CUDA errors** using synchronized `SemanticBank` eviction (`HVS_SEMANTIC_BANKS=12`, `graph_limit=32`).
