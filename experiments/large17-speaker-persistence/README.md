# Large 1.7 Speaker Persistence & Chorus Search Experiment Archive

This directory preserves the full reproducible experiment protocols, scripts, raw JSON measurements, and production reference code behind:

- [`docs/SPEAKER_PERSISTENCE_LARGE17.md`](../../docs/SPEAKER_PERSISTENCE_LARGE17.md)
- [`docs/CHORUS_SEARCH.md`](../../docs/CHORUS_SEARCH.md)
- [`adapters/thorsten-large17-v3-prefix/`](../../adapters/thorsten-large17-v3-prefix/README.md)

## Directory Map

| Path | Contents |
| --- | --- |
| [`base_model_4speaker_protocol.md`](base_model_4speaker_protocol.md) | Complete protocol and per-speaker tables for the **4-speaker Base Large 1.7 (NO LoRA)** reference-length, prompting, prefix, and Chorus Search study |
| [`run_base_persistence_study.py`](run_base_persistence_study.py) | Exact Python harness used to run Parts A & B on unmodified Base Large 1.7 |
| [`VOICE_CONSISTENCY_REPORT.md`](VOICE_CONSISTENCY_REPORT.md) | Full multi-round consistency study (Rounds 1–3, codec priming, `AssistantPrefix`, v1/v2/v3 LoRA & DPO, live non-VC hardening) |
| [`PROTOKOLL.md`](PROTOKOLL.md) | Chronological German engineering log covering all live deployments through Jan 2027 (Sections 1–30): Large 1.7 GP-DPO-6k + Thorsten-v3@0.5, Atmos speaker enrollment, HV 1.8 Streaming GRPO-v4-FullFT (Input-Text Streaming, Header-Only `<VOICE_REF>`, SW `W=2`, Contrastive Negative Prompting), SIDON v0.1 Christoph hybrid reference, 6 organic cross-turn emotional transition strategies (`llm_state`), 65k-ctx smarter BUD-E memory + Wikipedia facts, warm deep male timbre + aggressive shout/nuances, and grounded calm zero-forced-friendliness default calibration |
| [`HV18_PROMPTING_GUIDE.md`](HV18_PROMPTING_GUIDE.md) | Production & extreme acting prompting guide for **Humaneness Voice 1.8 Streaming (GRPO v4)**: 7 core rules, Contrastive Negative Prompting tiers, grounded calm male timbre default, de-pitched laughter, aggressive shouting, 40 emotions, 18 styles, 23 timed vocal bursts, 5 pace levels, and 6 cross-turn emotional continuity strategies |
| [`PACE_TUNING_STUDY_LOG.md`](PACE_TUNING_STUDY_LOG.md) | Full 4-round live multi-turn speaking-rate listening study (Baseline + Rounds 1–3, per-turn audio audit, user-intent pace gating, and zero-drift calibration) |
| [`TTS_CONTINUATION.md`](TTS_CONTINUATION.md) | Sliding-window Assistant-Prefix, Codec-Priming, Chorus Search (`speaker_wer`), and anti-cutoff best practices |
| [`measurements/base_model_summary.json`](measurements/base_model_summary.json) | Raw metrics for all 44 Base Large 1.7 runs (4 speakers × 5 ref lengths + 4 speakers × 6 methods) |
| [`measurements/ref_ab_test_summary.json`](measurements/ref_ab_test_summary.json) | Direct A/B test comparing `5.18 s` raw vs `8.86 s` `-17 LUFS` normalized original vs synthetic converter reference |
| [`measurements/evaluation_v3_summary.json`](measurements/evaluation_v3_summary.json) | Head-to-head comparison of `v2-SFT`, `v3-prefix-SFT`, `v3-stopmasked-DPO`, and `v3-3axis-joint-DPO` |
| [`measurements/live_after_v4.json`](measurements/live_after_v4.json) | 8-scenario end-to-end live WebSocket benchmark (`v3-prefix-epoch-2` + `thorsten-reference-8s.wav`, no VC) |
| [`measurements/live_joins_v4.json`](measurements/live_joins_v4.json) | `check_joins.py` boundary cosine measurements (`same_sentence`, `sentence_join`, `cross_turn`) |
| [`reference_code/`](reference_code/) | Production snapshots of `hv18_streaming.py`, `emotion_continuity.py`, `performance_large17.py`, `test_hv18_streaming.py`, `chorus_large17.py`, `voice_context.py`, `codec_continuity.py`, `tts_completion.py`, `speaker_augment.py`, `speaker_memory.py`, `live_info.py`, and `glimmer15_notthink.jinja` |
| [`gp_dpo_pilot/`](gp_dpo_pilot/) | Pilot A 1k-voice General-Purpose 50/50 DPO mining/training/eval scripts & raw JSONs (full dataset hosted at [`TTS-AGI/humaneness-large17-gp-dpo-pilot-1k`](https://huggingface.co/datasets/TTS-AGI/humaneness-large17-gp-dpo-pilot-1k); scaling plan in [`docs/GP_DPO_SCALING_PLAN.md`](../../docs/GP_DPO_SCALING_PLAN.md)) |
