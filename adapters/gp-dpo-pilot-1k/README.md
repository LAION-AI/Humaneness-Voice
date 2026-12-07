# General-Purpose 50/50 Speech-DPO LoRA for Humaneness Voice Large 1.7 (`gp-dpo-epoch-1`, Pilot A)

This directory contains the **Pilot A General-Purpose 50/50 Speech-DPO LoRA** trained on unmodified **[Humaneness Voice Large 1.7](https://huggingface.co/laion/Humaneness-Voice-Large-1.7)** (`revision 80973b899d203ecce852298e71ed7a3ecf11ac8d`) using **5,668 balanced preference pairs** mined across **1,000 diverse CC-BY-4.0 voices** (zero target-speaker SFT, works across unseen speakers in EN, DE, NL, ES, FR).

- **Training Dataset on Hugging Face:** [`TTS-AGI/humaneness-large17-gp-dpo-pilot-1k`](https://huggingface.co/datasets/TTS-AGI/humaneness-large17-gp-dpo-pilot-1k) (CC-BY-4.0)
- **Scaling Plan for Larger 6k–15k General-Purpose LoRA:** [`docs/GP_DPO_SCALING_PLAN.md`](../../docs/GP_DPO_SCALING_PLAN.md)

## Contents

| File | Description |
| --- | --- |
| `gp-dpo-epoch-1.safetensors` | Native Humaneness rank-32 FP32 LoRA (`91.9 MiB`, 146 semantic + local attention layers) |
| `contract.json` | Base revision pin, balanced 50/50 pair counts, and DPO hyperparameters |
| `training_summary.json` | Training duration (`32.9 min`) and per-axis preference accuracies |
| `eval_summary.json` | Head-to-head unseen 4-speaker & 20-case expressive stress benchmark vs Base Large 1.7 |
| `voice_adapter.py` | Standalone native LoRA loader |

## Unseen 4-Speaker Results (`Base Large 1.7` vs `gp-dpo-epoch-1`)

| Mode | Model | `ref_cos` | `adj_min` | `cross_turn` | `WER` | `Tails OK` | `Extra Words` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `M4` Chorus N=4 + Prefix (CFG 1.0) | `base_large17` | 0.4313 | 0.6127 | 0.7865 | 0.0018 | 20/20 | 0 |
| `M4` Chorus N=4 + Prefix (CFG 1.0) | **`gp-dpo-epoch-1`** | **0.4432** | **0.6403** | **0.8026** | **0.0000** | **20/20** | **0** |
| `M2` Direct Prefix+Codec (no Chorus) | `base_large17` | 0.3743 | 0.6685 | 0.6859 | 0.0500 | 19/20 | 0 |
| `M2` Direct Prefix+Codec (no Chorus) | **`gp-dpo-epoch-1`** | 0.3706 | 0.5991 | **0.7878** | **0.0000** | **20/20** | **0** |
| `STRESS` 20 hard expressive prompts (no Chorus) | **`gp-dpo-epoch-1`** | 0.2971 | — | — | 0.0077 | **20/20 (0 cut / 0 babble)** | **0** |

## Usage

Load with `apply_native_adapter(engine.model, "adapters/gp-dpo-pilot-1k/gp-dpo-epoch-1.safetensors", "80973b899d203ecce852298e71ed7a3ecf11ac8d")` and pair with any clean **9–14.5 s `-17 LUFS` normalized** single-speaker reference WAV (works best with `AssistantPrefix` + Chorus Search `N=4` at `CFG 1.0`, `T = 0.66`).
