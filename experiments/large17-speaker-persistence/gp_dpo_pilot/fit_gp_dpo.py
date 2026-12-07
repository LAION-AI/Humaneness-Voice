"""Train a General-Purpose 50/50 DPO Native LoRA for Humaneness Voice Large 1.7:
  - 50% Speaker Consistency (Easy + Hard negatives from 1k diverse voices; Channel-0 stop head MASKED)
  - 25% Anti-Cutoff (on-policy + exact-prefix counterfactuals; stop-head + light audio DPO)
  - 25% Anti-Babble (on-policy + same-voice appended babble counterfactuals; stop-head + light audio DPO)
  - + SFT NLL anchor (0.25) on chosen takes to preserve expressiveness & multilingual fluency.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import random
import sys
import time
from collections import Counter
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch.utils.checkpoint import checkpoint

ROOT = Path("/root/voice-assistant")
sys.path[:0] = [str(ROOT / "voice_study"), str(ROOT)]
os.environ.setdefault("HF_HOME", str(ROOT / "models/hf"))
os.environ["ACTING_DEVICE"] = "cuda:0"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HVS_LARGE17_CACHE"] = "/mnt/block-storage/humaneness/hub"

from render import LANGUAGES, MODEL_REVISION, MultilingualEngine

RUNTIME_DIR = Path("/mnt/block-storage/humaneness/thorsten-study/runtime")


def runtime_module(name):
    spec = importlib.util.spec_from_file_location(name, RUNTIME_DIR / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pack_codes_with_optional_prefix(proc, config, text, prompt, language, codes, reference_codes,
                                    *, prefix_codes=None, prompt_frames=None):
    """Pack codes with optional AssistantPrefix (masked out of labels) and fixed prompt_frames."""
    c_target = torch.as_tensor(np.asarray(codes), dtype=torch.long)
    c_pref = torch.as_tensor(np.asarray(prefix_codes), dtype=torch.long) if prefix_codes is not None else None
    n_pref = len(c_pref) if c_pref is not None else 0
    n_target = len(c_target)
    total_tokens = int(prompt_frames if prompt_frames is not None else (n_pref + n_target))

    ref = [torch.as_tensor(np.asarray(reference_codes), dtype=torch.long)] if reference_codes is not None else None
    user = proc.build_user_message(
        text=text, instruction=prompt,
        tokens=total_tokens, language=LANGUAGES[language], reference=ref,
    )
    prefix = proc([[user]], mode="generation")["input_ids"][0].long()
    assist = int(config.audio_assistant_slot_token_id)
    aend = int(config.audio_end_token_id)
    apad = int(config.audio_pad_token_id)

    all_c = torch.cat([c_pref, c_target], dim=0) if c_pref is not None else c_target
    n_all = len(all_c)
    target = torch.full((n_all, 13), apad, dtype=torch.long)
    target[:, 0] = assist
    target[:, 1:] = all_c
    end = torch.full((1, 13), apad, dtype=torch.long)
    end[:, 0] = aend

    ids = torch.cat([prefix, target, end], dim=0)
    labels = torch.full_like(ids, -100)
    labels[:-1] = ids[1:]
    first = ids[:, 0].eq(assist).nonzero()
    first_pos = int(first[0])
    supervised = labels[:, 0].eq(assist) | labels[:, 0].eq(aend)
    # Do not supervise prompt tokens OR AssistantPrefix frames (only supervise continuation + EOS!)
    supervised[:max(0, first_pos - 1 + n_pref)] = False
    labels[~supervised] = -100
    audio = labels[:, 1:]
    audio[(audio >= apad) | (audio < 0)] = -100
    return ids[None].cuda(), torch.ones(1, len(ids), dtype=torch.bool).cuda(), labels[None].cuda()


def forward_head_losses(model, loss_module, ids, mask, labels, *, use_checkpoint=True):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        supervised = labels[..., 0] != -100
        h_sup = hidden[supervised][None]
        l_sup = labels[supervised][None]
        full_nll = loss_module.compute_supervised_loss_from_hidden(
            model, global_hidden_states=h_sup, labels=l_sup,
            channelwise_loss_weight=[1.0] + [32.0 / 12] * 12,
            chunk_size=48, use_checkpoint=use_checkpoint,
        )
        stop_avg_nll = loss_module.compute_supervised_loss_from_hidden(
            model, global_hidden_states=h_sup, labels=l_sup,
            channelwise_loss_weight=[1.0] + [0.0] * 12,
            chunk_size=48, use_checkpoint=use_checkpoint,
        )
        audio_avg_nll = loss_module.compute_supervised_loss_from_hidden(
            model, global_hidden_states=h_sup, labels=l_sup,
            channelwise_loss_weight=[0.0] + [32.0 / 12] * 12,
            chunk_size=48, use_checkpoint=use_checkpoint,
        )
        n_pos = int(supervised.sum().item())
        stop_sum_nll = stop_avg_nll * float(n_pos)
    return stop_sum_nll, audio_avg_nll, full_nll


def load_balanced_pairs(shards_dir, max_per_half=1800, seed=20261207):
    """Load mined shards and balance to exact 50% Speaker (Easy+Hard) : 25% Anti-Cutoff : 25% Anti-Babble."""
    raw = []
    for p in sorted(shards_dir.glob("shard_*.pt")):
        raw.extend(torch.load(p, weights_only=False))
    print(f"[gp-dpo] loaded {len(raw)} raw pairs: {dict(Counter(x['axis'] for x in raw))}", flush=True)

    rng = random.Random(seed)
    spk_easy = [x for x in raw if x["axis"] == "speaker_easy"]
    spk_hard = [x for x in raw if x["axis"] == "speaker_hard"]
    cut_real = [x for x in raw if x["axis"] == "anti_cutoff_real"]
    cut_cf = [x for x in raw if x["axis"] == "anti_cutoff_cf"]
    bab_real = [x for x in raw if x["axis"] == "anti_babble_real"]
    bab_cf = [x for x in raw if x["axis"] == "anti_babble_cf"]

    for lst in (spk_easy, spk_hard, cut_real, cut_cf, bab_real, bab_cf):
        rng.shuffle(lst)

    # Prioritize all real on-policy cutoffs/babbles, fill with counterfactuals
    cut_all = cut_real + cut_cf
    bab_all = bab_real + bab_cf
    spk_all = spk_easy + spk_hard
    rng.shuffle(spk_all)

    quarter = min(max_per_half // 2, len(cut_all), len(bab_all), len(spk_all) // 2)
    half_spk = quarter * 2
    # Keep balanced easy + hard within speaker half
    n_easy = min(len(spk_easy), half_spk // 2)
    n_hard = min(len(spk_hard), half_spk - n_easy)
    if n_easy + n_hard < half_spk:
        rem = half_spk - (n_easy + n_hard)
        extra_e = spk_easy[n_easy:n_easy + rem]
        extra_h = spk_hard[n_hard:n_hard + rem - len(extra_e)]
        chosen_spk = spk_easy[:n_easy] + spk_hard[:n_hard] + extra_e + extra_h
    else:
        chosen_spk = spk_easy[:n_easy] + spk_hard[:n_hard]

    balanced = chosen_spk + cut_all[:quarter] + bab_all[:quarter]
    for i, item in enumerate(balanced):
        item["uid"] = f"gp-{i:06d}"
    print(
        f"[gp-dpo] balanced 50/50 dataset: total={len(balanced)} "
        f"axes={dict(Counter(x['axis'] for x in balanced))} "
        f"langs={dict(Counter(x['lang'] for x in balanced))} "
        f"kinds={dict(Counter(x['batch_kind'] for x in balanced))}",
        flush=True,
    )
    return balanced


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=Path("/mnt/block-storage/humaneness/gp-dpo-pilot"))
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-per-half", type=int, default=1600)
    ap.add_argument("--accumulate", type=int, default=8)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--peak-lr", type=float, default=1.0e-5)
    ap.add_argument("--beta-audio", type=float, default=2.0)
    ap.add_argument("--beta-stop", type=float, default=0.16)
    ap.add_argument("--nll-weight", type=float, default=0.25)
    ap.add_argument("--memory-gib", type=float, default=36.0)
    args = ap.parse_args()

    out = args.work_dir / "adapter_gp_dpo"
    out.mkdir(parents=True, exist_ok=True)
    pairs = load_balanced_pairs(args.work_dir / "shards", max_per_half=args.max_per_half)

    total_memory = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(args.memory_gib * 2**30 / total_memory)
    torch.manual_seed(20261207)

    engine = MultilingualEngine()
    model, proc = engine.model, engine.proc
    proc.audio_tokenizer = None
    torch.cuda.empty_cache()

    native = runtime_module("native_adapters")
    loss_module = runtime_module("va_loss")

    # 1. Precompute frozen BASE Large 1.7 reference log-probs (NO LoRA attached yet!)
    ref_cache = out / f"ref_logps_{len(pairs)}.pt"
    if ref_cache.exists():
        ref_logps = torch.load(ref_cache, weights_only=False)
        print(f"[gp-dpo] loaded cached ref_logps ({len(ref_logps)})", flush=True)
    else:
        model.eval()
        ref_logps = {}
        t0 = time.monotonic()
        with torch.no_grad():
            for idx, pair in enumerate(pairs):
                c_w = pair["chosen_codes"].numpy()
                c_l = pair["rejected_codes"].numpy()
                pref_c = pair["prefix_codes"].numpy() if pair["prefix_codes"] is not None else None
                n_pref = len(pref_c) if pref_c is not None else 0
                ref_c = pair["ref_codes"].numpy()
                is_spk = pair["axis"].startswith("speaker_")
                pf_w = n_pref + len(c_w)
                pf_l = (n_pref + len(c_l)) if is_spk else pf_w

                ids_w, m_w, lab_w = pack_codes_with_optional_prefix(
                    proc, model.config, pair["text"], pair["prompt"], pair["lang"], c_w, ref_c,
                    prefix_codes=pref_c, prompt_frames=pf_w,
                )
                sw, aw, _ = forward_head_losses(model, loss_module, ids_w, m_w, lab_w, use_checkpoint=False)
                ids_l, m_l, lab_l = pack_codes_with_optional_prefix(
                    proc, model.config, pair["text"], pair["prompt"], pair["lang"], c_l, ref_c,
                    prefix_codes=pref_c, prompt_frames=pf_l,
                )
                sl, al, _ = forward_head_losses(model, loss_module, ids_l, m_l, lab_l, use_checkpoint=False)
                ref_logps[pair["uid"]] = (float(-sw), float(-sl), float(-aw), float(-al))
                if (idx + 1) % 250 == 0 or idx + 1 == len(pairs):
                    print(f"  ref_logp {idx+1}/{len(pairs)} ({time.monotonic()-t0:.1f}s)", flush=True)
        torch.save(ref_logps, ref_cache)

    # 2. Attach fresh zero-initialized rank-32 native LoRA on top of Base Large 1.7
    native.attach(model, args.rank)
    for layer in model.transformer.layers:
        layer.forward = partial(checkpoint, layer.forward, use_reentrant=False)
    model.train()

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.peak_lr, betas=(0.9, 0.95), weight_decay=0.0)

    n_total_pairs = int(round(len(pairs) * args.epochs))
    total_steps = math.ceil(n_total_pairs / args.accumulate)
    half_step = max(1, total_steps // 2)
    warm = min(30, max(8, int(total_steps * 0.08)))

    contract = {
        "base_revision": MODEL_REVISION,
        "pairs_unique": len(pairs),
        "epochs": args.epochs,
        "rank": args.rank,
        "peak_lr": args.peak_lr,
        "beta_audio": args.beta_audio,
        "beta_stop": args.beta_stop,
        "nll_weight": args.nll_weight,
        "accumulate": args.accumulate,
        "total_steps": total_steps,
        "axes_counts": dict(Counter(x["axis"] for x in pairs)),
    }
    (out / "contract.json").write_text(json.dumps(contract, indent=2) + "\n")

    def save_ckpt(name):
        target = out / f"{name}.safetensors"
        tmp = target.with_suffix(".tmp")
        save_file(
            native.adapter_state(model), str(tmp),
            metadata={"base_revision": MODEL_REVISION, "format": "humaneness-native-lora",
                      "rank": str(args.rank), "alpha": str(args.rank)},
        )
        tmp.replace(target)
        return target

    # Build flat shuffled training schedule across epochs
    schedule = []
    full_epochs = math.ceil(args.epochs)
    for ep in range(full_epochs):
        order = list(pairs)
        random.Random(20261207 + 109 * ep).shuffle(order)
        schedule.extend(order)
    schedule = schedule[:n_total_pairs]

    started = time.monotonic()
    stats = {k: [] for k in ("speaker_easy", "speaker_hard", "anti_cutoff", "anti_babble")}

    for step_idx, offset in enumerate(range(0, len(schedule), args.accumulate), 1):
        block = schedule[offset:offset + args.accumulate]
        optimizer.zero_grad(set_to_none=True)
        factor = step_idx / warm if step_idx <= warm else 0.10 + 0.90 * 0.5 * (
            1.0 + math.cos(math.pi * (step_idx - warm) / max(1, total_steps - warm))
        )
        lr = args.peak_lr * factor
        optimizer.param_groups[0]["lr"] = lr

        b_loss = b_acc = 0.0
        inv_n = 1.0 / len(block)

        for pair in block:
            axis = pair["axis"]
            is_spk = axis.startswith("speaker_")
            c_w = pair["chosen_codes"].numpy()
            c_l = pair["rejected_codes"].numpy()
            pref_c = pair["prefix_codes"].numpy() if pair["prefix_codes"] is not None else None
            n_pref = len(pref_c) if pref_c is not None else 0
            ref_c = pair["ref_codes"].numpy()
            pf_w = n_pref + len(c_w)
            pf_l = (n_pref + len(c_l)) if is_spk else pf_w

            ids_w, m_w, lab_w = pack_codes_with_optional_prefix(
                proc, model.config, pair["text"], pair["prompt"], pair["lang"], c_w, ref_c,
                prefix_codes=pref_c, prompt_frames=pf_w,
            )
            sw, aw, full_w = forward_head_losses(model, loss_module, ids_w, m_w, lab_w, use_checkpoint=True)
            ids_l, m_l, lab_l = pack_codes_with_optional_prefix(
                proc, model.config, pair["text"], pair["prompt"], pair["lang"], c_l, ref_c,
                prefix_codes=pref_c, prompt_frames=pf_l,
            )
            sl, al, _ = forward_head_losses(model, loss_module, ids_l, m_l, lab_l, use_checkpoint=True)

            r_sw, r_sl, r_aw, r_al = ref_logps[pair["uid"]]
            if is_spk:
                # Audio-only DPO (stop head completely masked on speaker pairs!)
                margin = (-aw - r_aw) - (-al - r_al)
                dpo_loss = -F.logsigmoid(args.beta_audio * margin)
                stat_key = axis
            else:
                stop_margin = (-sw - r_sw) - (-sl - r_sl)
                audio_margin = (-aw - r_aw) - (-al - r_al)
                margin = args.beta_stop * stop_margin + 0.35 * audio_margin
                dpo_loss = -F.logsigmoid(margin)
                stat_key = "anti_cutoff" if axis.startswith("anti_cutoff") else "anti_babble"

            total = dpo_loss + args.nll_weight * full_w
            (inv_n * total).backward()

            b_loss += inv_n * float(total.detach())
            ok = 1.0 if float(margin.detach()) > 0 else 0.0
            b_acc += inv_n * ok
            stats[stat_key].append((float(margin.detach()), ok))

        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if not torch.isfinite(norm):
            raise FloatingPointError(f"Nonfinite grad norm at step {step_idx}")
        optimizer.step()

        if step_idx <= 5 or step_idx % 20 == 0 or step_idx == total_steps:
            el = (time.monotonic() - started) / 60.0
            print(json.dumps({
                "step": step_idx, "total": total_steps, "loss": round(b_loss, 4),
                "acc": round(b_acc, 3), "lr": round(lr, 8), "min": round(el, 1),
            }), flush=True)

        if step_idx == half_step:
            p = save_ckpt("gp-dpo-half")
            print(f"[gp-dpo] saved midpoint checkpoint -> {p.name}", flush=True)

    final_p = save_ckpt("gp-dpo-epoch-1")
    report = {
        k: {
            "n": len(v),
            "acc": round(float(np.mean([x[1] for x in v])), 4),
            "margin": round(float(np.mean([x[0] for x in v])), 4),
        }
        for k, v in stats.items() if v
    }
    summary = {**contract, "final_checkpoint": str(final_p), "train_min": round((time.monotonic() - started) / 60.0, 2), "metrics": report}
    (out / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[gp-dpo] COMPLETE -> {final_p.name} | {json.dumps(report)}", flush=True)


if __name__ == "__main__":
    main()
