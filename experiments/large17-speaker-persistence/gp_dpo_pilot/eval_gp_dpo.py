"""Head-to-Head Evaluation: Base Large 1.7 vs General-Purpose 50/50 DPO LoRA (Pilot A)
on 100% UNSEEN speakers (4 diverse voices: DE/EN male & female) across:
  1. Multi-turn Speaker Persistence (Direct M1 Calm + Direct M2 Prefix+Codec + Chorus M4)
  2. Dedicated Cutoff & Babble Stress Suite (20 hard prompts: shouts, whispers, sad, angry, short, long — NO Chorus!)
"""
import base64
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

ROOT = Path("/root/voice-assistant")
RUNTIME = ROOT / "upstream/cartoon/robby/voice-assistant/tts-runtime"
sys.path[:0] = [str(ROOT), str(RUNTIME), str(RUNTIME / "humaneness-small")]

os.environ.setdefault("HF_HOME", str(ROOT / "models/hf"))
os.environ["ACTING_DEVICE"] = "cuda:0"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["ACTING_COMPILE_GLOBAL"] = "0"
os.environ["HVS_LARGE17_CACHE"] = "/mnt/block-storage/humaneness/hub"
os.environ["HVS_RL_PRECISION"] = "bf16_merged"
os.environ["HVS_FAST_SAMPLE"] = "1"
os.environ["HVS_SEMANTIC_CUDA_GRAPH"] = "1"
os.environ["HVS_SEMANTIC_BANKS"] = "12"
os.environ["HVS_CODEC_GRAPH"] = "1"
os.environ["HVS_CODEC_FUSED"] = "1"
os.environ["HVS_LOCAL_TRITON"] = "1"
os.environ["SMALL_BOUNDARY_ASR_URL"] = "http://127.0.0.1:8822"
os.environ["ROBBY_CHORUS"] = "1"
os.environ["ROBBY_CHORUS_REWARD"] = "speaker_wer"

from acting_models import MODELS
from asr_chunk_search import align_prefix
from chorus import Chorus, _median_f0_hz, _rms_db
from codec_continuity import codec_prefix, install_codec_primer
from large17_engine import Large17Engine
from performance import SpeechPiece, prompts
from prompting import build
from speaker import SpeakerModel
from streaming_boundaries import boundary_tokens
from voice_adapter import apply_native_adapter
from voice_context import ANCHOR_SAMPLES, VoiceContext

OUT = Path("/mnt/block-storage/humaneness/gp-dpo-pilot/eval")
WAV_DIR = OUT / "wavs"
WAV_DIR.mkdir(parents=True, exist_ok=True)
REF_DIR = Path("/mnt/block-storage/humaneness/base_persistence_study/refs")
ASR_URL = "http://127.0.0.1:8822/batch/parakeet_ultra"
SR = 48000

SPEAKERS = [
    ("de_male_thorsten", "de"),
    ("de_female_mls", "de"),
    ("en_male_libri", "en"),
    ("en_female_libri", "en"),
]

# Unseen multi-turn scripts (same exact benchmark as base_persistence_study!)
PERSIST_SCRIPTS = {
    "de": {
        "turn1": [
            SpeechPiece("warm", ("Am frühen Morgen liegt noch ein feiner Nebel über den kleinen Gassen der Altstadt.",)),
            SpeechPiece("warm", ("In der Bäckerei an der Ecke riecht es schon nach warmem Brot und frischem Kaffee. Ein paar Radfahrer rollen gemütlich über das Kopfsteinpflaster Richtung Kanal.",)),
            SpeechPiece("warm", ("Auf den Bänken am Wasser glitzern die letzten Tropfen vom Nachtregen. Bald bricht die Sonne durch die Wolken und taucht den ganzen Platz in sanftes Licht.",)),
        ],
        "turn2": [
            SpeechPiece("neutral", ("Neben dem Fenster steht ein kleiner blauer Tisch. Auf dem Tisch liegt ein Korb mit Äpfeln.",)),
            SpeechPiece("neutral", ("Die Äpfel habe ich heute früh auf dem Markt gekauft. Morgen bringe ich den Korb wieder zurück.",)),
        ],
    },
    "en": {
        "turn1": [
            SpeechPiece("warm", ("Early in the morning, a thin mist still hangs over the quiet streets of the old town.",)),
            SpeechPiece("warm", ("Warm bread and fresh coffee already fill the air outside the corner bakery. A few cyclists roll slowly along the canal before the traffic wakes up.",)),
            SpeechPiece("warm", ("Drops of last night's rain still shine on the wooden benches by the water. Soon the sun breaks through the clouds and covers the square in soft light.",)),
        ],
        "turn2": [
            SpeechPiece("neutral", ("Next to the window stands a small blue wooden table. On top of the table sits a woven basket full of apples.",)),
            SpeechPiece("neutral", ("I picked those apples up at the neighborhood market earlier this morning. Tomorrow afternoon I will walk back and return the basket.",)),
        ],
    },
}

# 5 hard stress prompts per language (20 total across 4 unseen speakers) — tested WITHOUT Chorus!
STRESS_PROMPTS = {
    "de": [
        ("short_3w", "shout", "Sofort stehen bleiben!"),
        ("shout_long", "shout", "Hört sofort alle auf zu rennen und bleibt genau dort stehen! Die Brücke vor uns stürzt jeden Augenblick in den Fluss!"),
        ("sad_whisper", "sad", "Es tut mir wirklich von Herzen leid, dass ich dich niemals enttäuschen möchte."),
        ("angry_sharp", "angry", "Du hast den Schlüssel schon wieder einfach ohne ein Wort mitgenommen!"),
        ("tongue_twister", "warm", "Fischers Fritz fischt frische Fische und bringt sie zügig zurück in den kleinen Hafen."),
    ],
    "en": [
        ("short_3w", "shout", "Stop right now!"),
        ("shout_long", "shout", "Everybody step back from the edge right now! The wooden bridge ahead is about to collapse into the river!"),
        ("sad_whisper", "sad", "I am truly sorry from the bottom of my heart because I never wanted to let you down."),
        ("angry_sharp", "angry", "You walked out with the spare keys again without saying a single word to anyone!"),
        ("tongue_twister", "warm", "Six slippery snails slid slowly southward along the wet sandstone wall before sunrise."),
    ],
}


class EvalLarge17(Large17Engine):
    def pack(self, prompt, spec, reference, n):
        prefix = spec.get("assistant_prefix")
        if prefix is not None:
            prompt, packed_spec = prefix.extend(prompt, spec)
            ids, mask = super().pack(prompt, packed_spec, reference, n)
            rows = self.proc._build_audio_rows(
                prefix.codes.to(ids.device), self.model.config.audio_assistant_slot_token_id,
            )
            ids = torch.cat((ids, rows.unsqueeze(0).expand(n, -1, -1)), dim=1)
            mask = torch.cat((mask, mask.new_ones((n, len(rows)))), dim=1)
            return ids, mask
        return super().pack(prompt, spec, reference, n)


def asr_batch(waves_48k):
    out = []
    for i in range(0, len(waves_48k), 4):
        clips = []
        for w in waves_48k[i:i + 4]:
            w16 = np.clip(resample_poly(w, 1, 3), -1, 1).astype("<f4") if len(w) >= 2400 else np.zeros(1600, "<f4")
            clips.append(base64.b64encode(w16.tobytes()).decode("ascii"))
        r = httpx.post(ASR_URL, json={"audio": clips}, timeout=60)
        r.raise_for_status()
        for item in r.json()["results"]:
            ts = item.get("timestamps", [])
            out.append((" ".join(t["word"] for t in ts).strip(), ts))
    return out


def embed_48k(spk_model, wav):
    if len(wav) < 9600:
        return None
    w16 = resample_poly(wav, 1, 3).astype(np.float32)
    return spk_model.embed(w16) if float(np.mean(w16 * w16)) >= 1e-7 else None


def make_spec(piece, lang, *, cfg_override=None, is_continuation=False):
    general, instruction, neutral, seconds, guidance = prompts(piece, lang, "large17", is_continuation=is_continuation)
    identity = "Use the same speaker as the reference audio. Preserve that speaker's voice identity."
    instruction = instruction.replace("GENERAL: ", f"GENERAL: {identity} ", 1)
    neutral = neutral.replace("GENERAL: ", f"GENERAL: {identity} ", 1)
    spec = build({"text": piece.text, "script": piece.text, "general": general},
                 "structured", lang, seconds=seconds, literal=instruction, reference_identity=True)
    spec["unconditional"] = neutral
    if cfg_override is not None:
        guidance = cfg_override
    return spec, seconds, guidance


def eval_persist(engine, spk_model, ref_path, ref_emb, lang, *, use_prefix=False, use_chorus=False, save_tag=None):
    chorus = Chorus(engine, ref_path, reward_mode="speaker_wer") if use_chorus else None
    turn_wavs = {"turn1": [], "turn2": []}
    turn_texts = {"turn1": [], "turn2": []}
    fb = 0
    session_anchor = prev_anchor = None

    for tname in ("turn1", "turn2"):
        ctx = VoiceContext(prev_anchor, session_anchor=session_anchor)
        for ti, piece in enumerate(PERSIST_SCRIPTS[lang][tname]):
            is_cont = bool(use_prefix and ctx.history and ctx.style == piece.style)
            spec, seconds, guidance = make_spec(piece, lang, cfg_override=1.0, is_continuation=is_cont)
            prefix = ctx.assistant_prefix(next_frames=spec["frames"]) if use_prefix else None
            if prefix is not None:
                spec["assistant_prefix"] = prefix
            if use_prefix and ctx.anchor is not None:
                spec["codec_prefix"] = ctx.anchor.codes
            if use_chorus:
                spec["speaker_anchor"] = ctx.anchor or ctx.previous
                if ctx.first_anchor is not None: spec["first_anchor"] = ctx.first_anchor
                if ctx.session_anchor is not None: spec["session_anchor"] = ctx.session_anchor

            chunks = []
            if use_chorus:
                rem, rep = chorus.generate(
                    engine, spec, piece, seconds, guidance, ref_path,
                    lambda w: (chunks.append(w.copy()), False)[1], lambda: False, seed=777 + ti,
                )
                if rep is not None and "anchor_codes" in rep:
                    ctx.remember_anchor(piece.style, rep["anchor_codes"], rep["anchor_audio"])
                if rem:
                    fb += 1
                    sp = piece if rem == piece.text else SpeechPiece(piece.style, (rem,))
                    fspec, _, fg = make_spec(sp, lang, cfg_override=1.0)
                    engine.generate(fspec, streaming=True, guidance=fg, reference_path=ref_path,
                                    temperature=0.66, seed=778 + ti, chunk_frames=10, first_chunk_frames=3,
                                    on_audio=lambda w: (chunks.append(w.copy()), False)[1])
                    ctx.remember(piece.style, engine.last_codes[0], fspec)
                else:
                    if prefix is not None: ctx.record_continuation(prefix)
                    ctx.remember(piece.style, engine.last_codes[0], spec)
            else:
                with codec_prefix(spec.get("codec_prefix")):
                    engine.generate(spec, streaming=True, guidance=guidance, reference_path=ref_path,
                                    temperature=0.66, seed=777 + ti, chunk_frames=10, first_chunk_frames=3,
                                    on_audio=lambda w: (chunks.append(w.copy()), False)[1])
                w_take = np.concatenate(chunks) if chunks else np.zeros(4800, np.float32)
                if prefix is not None: ctx.record_continuation(prefix)
                ctx.remember(piece.style, engine.last_codes[0], spec)
                ctx.remember_anchor(piece.style, engine.last_codes[0], w_take[-ANCHOR_SAMPLES:])

            w_take = np.concatenate(chunks) if chunks else np.zeros(4800, np.float32)
            turn_wavs[tname].append(w_take)
            turn_texts[tname].append(piece.text)

        prev_anchor = ctx.anchor
        if tname == "turn1" and ctx.first_anchor is not None:
            session_anchor = ctx.first_anchor

    takes = turn_wavs["turn1"] + turn_wavs["turn2"]
    texts = turn_texts["turn1"] + turn_texts["turn2"]
    if save_tag:
        sil = np.zeros(int(0.25 * SR), np.float32)
        sf.write(WAV_DIR / f"{save_tag}_turn1.wav", np.concatenate([x for w in turn_wavs["turn1"] for x in (w, sil)][:-1]), SR)

    embs = [embed_48k(spk_model, w) for w in takes]
    ref_sims = [float(e @ ref_emb) for e in embs if e is not None]
    adj = [float(embs[k] @ embs[k + 1]) for k in (0, 1, 3) if embs[k] is not None and embs[k + 1] is not None]
    e1 = embed_48k(spk_model, np.concatenate(turn_wavs["turn1"]))
    e2 = embed_48k(spk_model, np.concatenate(turn_wavs["turn2"]))
    xturn = float(e1 @ e2) if (e1 is not None and e2 is not None) else 0.0

    asr_res = asr_batch(takes)
    wers, tails_ok, extra_total = [], 0, 0
    for tgt, (hyp, _) in zip(texts, asr_res):
        tt, ht = boundary_tokens(tgt), boundary_tokens(hyp)
        al = align_prefix(tt, ht, final=True)
        wers.append(al["prefix_wer"])
        if al["matches"] and al["matches"][-1][0] == len(tt) - 1:
            tails_ok += 1
            extra_total += max(0, (len(ht) - 1) - al["matches"][-1][1])
    return {
        "ref_cos": round(float(np.mean(ref_sims)), 4),
        "ref_min": round(float(np.min(ref_sims)), 4),
        "adj_mean": round(float(np.mean(adj)), 4),
        "adj_min": round(float(np.min(adj)), 4),
        "cross_turn": round(xturn, 4),
        "wer": round(float(np.mean(wers)), 4),
        "tails_ok": tails_ok,
        "extra_words": extra_total,
        "fb": fb,
    }


def eval_stress(engine, spk_model, ref_path, ref_emb, lang, save_prefix=None):
    """Direct (no-Chorus!) 5-case expressive cutoff & babble stress test per speaker."""
    waves, texts, names = [], [], []
    for i, (cname, style, txt) in enumerate(STRESS_PROMPTS[lang]):
        piece = SpeechPiece(style, (txt,))
        spec, _, guidance = make_spec(piece, lang)
        chunks = []
        engine.generate(spec, streaming=True, guidance=guidance, reference_path=ref_path,
                        temperature=0.72, seed=900 + i, chunk_frames=10, first_chunk_frames=3,
                        on_audio=lambda w: (chunks.append(w.copy()), False)[1])
        w = np.concatenate(chunks) if chunks else np.zeros(4800, np.float32)
        if save_prefix and cname in {"shout_long", "sad_whisper"}:
            sf.write(WAV_DIR / f"{save_prefix}_{cname}.wav", w, SR)
        waves.append(w); texts.append(txt); names.append(cname)

    asr_res = asr_batch(waves)
    cutoffs = babbles = extra_w = 0
    wers, refs = [], []
    for cname, w, tgt, (hyp, ts) in zip(names, waves, texts, asr_res):
        tt, ht = boundary_tokens(tgt), boundary_tokens(hyp)
        al = align_prefix(tt, ht, final=True)
        wers.append(al["prefix_wer"])
        m = al["matches"]
        tail_ok = bool(m and m[-1][0] == len(tt) - 1)
        if not tail_ok:
            cutoffs += 1
        ex = max(0, (len(ht) - 1) - m[-1][1]) if tail_ok else 0
        last_end = float(ts[m[-1][1]]["end"]) if (tail_ok and 0 <= m[-1][1] < len(ts)) else len(w) / SR
        trailing_s = max(0.0, len(w) / SR - last_end)
        if ex >= 1 or (tail_ok and trailing_s > 1.15):
            babbles += 1
        extra_w += ex
        e = embed_48k(spk_model, w)
        if e is not None:
            refs.append(float(e @ ref_emb))
    return {
        "n": len(names),
        "cutoffs": cutoffs,
        "babbles": babbles,
        "extra_words": extra_w,
        "mean_wer": round(float(np.mean(wers)), 4),
        "ref_cos": round(float(np.mean(refs)), 4),
    }


def main():
    install_codec_primer()
    REV = "80973b899d203ecce852298e71ed7a3ecf11ac8d"
    MODELS["large17"]["revision"] = REV
    adapter_dir = Path("/mnt/block-storage/humaneness/gp-dpo-pilot/adapter_gp_dpo")
    candidates = [
        ("base_large17", None),
        ("gp_dpo_half", adapter_dir / "gp-dpo-half.safetensors"),
        ("gp_dpo_epoch1", adapter_dir / "gp-dpo-epoch-1.safetensors"),
    ]
    spk_model = SpeakerModel()
    canon_embs = {spk: embed_48k(spk_model, sf.read(REF_DIR / f"{spk}_9s_norm.wav", dtype="float32")[0]) for spk, _ in SPEAKERS}

    engine = EvalLarge17()
    fused = engine.fast.local_frame
    if hasattr(fused, "fallback"): engine.fast.local_frame = fused.fallback
    engine.fast.graph_limit = 32
    if engine.fast.semantic is not None:
        from semantic_graph import BUCKET
        sg = engine.fast.semantic
        sg.limit = 12
        op = sg.prepare
        def sp(ids, budget):
            cap = ((ids.shape[1] + budget + BUCKET - 1) // BUCKET) * BUCKET
            if (ids.shape[0], cap) not in sg.banks:
                torch.cuda.synchronize(engine.device)
                while len(sg.banks) >= sg.limit: sg.banks.popitem(last=False)
                gc.collect(); torch.cuda.synchronize(engine.device)
            b = op(ids, budget)
            if not getattr(b, "_sw", False):
                od = b.decode
                def sd(si, sm):
                    c = b.graph is None
                    if c: torch.cuda.synchronize(engine.device)
                    o = od(si, sm)
                    if c: torch.cuda.synchronize(engine.device)
                    return o
                b.decode = sd; b._sw = True
            return b
        sg.prepare = sp

    original_weights = {}
    results = {}

    for label, ckpt in candidates:
        if ckpt is not None and not ckpt.exists():
            continue
        if ckpt is None:
            # Restore original if already modified
            if original_weights:
                with torch.no_grad():
                    for name, w0 in original_weights.items():
                        engine.model.get_submodule(name).weight.copy_(w0.to(engine.device))
        else:
            apply_native_adapter(engine.model, ckpt, REV, original=original_weights)
        engine.fast.clear_graphs()
        torch.cuda.synchronize(engine.device)
        print(f"\n=== EVALUATING {label} (4 unseen speakers) ===", flush=True)

        m1_all, m2_all, m4_all, st_all = {}, {}, {}, {}
        for spk, lang in SPEAKERS:
            ref_path = REF_DIR / f"{spk}_9s_norm.wav"
            m1_all[spk] = eval_persist(engine, spk_model, ref_path, canon_embs[spk], lang, use_prefix=False, use_chorus=False)
            m2_all[spk] = eval_persist(engine, spk_model, ref_path, canon_embs[spk], lang, use_prefix=True, use_chorus=False,
                                       save_tag=f"{label}_M2_{spk}" if spk in {"de_female_mls", "en_male_libri"} else None)
            m4_all[spk] = eval_persist(engine, spk_model, ref_path, canon_embs[spk], lang, use_prefix=True, use_chorus=True)
            st_all[spk] = eval_stress(engine, spk_model, ref_path, canon_embs[spk], lang,
                                      save_prefix=f"{label}_{spk}" if spk in {"de_male_thorsten", "en_female_libri"} else None)
            print(f"  {spk:17s} | M1 ref={m1_all[spk]['ref_cos']:.3f} wer={m1_all[spk]['wer']:.3f} | "
                  f"M2 ref={m2_all[spk]['ref_cos']:.3f} adjMin={m2_all[spk]['adj_min']:.3f} wer={m2_all[spk]['wer']:.3f} | "
                  f"M4 ref={m4_all[spk]['ref_cos']:.3f} adjMin={m4_all[spk]['adj_min']:.3f} | "
                  f"STRESS cut={st_all[spk]['cutoffs']}/5 bab={st_all[spk]['babbles']}/5 wer={st_all[spk]['mean_wer']:.3f} ref={st_all[spk]['ref_cos']:.3f}",
                  flush=True)

        def agg_p(d):
            vs = list(d.values())
            return {
                "ref_cos": round(float(np.mean([v["ref_cos"] for v in vs])), 4),
                "ref_min": round(float(np.mean([v["ref_min"] for v in vs])), 4),
                "adj_mean": round(float(np.mean([v["adj_mean"] for v in vs])), 4),
                "adj_min": round(float(np.mean([v["adj_min"] for v in vs])), 4),
                "cross_turn": round(float(np.mean([v["cross_turn"] for v in vs])), 4),
                "wer": round(float(np.mean([v["wer"] for v in vs])), 4),
                "tails_ok": f"{sum(v['tails_ok'] for v in vs)}/20",
                "extra_words": sum(v["extra_words"] for v in vs),
                "fb": sum(v["fb"] for v in vs),
            }

        vs_s = list(st_all.values())
        agg_s = {
            "cutoffs": f"{sum(v['cutoffs'] for v in vs_s)}/20",
            "babbles": f"{sum(v['babbles'] for v in vs_s)}/20",
            "extra_words": sum(v["extra_words"] for v in vs_s),
            "mean_wer": round(float(np.mean([v["mean_wer"] for v in vs_s])), 4),
            "ref_cos": round(float(np.mean([v["ref_cos"] for v in vs_s])), 4),
        }
        results[label] = {
            "agg_M1_direct_calm": agg_p(m1_all),
            "agg_M2_direct_prefix": agg_p(m2_all),
            "agg_M4_chorus_prefix": agg_p(m4_all),
            "agg_stress_20": agg_s,
            "per_speaker": {"M1": m1_all, "M2": m2_all, "M4": m4_all, "stress": st_all},
        }
        print(f"  >>> AGG {label}: M1={results[label]['agg_M1_direct_calm']} | M2={results[label]['agg_M2_direct_prefix']} | M4={results[label]['agg_M4_chorus_prefix']} | STRESS={agg_s}", flush=True)

    (OUT / "eval_summary.json").write_text(json.dumps(results, indent=2))
    print("\n=== EVAL COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
