"""Multi-speaker Base Large 1.7 (NO LoRA) Speaker Persistence & Chorus Search Study."""
import base64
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
os.environ.setdefault("HVS_LARGE17_CACHE", "/mnt/block-storage/humaneness/hub")
os.environ.setdefault("HVS_RL_PRECISION", "bf16_merged")
os.environ.setdefault("HVS_FAST_SAMPLE", "1")
os.environ.setdefault("HVS_SEMANTIC_CUDA_GRAPH", "1")
os.environ.setdefault("HVS_SEMANTIC_BANKS", "12")
os.environ.setdefault("HVS_CODEC_GRAPH", "1")
os.environ.setdefault("HVS_CODEC_FUSED", "1")
os.environ.setdefault("HVS_LOCAL_TRITON", "1")
os.environ.setdefault("SMALL_BOUNDARY_ASR_URL", "http://127.0.0.1:8822")
os.environ["ROBBY_CHORUS"] = "1"
os.environ["ROBBY_CHORUS_REWARD"] = "speaker_wer"
os.environ["ROBBY_CODEC_PRIME"] = "1"
os.environ["ROBBY_CHORUS_CONTINUITY"] = "1"
os.environ["ROBBY_TURN_VOICE_ANCHOR"] = "1"
os.environ.pop("ROBBY_LARGE17_LORA", None)  # STRICTLY BASE MODEL — NO LORA!

from acting_models import MODELS
from asr_chunk_search import align_prefix
from chorus import Chorus, _median_f0_hz, _rms_db
from codec_continuity import codec_prefix, install_codec_primer
from large17_engine import Large17Engine
from performance import SpeechPiece, prompts
from prompting import build
from speaker import SpeakerModel
from streaming_boundaries import boundary_tokens
from voice_context import ANCHOR_SAMPLES, LARGE_REFERENCE_MAX_FRAMES, VoiceContext

STUDY_DIR = Path("/mnt/block-storage/humaneness/base_persistence_study")
REF_DIR = STUDY_DIR / "refs"
WAV_DIR = STUDY_DIR / "wavs"
WAV_DIR.mkdir(parents=True, exist_ok=True)
ASR_URL = "http://127.0.0.1:8822/batch/parakeet_ultra"
SR = 48000

SPEAKERS = [
    ("de_male_thorsten", "de"),
    ("de_female_mls", "de"),
    ("en_male_libri", "en"),
    ("en_female_libri", "en"),
]

# Multi-take Turn 1 (1 + 2 + 2 = 5 sentences) and Turn 2 (2 + 2 = 4 sentences)
SCRIPTS = {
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
        "shout_recover": [
            SpeechPiece("warm", ("Alles ist hier ganz entspannt und ruhig.",)),
            SpeechPiece("shout", ("Alle raus hier! Das Wasser steigt sofort! Lauft schnell die Treppe hoch!",)),
            SpeechPiece("warm", ("Puh, das war nur eine Übung. Jetzt reden wir ganz ruhig weiter.",)),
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
        "shout_recover": [
            SpeechPiece("warm", ("Everything here is calm and completely under control.",)),
            SpeechPiece("shout", ("Everybody out right now! The water is rising fast! Run straight up the stairs!",)),
            SpeechPiece("warm", ("Alright, that was just a drill. Let us keep talking in a calm voice now.",)),
        ],
    },
}


class StudyLarge17(Large17Engine):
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
        context = spec.get("recent_voice")
        if context is not None:
            if reference is None:
                reference = context
            else:
                limit = LARGE_REFERENCE_MAX_FRAMES - len(context)
                reference = torch.cat((reference[:limit], context))
        return super().pack(prompt, spec, reference, n)


def asr_batch(waves_48k):
    out = []
    for i in range(0, len(waves_48k), 4):
        clips = []
        for w in waves_48k[i:i + 4]:
            w16 = np.clip(resample_poly(w, 1, 3), -1, 1).astype("<f4")
            clips.append(base64.b64encode(w16.tobytes()).decode("ascii"))
        r = httpx.post(ASR_URL, json={"audio": clips}, timeout=60)
        r.raise_for_status()
        for item in r.json()["results"]:
            out.append(" ".join(t["word"] for t in item["timestamps"]).strip())
    return out


def embed_48k(spk_model, wav):
    w16 = resample_poly(wav, 1, 3).astype(np.float32)
    if len(w16) < 3200:
        return None
    return spk_model.embed(w16)


def make_spec(piece, lang, *, include_identity=True, naive_single_line=False, cfg_override=None, is_continuation=False):
    general, instruction, neutral, seconds, guidance = prompts(piece, lang, "large17", is_continuation=is_continuation)
    if naive_single_line:
        instruction = f"GENERAL: Natural conversation.\nSCRIPT:\n(naturally) [{seconds:.2f} seconds duration] {piece.text}"
        neutral = f"GENERAL: Clean close-mic speech.\nSCRIPT:\n(Natural, clear speech.) [{seconds:.2f} seconds duration] {piece.text}"
    elif include_identity:
        identity = "Use the same speaker as the reference audio. Preserve that speaker's voice identity."
        instruction = instruction.replace("GENERAL: ", f"GENERAL: {identity} ", 1)
        neutral = neutral.replace("GENERAL: ", f"GENERAL: {identity} ", 1)
    spec = build(
        {"text": piece.text, "script": piece.text, "general": general},
        "structured", lang, seconds=seconds, literal=instruction,
        reference_identity=include_identity,
    )
    spec["unconditional"] = neutral
    if cfg_override is not None:
        guidance = cfg_override
    return spec, seconds, guidance


def run_dialogue(engine, spk_model, ref_path, canon_ref_emb, lang, mode_cfg, save_prefix=None):
    """Run Turn 1 (3 takes) + Turn 2 (2 takes) and compute full persistence metrics."""
    use_chorus = mode_cfg.get("chorus", False)
    use_prefix = mode_cfg.get("prefix", False)
    use_codec = mode_cfg.get("codec", False)
    use_dual_ref = mode_cfg.get("dual_ref", False)
    include_id = mode_cfg.get("include_identity", True)
    naive = mode_cfg.get("naive", False)
    cfg_val = mode_cfg.get("cfg", 1.0)
    temp_val = mode_cfg.get("temp", 0.66)

    chorus = Chorus(engine, ref_path, reward_mode="speaker_wer") if use_chorus else None
    t0 = time.perf_counter()

    turn_wavs = {"turn1": [], "turn2": []}
    turn_texts = {"turn1": [], "turn2": []}
    fallbacks = 0
    session_anchor = None
    prev_turn_anchor = None

    for turn_name in ("turn1", "turn2"):
        ctx = VoiceContext(prev_turn_anchor, session_anchor=session_anchor)
        for take_i, piece in enumerate(SCRIPTS[lang][turn_name]):
            is_cont = bool(use_prefix and ctx.history and ctx.style == piece.style)
            spec, seconds, guidance = make_spec(
                piece, lang, include_identity=include_id, naive_single_line=naive,
                cfg_override=cfg_val, is_continuation=is_cont,
            )
            prefix = ctx.assistant_prefix(next_frames=spec["frames"]) if use_prefix else None
            if prefix is not None:
                spec["assistant_prefix"] = prefix
            elif use_dual_ref and ctx.anchor is not None and ctx.anchor.style == piece.style:
                spec["recent_voice"] = ctx.anchor.codes[-60:]
            if use_codec and ctx.anchor is not None:
                spec["codec_prefix"] = ctx.anchor.codes
            if use_chorus:
                spec["speaker_anchor"] = ctx.anchor or ctx.previous
                if ctx.first_anchor is not None:
                    spec["first_anchor"] = ctx.first_anchor
                if ctx.session_anchor is not None:
                    spec["session_anchor"] = ctx.session_anchor

            chunks = []
            if use_chorus:
                remaining, report = chorus.generate(
                    engine, spec, piece, seconds, guidance, ref_path,
                    lambda w: (chunks.append(w.copy()), False)[1],
                    lambda: False, seed=777 + take_i,
                )
                if report is not None and "anchor_codes" in report:
                    ctx.remember_anchor(piece.style, report["anchor_codes"], report["anchor_audio"])
                if remaining:
                    fallbacks += 1
                    # Direct fallback for remaining suffix
                    suf_piece = piece if remaining == piece.text else SpeechPiece(piece.style, (remaining,))
                    fspec, _, fguid = make_spec(suf_piece, lang, include_identity=include_id, cfg_override=cfg_val)
                    if use_codec and report is not None and report.get("emitted_codes") is not None:
                        fspec["codec_prefix"] = report["emitted_codes"][-25:]
                    with codec_prefix(fspec.get("codec_prefix")):
                        engine.generate(
                            fspec, streaming=True, guidance=fguid, reference_path=ref_path,
                            temperature=temp_val, seed=778 + take_i,
                            chunk_frames=10, first_chunk_frames=3,
                            on_audio=lambda w: (chunks.append(w.copy()), False)[1],
                        )
                    ctx.remember(piece.style, engine.last_codes[0], fspec)
                else:
                    if prefix is not None:
                        ctx.record_continuation(prefix)
                    ctx.remember(piece.style, engine.last_codes[0], spec)
            else:
                with codec_prefix(spec.get("codec_prefix")):
                    engine.generate(
                        spec, streaming=True, guidance=guidance, reference_path=ref_path,
                        temperature=temp_val, seed=777 + take_i,
                        chunk_frames=10, first_chunk_frames=3,
                        on_audio=lambda w: (chunks.append(w.copy()), False)[1],
                    )
                wav_take = np.concatenate(chunks) if chunks else np.zeros(4800, np.float32)
                if prefix is not None:
                    ctx.record_continuation(prefix)
                ctx.remember(piece.style, engine.last_codes[0], spec)
                ctx.remember_anchor(piece.style, engine.last_codes[0], wav_take[-ANCHOR_SAMPLES:])

            wav_take = np.concatenate(chunks) if chunks else np.zeros(4800, np.float32)
            turn_wavs[turn_name].append(wav_take)
            turn_texts[turn_name].append(piece.text)

        prev_turn_anchor = ctx.anchor
        if turn_name == "turn1" and ctx.first_anchor is not None:
            session_anchor = ctx.first_anchor

    wall_s = time.perf_counter() - t0
    all_takes = turn_wavs["turn1"] + turn_wavs["turn2"]
    all_texts = turn_texts["turn1"] + turn_texts["turn2"]
    total_audio_s = sum(len(w) / SR for w in all_takes)

    if save_prefix is not None:
        sil = np.zeros(int(0.25 * SR), np.float32)
        t1_cat = np.concatenate([x for w in turn_wavs["turn1"] for x in (w, sil)][:-1])
        t2_cat = np.concatenate([x for w in turn_wavs["turn2"] for x in (w, sil)][:-1])
        sf.write(WAV_DIR / f"{save_prefix}_turn1.wav", t1_cat, SR)
        sf.write(WAV_DIR / f"{save_prefix}_turn2.wav", t2_cat, SR)

    # Metrics
    embs = [embed_48k(spk_model, w) for w in all_takes]
    ref_sims = [float(e @ canon_ref_emb) for e in embs if e is not None]

    # Within-turn adjacent similarities
    adj_sims = []
    for k in (0, 1, 3):  # (0,1), (1,2) in turn1; (3,4) in turn2
        if embs[k] is not None and embs[k + 1] is not None:
            adj_sims.append(float(embs[k] @ embs[k + 1]))

    # All-pairs min across all 5 takes
    all_pairs = []
    for i in range(len(embs)):
        for j in range(i + 1, len(embs)):
            if embs[i] is not None and embs[j] is not None:
                all_pairs.append(float(embs[i] @ embs[j]))

    # Cross-turn cosine (mean Turn 1 emb vs mean Turn 2 emb)
    e1 = embed_48k(spk_model, np.concatenate(turn_wavs["turn1"]))
    e2 = embed_48k(spk_model, np.concatenate(turn_wavs["turn2"]))
    cross_turn = float(e1 @ e2) if (e1 is not None and e2 is not None) else 0.0

    # Max dB and F0 jump across adjacent takes
    w16s = [resample_poly(w, 1, 3).astype(np.float32) for w in all_takes]
    dbs = [_rms_db(w) for w in w16s]
    f0s = [_median_f0_hz(w) for w in w16s]
    db_jumps = [abs(dbs[k + 1] - dbs[k]) for k in (0, 1, 3) if dbs[k] is not None and dbs[k + 1] is not None]
    f0_jumps = [abs(12.0 * math.log2(f0s[k + 1] / f0s[k])) for k in (0, 1, 3) if f0s[k] and f0s[k + 1]]

    # ASR WER & tail completeness
    hyps = asr_batch(all_takes)
    wers = []
    tails_ok = 0
    for tgt, hyp in zip(all_texts, hyps):
        tt = boundary_tokens(tgt)
        ht = boundary_tokens(hyp)
        al = align_prefix(tt, ht, final=True)
        wers.append(al["prefix_wer"])
        if al["matches"] and al["matches"][-1][0] == len(tt) - 1:
            tails_ok += 1

    return {
        "ref_cos_mean": round(float(np.mean(ref_sims)), 4),
        "ref_cos_min": round(float(np.min(ref_sims)), 4),
        "adj_mean": round(float(np.mean(adj_sims)), 4),
        "adj_min": round(float(np.min(adj_sims)), 4),
        "all_min": round(float(np.min(all_pairs)), 4),
        "cross_turn_cos": round(cross_turn, 4),
        "db_max": round(float(max(db_jumps)) if db_jumps else 0.0, 2),
        "f0_max_st": round(float(max(f0_jumps)) if f0_jumps else 0.0, 2),
        "mean_wer": round(float(np.mean(wers)), 4),
        "tails_ok": f"{tails_ok}/{len(all_takes)}",
        "fallbacks": fallbacks,
        "audio_s": round(total_audio_s, 2),
        "wall_s": round(wall_s, 2),
        "rtf": round(wall_s / max(0.1, total_audio_s), 3),
    }


def main():
    install_codec_primer()
    MODELS["large17"]["revision"] = "80973b899d203ecce852298e71ed7a3ecf11ac8d"
    print("Loading BASE Humaneness Voice Large 1.7 (NO LoRA)...", flush=True)
    engine = StudyLarge17()
    fused = engine.fast.local_frame
    if hasattr(fused, "fallback"):
        engine.fast.local_frame = fused.fallback
    engine.fast.graph_limit = 32
    if engine.fast.semantic is not None:
        import gc
        from semantic_graph import BUCKET
        sg = engine.fast.semantic
        sg.limit = 12
        orig_prep = sg.prepare
        def safe_prep(ids, budget):
            cap = ((ids.shape[1] + budget + BUCKET - 1) // BUCKET) * BUCKET
            key = (ids.shape[0], cap)
            if key not in sg.banks:
                torch.cuda.synchronize(engine.device)
                while len(sg.banks) >= sg.limit:
                    sg.banks.popitem(last=False)
                gc.collect()
                torch.cuda.synchronize(engine.device)
            bank = orig_prep(ids, budget)
            if not getattr(bank, "_sw", False):
                od = bank.decode
                def sd(si, sm):
                    c = bank.graph is None
                    if c: torch.cuda.synchronize(engine.device)
                    o = od(si, sm)
                    if c: torch.cuda.synchronize(engine.device)
                    return o
                bank.decode = sd; bank._sw = True
            return bank
        sg.prepare = safe_prep
    spk_model = SpeakerModel()

    # Canonical reference embedding per speaker (always evaluated against 9s_norm)
    canon_embs = {}
    for spk, _ in SPEAKERS:
        w, sr = sf.read(REF_DIR / f"{spk}_9s_norm.wav", dtype="float32")
        canon_embs[spk] = embed_48k(spk_model, w)

    results = {"part_a_ref_length": {}, "part_b_methods": {}}

    # === PART A: Reference Length & Loudness Ablation (fixed B2: Prefix + Codec, CFG 1.0, temp 0.66) ===
    print("\n=== PART A: Reference Length & Loudness Ablation (Base Large 1.7, NO LoRA) ===", flush=True)
    base_cfg = {"prefix": True, "codec": True, "cfg": 1.0, "temp": 0.66, "include_identity": True}
    for ref_var in ("5s_raw", "5s_norm", "9s_raw", "9s_norm", "14s_norm"):
        results["part_a_ref_length"][ref_var] = {}
        for spk, lang in SPEAKERS:
            ref_path = REF_DIR / f"{spk}_{ref_var}.wav"
            m = run_dialogue(engine, spk_model, ref_path, canon_embs[spk], lang, base_cfg)
            results["part_a_ref_length"][ref_var][spk] = m
            print(f"  [A] {ref_var:8s} | {spk:17s} | ref={m['ref_cos_mean']:.3f} adjMin={m['adj_min']:.3f} allMin={m['all_min']:.3f} xTurn={m['cross_turn_cos']:.3f} wer={m['mean_wer']:.3f} tails={m['tails_ok']}", flush=True)

    # === PART B: Prompting, Prefix, Dual-Ref Ablation & Chorus Search (on 9s_norm) ===
    print("\n=== PART B: Conditioning, Prompting & Chorus Search Ablation (Base Large 1.7, NO LoRA) ===", flush=True)
    methods = [
        ("M0_naive_cfg20",       {"naive": True, "include_identity": False, "prefix": False, "codec": False, "cfg": 2.0, "temp": 0.80, "chorus": False}),
        ("M1_calm_prompt_cfg10", {"naive": False, "include_identity": True,  "prefix": False, "codec": False, "cfg": 1.0, "temp": 0.66, "chorus": False}),
        ("M2_prefix_codec_cfg10",{"naive": False, "include_identity": True,  "prefix": True,  "codec": True,  "cfg": 1.0, "temp": 0.66, "chorus": False}),
        ("M3_dual_ref_chimera",  {"naive": False, "include_identity": True,  "prefix": False, "codec": True,  "dual_ref": True, "cfg": 1.0, "temp": 0.66, "chorus": False}),
        ("M4_chorus_n4_cfg10",   {"naive": False, "include_identity": True,  "prefix": True,  "codec": True,  "cfg": 1.0, "temp": 0.66, "chorus": True}),
        ("M5_chorus_n4_cfg15",   {"naive": False, "include_identity": True,  "prefix": True,  "codec": True,  "cfg": 1.5, "temp": 0.66, "chorus": True}),
    ]
    for mname, mcfg in methods:
        results["part_b_methods"][mname] = {}
        for spk, lang in SPEAKERS:
            ref_path = REF_DIR / f"{spk}_9s_norm.wav"
            save_p = f"{mname}_{spk}" if mname in {"M0_naive_cfg20", "M2_prefix_codec_cfg10", "M4_chorus_n4_cfg10"} else None
            m = run_dialogue(engine, spk_model, ref_path, canon_embs[spk], lang, mcfg, save_prefix=save_p)
            results["part_b_methods"][mname][spk] = m
            print(f"  [B] {mname:21s} | {spk:17s} | ref={m['ref_cos_mean']:.3f} adjMin={m['adj_min']:.3f} allMin={m['all_min']:.3f} xTurn={m['cross_turn_cos']:.3f} f0={m['f0_max_st']:.1f}st db={m['db_max']:.1f} wer={m['mean_wer']:.3f} tails={m['tails_ok']} fb={m['fallbacks']}", flush=True)

    # Aggregate summaries
    def agg(block):
        out = {}
        for k, spk_map in block.items():
            vals = list(spk_map.values())
            out[k] = {
                "ref_cos_mean": round(float(np.mean([v["ref_cos_mean"] for v in vals])), 4),
                "ref_cos_min": round(float(np.mean([v["ref_cos_min"] for v in vals])), 4),
                "adj_mean": round(float(np.mean([v["adj_mean"] for v in vals])), 4),
                "adj_min": round(float(np.mean([v["adj_min"] for v in vals])), 4),
                "all_min": round(float(np.mean([v["all_min"] for v in vals])), 4),
                "cross_turn_cos": round(float(np.mean([v["cross_turn_cos"] for v in vals])), 4),
                "db_max": round(float(np.mean([v["db_max"] for v in vals])), 2),
                "f0_max_st": round(float(np.mean([v["f0_max_st"] for v in vals])), 2),
                "mean_wer": round(float(np.mean([v["mean_wer"] for v in vals])), 4),
                "fallbacks": sum(v["fallbacks"] for v in vals),
                "mean_rtf": round(float(np.mean([v["rtf"] for v in vals])), 3),
            }
        return out

    results["agg_part_a"] = agg(results["part_a_ref_length"])
    results["agg_part_b"] = agg(results["part_b_methods"])
    (STUDY_DIR / "summary.json").write_text(json.dumps(results, indent=2))
    print("\n=== AGGREGATE PART A (4-speaker mean) ===", flush=True)
    for k, v in results["agg_part_a"].items():
        print(f"  {k:10s}: {v}", flush=True)
    print("\n=== AGGREGATE PART B (4-speaker mean) ===", flush=True)
    for k, v in results["agg_part_b"].items():
        print(f"  {k:22s}: {v}", flush=True)

if __name__ == "__main__":
    main()
