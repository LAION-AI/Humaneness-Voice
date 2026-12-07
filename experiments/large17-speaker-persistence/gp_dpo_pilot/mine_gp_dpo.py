"""Pilot A: Fast batch-8 General-Purpose DPO Dataset Miner for Humaneness Voice Large 1.7.

Mines 50/50 balanced preference pairs across 1,000 diverse CC-BY-4.0 voices:
  - 50% Speaker Consistency (Easy + Hard negatives from 8-candidate batches; stop token masked in DPO)
  - 25% Anti-Cutoff (real on-policy premature cutoffs + exact-prefix truncated counterfactuals)
  - 25% Anti-Babble (real on-policy extra words/overruns + same-voice appended babble counterfactuals)
"""
import argparse
import base64
import gc
import json
import math
import os
import random
import sys
import time
from collections import Counter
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
os.environ["HVS_CODEC_GRAPH"] = "0"  # non-streaming batch=8 uses full decode directly
os.environ["HVS_LOCAL_TRITON"] = "1"

from acting_models import MODELS
from asr_chunk_search import align_prefix
from large17_engine import Large17Engine
from performance import SpeechPiece, prompts
from prompting import build
from speaker import SpeakerModel
from streaming_boundaries import boundary_tokens
from voice_context import VoiceContext

OUT = Path("/mnt/block-storage/humaneness/gp-dpo-pilot")
SHARDS = OUT / "shards"
SHARDS.mkdir(parents=True, exist_ok=True)
ASR_URL = "http://127.0.0.1:8822/batch/parakeet_ultra"
SR = 48000

# Diverse, natural, non-overlapping prompt bank (zero overlap with 4-speaker unseen eval!)
PROMPTS = {
    "de": {
        "calm": [
            ("warm", "Wenn du heute Abend noch kurz Zeit hast, können wir in Ruhe über den neuen Entwurf sprechen."),
            ("neutral", "Der Zug nach Hamburg fährt heute fünf Minuten später von Gleis sieben ab."),
            ("warm", "Mach dir keinen Stress wegen gestern, am Ende hat ja doch alles wunderbar geklappt."),
            ("neutral", "Im kleinen Laden neben dem Bahnhof gibt es seit dieser Woche wieder frische Brötchen."),
            ("warm", "Ich mag diese ruhigen Sonntage, an denen man einfach ein gutes Buch aufschlägt und liest."),
            ("neutral", "Bitte denk daran, die Fenster vor dem Gehen richtig zu schließen und das Licht auszumachen."),
            ("warm", "Das klingt nach einer richtig guten Idee, lass uns das direkt morgen früh ausprobieren."),
            ("neutral", "Auf dem Schreibtisch liegen noch zwei Ordner mit den Unterlagen für die nächste Besprechung."),
            ("warm", "Manchmal hilft schon ein kleiner Spaziergang an der frischen Luft, um wieder einen klaren Kopf zu bekommen."),
            ("neutral", "Die neue Softwareversion startet deutlich schneller und verbraucht im Leerlauf spürbar weniger Speicher."),
            ("warm", "Schön, dass du angerufen hast. Ich wollte dir sowieso noch erzählen, wie das Treffen gelaufen ist."),
            ("neutral", "Zuerst steckst du das grüne Kabel ein, danach hältst du den kleinen Knopf drei Sekunden lang gedrückt."),
            ("warm", "Keine Sorge, das kriegen wir Schritt für Schritt zusammen hin. Fang einfach mit dem wichtigsten Punkt an."),
            ("neutral", "Am Nachmittag ziehen ein paar lockere Wolken durch, aber es bleibt bis zum späten Abend trocken."),
        ],
        "cont": [
            ("warm", "Danach können wir noch einen Tee aufsetzen und die offenen Fragen der Reihe nach abhaken."),
            ("neutral", "Falls sich noch etwas kurzfristig ändert, bekommst du direkt eine kurze Nachricht auf dein Handy."),
            ("warm", "Und wenn es heute doch zu spät wird, verschieben wir den Rest einfach entspannt auf morgen Vormittag."),
            ("neutral", "Alle wichtigen Zahlen stehen bereits sauber geordnet auf der zweiten Seite der Zusammenfassung."),
            ("warm", "Du wirst sehen, sobald der erste Schritt geschafft ist, läuft der Rest fast von ganz allein."),
            ("neutral", "Achte dabei vor allem darauf, dass alle Stecker fest sitzen und nichts unter Spannung steht."),
        ],
        "expressive": [
            ("shout", "Halt sofort an! Der Wagen kommt viel zu schnell um die Kurve!"),
            ("shout", "Alle raus aus dem Gebäude! Lasst eure Taschen liegen und geht über die Treppe!"),
            ("shout", "Pass auf, die Kiste rutscht gleich vom Tisch! Greif sie schnell!"),
            ("angry", "Ich habe dir ausdrücklich gesagt, dass du diese Datei nicht ohne Rücksprache löschen sollst."),
            ("angry", "Das ist jetzt schon das dritte Mal diese Woche, dass wir wegen derselben Sache warten müssen."),
            ("sad", "Es tut mir wirklich leid, dass der ganze Aufwand am Ende umsonst war."),
            ("sad", "Manchmal vermisse ich die langen Abende, an denen wir stundenlang am Hafen gesessen haben."),
            ("whisper", "Sei ganz leise, sonst wecken wir die Kinder im Nebenzimmer wieder auf."),
            ("whisper", "Hörst du das leise Rascheln draußen im Garten? Da schleicht wohl wieder der Fuchs herum."),
            ("amused", "Du hast wirklich deinen Regenschirm im Eiscafé stehen lassen, obwohl draußen die Sonne schien?"),
            ("surprised", "Moment mal, hast du das ganze Projekt wirklich an einem einzigen Wochenende fertiggestellt?"),
            ("relieved", "Puh, der Schlüssel lag tatsächlich die ganze Zeit tief unten in der Jackentasche."),
        ],
    },
    "en": {
        "calm": [
            ("warm", "Whenever you have a quiet minute this evening, I would love to hear how your trip went."),
            ("neutral", "The regional train to Bristol leaves ten minutes later today from platform four."),
            ("warm", "Take a deep breath and do not rush it; we have plenty of time to get every detail right."),
            ("neutral", "Please check that the side door is latched and the hallway lights are switched off before leaving."),
            ("warm", "I really enjoy these quiet Sunday mornings when the street outside is still half asleep."),
            ("neutral", "The updated audio pipeline loads faster and uses noticeably less memory during idle periods."),
            ("warm", "That actually sounds like a wonderful plan, let us try it right after lunch tomorrow."),
            ("neutral", "Two folders with the quarterly numbers are sitting on the corner of the conference table."),
            ("warm", "Sometimes a short walk around the block is all it takes to clear your head again."),
            ("neutral", "First connect the power adapter firmly, then hold the small reset button for three full seconds."),
            ("warm", "I am really glad you called. I wanted to tell you how smoothly the workshop turned out."),
            ("neutral", "Light clouds will drift across the valley this afternoon, but the evening should stay dry."),
            ("warm", "Do not worry about the minor mistakes; every single team runs into surprises on day one."),
            ("neutral", "You can store the backup archive on the external drive and verify its checksum afterward."),
            ("warm", "Let us start with the simplest piece first and build momentum one clean step at a time."),
            ("neutral", "The bookstore across from the library now stays open until nine o'clock on Thursdays."),
        ],
        "cont": [
            ("warm", "After that we can make a fresh pot of tea and go through the remaining notes together."),
            ("neutral", "If anything changes before noon, an automatic update will appear directly on your dashboard."),
            ("warm", "And if today ends up getting too busy, we can easily move the second half to tomorrow morning."),
            ("neutral", "Every measurement from the latest run is already summarized cleanly on the second page."),
            ("warm", "You will see that once the opening section clicks into place, the rest flows effortlessly."),
            ("neutral", "Make sure every cable sits flush in its socket before switching the main breaker back on."),
        ],
        "expressive": [
            ("shout", "Stop right there! A delivery truck is coming fast around the blind corner!"),
            ("shout", "Clear the hallway immediately! Leave your bags behind and head straight for the stairs!"),
            ("shout", "Watch out, that heavy crate is tipping off the shelf! Catch it now!"),
            ("angry", "I told you three separate times not to overwrite the shared configuration without asking."),
            ("angry", "You cannot keep showing up forty minutes late and acting like nobody noticed."),
            ("sad", "I am genuinely sorry that all of your hard work ended up being cancelled at the last minute."),
            ("sad", "It still feels strange walking past the old studio knowing the lights will never turn on again."),
            ("whisper", "Keep your voice way down, or we are going to wake everyone sleeping upstairs."),
            ("whisper", "Did you hear that soft tapping outside the window? Something is moving through the bushes."),
            ("amused", "Wait, you actually brought two umbrellas to the beach on the sunniest afternoon of July?"),
            ("surprised", "Hold on, did you honestly rebuild the entire engine by yourself over a single weekend?"),
            ("relieved", "Thank goodness, my passport was sitting in the inner coat pocket the entire time."),
        ],
    },
    "es": {
        "calm": [
            ("warm", "Cuando tengas un momento tranquilo esta tarde, podemos repasar juntos el nuevo borrador."),
            ("neutral", "El tren regional hacia Valencia saldrá cinco minutos más tarde desde el andén cuatro."),
            ("warm", "No te preocupes por el retraso de ayer, al final todo salió mucho mejor de lo esperado."),
            ("neutral", "Por favor comprueba que todas las ventanas queden bien cerradas antes de salir de casa."),
        ],
        "cont": [
            ("warm", "Después podemos preparar un café recién hecho y revisar los últimos detalles con calma."),
            ("neutral", "Si surge algún cambio de última hora, te avisaré enseguida con un mensaje corto."),
        ],
        "expressive": [
            ("shout", "¡Cuidado, frena ahora mismo! ¡Viene un coche demasiado rápido por la esquina!"),
            ("sad", "Siento muchísimo que todo ese esfuerzo no haya dado el resultado que esperabas."),
            ("whisper", "Habla muy bajito para no despertar a los niños en la habitación de al lado."),
            ("amused", "¿De verdad dejaste el paraguas en la cafetería justo el día más soleado del mes?"),
        ],
    },
    "fr": {
        "calm": [
            ("warm", "Si tu as un moment calme ce soir, nous pourrons revoir ensemble la nouvelle version."),
            ("neutral", "Le train régional pour Lyon partira avec cinq minutes de retard depuis la voie sept."),
            ("warm", "Ne t'inquiète pas pour hier, finalement tout s'est réglé beaucoup plus vite que prévu."),
            ("neutral", "Pense bien à fermer les fenêtres et à éteindre la lumière avant de quitter le bureau."),
        ],
        "cont": [
            ("warm", "Ensuite nous pourrons prendre un thé tranquillement et terminer les derniers points."),
            ("neutral", "Si quelque chose change avant midi, tu recevras une petite notification aussitôt."),
        ],
        "expressive": [
            ("shout", "Arrête tout de suite ! Une voiture arrive beaucoup trop vite au bout de la rue !"),
            ("sad", "Je suis vraiment désolé que tout ce travail ait dû être annulé au dernier moment."),
            ("whisper", "Parle tout doucement, sinon nous allons réveiller les enfants dans la pièce voisine."),
            ("amused", "Tu as vraiment oublié ton parapluie au café alors qu'il faisait un soleil magnifique ?"),
        ],
    },
    "nl": {
        "calm": [
            ("warm", "Als je vanavond even rustig de tijd hebt, kunnen we het nieuwe voorstel samen bekijken."),
            ("neutral", "De sprinter naar Utrecht vertrekt vandaag vijf minuten later vanaf spoor vier."),
            ("warm", "Maak je geen zorgen over gisteren, uiteindelijk is alles toch prima op zijn plek gevallen."),
            ("neutral", "Controleer alsjeblieft of alle ramen dicht zijn en het licht uit is voordat je weggaat."),
        ],
        "cont": [
            ("warm", "Daarna zetten we rustig een kop thee en lopen we de laatste punten één voor één door."),
            ("neutral", "Mocht er onderweg nog iets veranderen, dan stuur ik je meteen een kort berichtje."),
        ],
        "expressive": [
            ("shout", "Stop meteen! Er komt een bestelbus veel te hard om de hoek rijden!"),
            ("sad", "Het spijt me echt dat al het harde werk op het laatste moment niet doorging."),
            ("whisper", "Praat heel zachtjes, anders maken we de kinderen in de kamer hiernaast weer wakker."),
            ("amused", "Heb je serieus je paraplu op het terras laten staan op de zonnigste dag van de week?"),
        ],
    },
}


class MinerLarge17(Large17Engine):
    def pack_many(self, specs, reference, neutral=False):
        # All specs in our 8-candidate batch are identical (same prompt + optional assistant_prefix).
        spec = specs[0]
        key = "unconditional" if neutral else "prompt"
        prefix = spec.get("assistant_prefix")
        if prefix is not None:
            prompt, packed_spec = prefix.extend(spec[key], spec)
            ids, mask = super().pack(prompt, packed_spec, reference, len(specs))
            rows = self.proc._build_audio_rows(
                prefix.codes.to(ids.device), self.model.config.audio_assistant_slot_token_id,
            )
            ids = torch.cat((ids, rows.unsqueeze(0).expand(len(specs), -1, -1)), dim=1)
            mask = torch.cat((mask, mask.new_ones((len(specs), len(rows)))), dim=1)
            return ids, mask
        return super().pack(spec[key], spec, reference, len(specs))


def make_spec(piece, lang, *, is_continuation=False):
    general, instruction, neutral, seconds, guidance = prompts(piece, lang, "large17", is_continuation=is_continuation)
    identity = "Use the same speaker as the reference audio. Preserve that speaker's voice identity."
    instruction = instruction.replace("GENERAL: ", f"GENERAL: {identity} ", 1)
    neutral = neutral.replace("GENERAL: ", f"GENERAL: {identity} ", 1)
    spec = build(
        {"text": piece.text, "script": piece.text, "general": general},
        "structured", lang, seconds=seconds, literal=instruction, reference_identity=True,
    )
    spec["unconditional"] = neutral
    return spec, seconds, guidance


def asr_batch_8(waves_48k, client):
    """Transcribe up to 8 48kHz waves in two Parakeet Ultra batch-4 requests."""
    out = []
    for i in range(0, len(waves_48k), 4):
        clips = []
        for w in waves_48k[i:i + 4]:
            if len(w) < 2400:
                w16 = np.zeros(1600, dtype="<f4")
            else:
                w16 = np.clip(resample_poly(w, 1, 3), -1, 1).astype("<f4")
            clips.append(base64.b64encode(w16.tobytes()).decode("ascii"))
        r = client.post(ASR_URL, json={"audio": clips})
        r.raise_for_status()
        for item in r.json()["results"]:
            ts = item.get("timestamps", [])
            out.append((" ".join(t["word"] for t in ts).strip(), ts))
    return out


def embed_48k(spk_model, wav):
    if len(wav) < 9600:
        return None
    w16 = resample_poly(wav, 1, 3).astype(np.float32)
    if float(np.mean(w16 * w16)) < 1e-7:
        return None
    return spk_model.embed(w16)


def score_candidates(waves, codes_list, target_text, ref_emb, prev_emb, spk_model, client, expected_s):
    asr_res = asr_batch_8(waves, client)
    t_tok = boundary_tokens(target_text)
    scored = []
    for idx, (w, codes, (hyp, ts)) in enumerate(zip(waves, codes_list, asr_res)):
        dur = len(w) / SR
        h_tok = boundary_tokens(hyp)
        al = align_prefix(t_tok, h_tok, final=True)
        wer = float(al["prefix_wer"])
        matches = al["matches"]
        last_t = matches[-1][0] if matches else -1
        last_h = matches[-1][1] if matches else -1
        tail_ok = bool(matches and last_t == len(t_tok) - 1)
        missing_tail = max(0, (len(t_tok) - 1) - last_t) if matches else len(t_tok)
        extra_words = max(0, (len(h_tok) - 1) - last_h) if tail_ok else 0
        # Also detect long trailing audio after last matched word (> 1.1s of non-silence or > 1.4s total)
        last_end_s = float(ts[last_h]["end"]) if (tail_ok and 0 <= last_h < len(ts)) else dur
        trailing_s = max(0.0, dur - last_end_s)

        emb = embed_48k(spk_model, w)
        cos_ref = float(emb @ ref_emb) if (emb is not None and ref_emb is not None) else -1.0
        prev_cos = float(emb @ prev_emb) if (emb is not None and prev_emb is not None) else cos_ref
        # Intra-take stability (first half vs second half on >= 3.2s takes)
        if len(w) >= int(3.2 * SR):
            half = len(w) // 2
            e1 = embed_48k(spk_model, w[:half])
            e2 = embed_48k(spk_model, w[half:])
            intra_cos = float(e1 @ e2) if (e1 is not None and e2 is not None) else cos_ref
        else:
            intra_cos = cos_ref

        voice_score = 0.60 * cos_ref + 0.25 * intra_cos + 0.15 * prev_cos - 1.0 * wer
        scored.append({
            "idx": idx,
            "codes": codes.cpu().to(torch.int16),
            "frames": int(len(codes)),
            "dur_s": round(dur, 3),
            "wer": round(wer, 4),
            "tail_ok": tail_ok,
            "missing_tail": int(missing_tail),
            "extra_words": int(extra_words),
            "trailing_s": round(trailing_s, 3),
            "cos_ref": round(cos_ref, 4),
            "intra_cos": round(intra_cos, 4),
            "prev_cos": round(prev_cos, 4),
            "voice_score": round(voice_score, 4),
            "emb": emb,
            "hyp": hyp,
        })
    return scored


def mine_pairs_from_batch(scored, spec, ref_codes_i16, cid, lang, style, batch_kind, rng, prefix_codes_i16=None):
    """Mine Easy/Hard Speaker pairs + On-policy & Counterfactual Cutoff/Babble pairs."""
    is_expr = style in {"shout", "angry", "whisper", "sad"}
    min_ref = 0.14 if is_expr else 0.22
    max_wer = 0.10 if is_expr else 0.06
    good = [
        c for c in scored
        if c["tail_ok"] and c["extra_words"] == 0 and c["trailing_s"] <= 0.95
        and c["wer"] <= max_wer and c["cos_ref"] >= min_ref and c["frames"] >= 16
    ]
    if not good:
        return None, []
    good.sort(key=lambda c: -c["voice_score"])
    chosen = good[0]
    pairs = []

    base_meta = {
        "cid": cid,
        "lang": lang,
        "style": style,
        "batch_kind": batch_kind,
        "text": spec["text"],
        "prompt": spec["prompt"],
        "ref_codes": ref_codes_i16,
        "prefix_codes": prefix_codes_i16,
        "chosen_codes": chosen["codes"],
        "chosen_cos_ref": chosen["cos_ref"],
        "chosen_intra_cos": chosen["intra_cos"],
        "chosen_wer": chosen["wer"],
    }

    # --- AXIS 1: Speaker Consistency (Easy + Hard negatives from same 8-batch) ---
    # Prefer negatives that spoke roughly the right text so contrast isolates SPEAKER / TIMBRE drift!
    spk_cands = [
        c for c in scored
        if c["idx"] != chosen["idx"] and c["frames"] >= 14 and c["wer"] <= 0.28
        and (chosen["voice_score"] - c["voice_score"]) >= 0.045
    ]
    # Easy negative: largest speaker/drift degradation
    easy_cands = [c for c in spk_cands if (chosen["voice_score"] - c["voice_score"]) >= 0.11]
    if easy_cands:
        neg_e = min(easy_cands, key=lambda c: c["voice_score"])
        pairs.append({
            **base_meta,
            "axis": "speaker_easy",
            "rejected_codes": neg_e["codes"],
            "rejected_cos_ref": neg_e["cos_ref"],
            "rejected_wer": neg_e["wer"],
            "margin": round(chosen["voice_score"] - neg_e["voice_score"], 4),
        })
    # Hard negative: subtle drift / minor timbre drop (closer to chosen!)
    hard_cands = [
        c for c in spk_cands
        if 0.045 <= (chosen["voice_score"] - c["voice_score"]) < 0.11 and c["wer"] <= 0.15
    ]
    if hard_cands:
        neg_h = max(hard_cands, key=lambda c: c["voice_score"])  # hardest negative above 0.045 margin
        pairs.append({
            **base_meta,
            "axis": "speaker_hard",
            "rejected_codes": neg_h["codes"],
            "rejected_cos_ref": neg_h["cos_ref"],
            "rejected_wer": neg_h["wer"],
            "margin": round(chosen["voice_score"] - neg_h["voice_score"], 4),
        })

    # --- AXIS 2A: Anti-Cutoff (Real on-policy cutoff first, else exact-prefix truncated counterfactual) ---
    real_cutoffs = [
        c for c in scored
        if c["idx"] != chosen["idx"] and (not c["tail_ok"]) and c["missing_tail"] >= 1
        and 10 <= c["frames"] < int(chosen["frames"] * 0.94)
    ]
    if real_cutoffs:
        neg_c = max(real_cutoffs, key=lambda c: c["cos_ref"])
        pairs.append({
            **base_meta,
            "axis": "anti_cutoff_real",
            "rejected_codes": neg_c["codes"],
            "rejected_cos_ref": neg_c["cos_ref"],
            "rejected_wer": neg_c["wer"],
            "margin": float(neg_c["missing_tail"]),
        })
    elif chosen["frames"] >= 28 and rng.random() < 0.85:
        frac = rng.uniform(0.58, 0.85)
        cut_f = max(14, min(chosen["frames"] - 6, int(round(chosen["frames"] * frac))))
        pairs.append({
            **base_meta,
            "axis": "anti_cutoff_cf",
            "rejected_codes": chosen["codes"][:cut_f].clone(),
            "rejected_cos_ref": chosen["cos_ref"],
            "rejected_wer": chosen["wer"],
            "margin": round(1.0 - frac, 3),
        })

    # --- AXIS 2B: Anti-Babble (Real on-policy extra words/overrun first, else same-voice appended babble) ---
    real_babbles = [
        c for c in scored
        if c["idx"] != chosen["idx"]
        and (c["extra_words"] >= 1 or (c["tail_ok"] and c["trailing_s"] >= 1.15 and c["frames"] >= chosen["frames"] + 12))
    ]
    if real_babbles:
        neg_b = max(real_babbles, key=lambda c: (c["extra_words"], c["frames"]))
        pairs.append({
            **base_meta,
            "axis": "anti_babble_real",
            "rejected_codes": neg_b["codes"],
            "rejected_cos_ref": neg_b["cos_ref"],
            "rejected_wer": neg_b["wer"],
            "margin": float(neg_b["extra_words"] or round(neg_b["trailing_s"], 2)),
        })
    elif chosen["frames"] >= 20 and rng.random() < 0.85:
        # Borrow 16-36 real speech frames from another candidate in the SAME 8-batch (same voice!)
        donors = [c for c in scored if c["idx"] != chosen["idx"] and c["frames"] >= 24]
        donor = rng.choice(donors) if donors else chosen
        extra_n = rng.randint(16, min(36, donor["frames"] - 4))
        start_f = rng.randint(0, max(0, donor["frames"] - extra_n))
        babble_codes = torch.cat([chosen["codes"], donor["codes"][start_f:start_f + extra_n]], dim=0)
        pairs.append({
            **base_meta,
            "axis": "anti_babble_cf",
            "rejected_codes": babble_codes,
            "rejected_cos_ref": chosen["cos_ref"],
            "rejected_wer": chosen["wer"],
            "margin": float(extra_n),
        })

    return chosen, pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--shard-size", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    voices = json.loads((OUT / "selected_1k_voices.json").read_text())[:args.limit]
    MODELS["large17"]["revision"] = "80973b899d203ecce852298e71ed7a3ecf11ac8d"
    print(f"Loading Base Large 1.7 for {len(voices)} voices (batch={args.batch_size})...", flush=True)
    engine = MinerLarge17()
    engine.max_batch_size = args.batch_size
    fused = engine.fast.local_frame
    if hasattr(fused, "fallback"):
        engine.fast.local_frame = fused.fallback
    engine.fast.graph_limit = 32
    if engine.fast.semantic is not None:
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
                    if c:
                        torch.cuda.synchronize(engine.device)
                    o = od(si, sm)
                    if c:
                        torch.cuda.synchronize(engine.device)
                    return o
                bank.decode = sd
                bank._sw = True
            return bank

        sg.prepare = safe_prep

    spk_model = SpeakerModel()
    http = httpx.Client(timeout=httpx.Timeout(60.0, connect=5.0), trust_env=False)
    rng = random.Random(20261207)

    total_axes = Counter()
    t_start = time.perf_counter()
    n_shards = math.ceil(len(voices) / args.shard_size)

    for s_idx in range(n_shards):
        shard_path = SHARDS / f"shard_{s_idx:04d}.pt"
        if shard_path.exists():
            existing = torch.load(shard_path, weights_only=False)
            for p in existing:
                total_axes[p["axis"]] += 1
            print(f"[shard {s_idx+1}/{n_shards}] SKIP existing ({len(existing)} pairs)", flush=True)
            continue

        chunk = voices[s_idx * args.shard_size:(s_idx + 1) * args.shard_size]
        shard_pairs = []
        t_sh = time.perf_counter()

        for v_offset, v in enumerate(chunk):
            v_global = s_idx * args.shard_size + v_offset
            cid = v["cid"]
            lang = v["assign_lang"]
            ref_path = Path(v["wav"])
            try:
                ref_wav, _ = sf.read(ref_path, dtype="float32")
                ref_emb = embed_48k(spk_model, ref_wav)
                ref_codes = engine.reference(ref_path).cpu().to(torch.int16)
            except Exception as e:
                print(f"  skip ref {cid}: {e}", flush=True)
                continue

            bank = PROMPTS[lang]
            # --- BATCH 1: Calm / Conversational (CFG 1.0, T=0.78, batch=8) ---
            st1, txt1 = bank["calm"][v_global % len(bank["calm"])]
            piece1 = SpeechPiece(st1, (txt1,))
            spec1, sec1, _ = make_spec(piece1, lang)
            try:
                waves1 = engine.generate_many(
                    [spec1] * args.batch_size, guidance=1.0, seed=10000 + v_global * 17,
                    reference_path=ref_path, temperature=0.78, batch_size=args.batch_size, streaming=False,
                )
                codes1 = [c.clone() for c in engine.last_codes]
                sc1 = score_candidates(waves1, codes1, txt1, ref_emb, None, spk_model, http, sec1)
                chosen1, pairs1 = mine_pairs_from_batch(sc1, spec1, ref_codes, cid, lang, st1, "calm", rng)
                shard_pairs.extend(pairs1)
                for p in pairs1:
                    total_axes[p["axis"]] += 1
            except Exception as e:
                print(f"  batch1 err {cid}: {e}", flush=True)
                chosen1 = None

            # --- BATCH 2: 50% AssistantPrefix Continuation (CFG 1.0) | 50% Expressive (CFG 1.6-2.2) ---
            if chosen1 is not None and (v_global % 2 == 0):
                st2, txt2 = bank["cont"][v_global % len(bank["cont"])]
                piece2 = SpeechPiece(st1, (txt2,))  # same calm style as Batch 1 for clean continuation
                spec2, sec2, _ = make_spec(piece2, lang, is_continuation=True)
                ctx = VoiceContext()
                ctx.remember(st1, chosen1["codes"].to(torch.long), spec1)
                pref = ctx.assistant_prefix(next_frames=spec2["frames"])
                if pref is not None:
                    spec2["assistant_prefix"] = pref
                    try:
                        waves2 = engine.generate_many(
                            [spec2] * args.batch_size, guidance=1.0, seed=50000 + v_global * 17,
                            reference_path=ref_path, temperature=0.78, batch_size=args.batch_size, streaming=False,
                        )
                        codes2 = [c.clone() for c in engine.last_codes]
                        sc2 = score_candidates(waves2, codes2, txt2, ref_emb, chosen1["emb"], spk_model, http, sec2)
                        ext_prompt, ext_spec = pref.extend(spec2["prompt"], spec2)
                        spec2_train = {**ext_spec, "prompt": ext_prompt}
                        _, pairs2 = mine_pairs_from_batch(
                            sc2, spec2_train, ref_codes, cid, lang, st1, "prefix_cont", rng,
                            prefix_codes_i16=chosen1["codes"],
                        )
                        shard_pairs.extend(pairs2)
                        for p in pairs2:
                            total_axes[p["axis"]] += 1
                    except Exception as e:
                        print(f"  batch2_prefix err {cid}: {e}", flush=True)
            else:
                st2, txt2 = bank["expressive"][v_global % len(bank["expressive"])]
                piece2 = SpeechPiece(st2, (txt2,))
                spec2, sec2, guid2 = make_spec(piece2, lang)
                try:
                    waves2 = engine.generate_many(
                        [spec2] * args.batch_size, guidance=guid2, seed=70000 + v_global * 17,
                        reference_path=ref_path, temperature=0.80, batch_size=args.batch_size, streaming=False,
                    )
                    codes2 = [c.clone() for c in engine.last_codes]
                    sc2 = score_candidates(waves2, codes2, txt2, ref_emb, None, spk_model, http, sec2)
                    _, pairs2 = mine_pairs_from_batch(sc2, spec2, ref_codes, cid, lang, st2, "expressive", rng)
                    shard_pairs.extend(pairs2)
                    for p in pairs2:
                        total_axes[p["axis"]] += 1
                except Exception as e:
                    print(f"  batch2_expr err {cid}: {e}", flush=True)

            if (v_offset + 1) % 20 == 0:
                engine.refs.clear()

        torch.save(shard_pairs, shard_path)
        dt_sh = time.perf_counter() - t_sh
        elapsed = time.perf_counter() - t_start
        done_v = (s_idx + 1) * args.shard_size
        eta_min = (elapsed / max(1, done_v)) * max(0, len(voices) - done_v) / 60.0
        print(
            f"[shard {s_idx+1}/{n_shards}] voices={min(done_v, len(voices))}/{len(voices)} "
            f"shard_pairs={len(shard_pairs)} ({dt_sh:.1f}s) | total={sum(total_axes.values())} "
            f"axes={dict(total_axes)} | ETA={eta_min:.1f}m",
            flush=True,
        )

    summary = {
        "voices_target": len(voices),
        "batch_size": args.batch_size,
        "total_pairs": sum(total_axes.values()),
        "axes": dict(total_axes),
        "wall_seconds": round(time.perf_counter() - t_start, 1),
    }
    (OUT / "mining_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nMINING COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()