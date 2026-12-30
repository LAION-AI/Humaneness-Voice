"""Unit tests for HV 1.8 input-text streaming, Header-Only <VOICE_REF>, and SlidingWindow W=2 helpers."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hv18_streaming import (
    HV18InputChunker,
    MOSS_N_VQ,
    build_streaming_prefix_13,
    dynamic_general_for,
    expressive_profile_for,
    format_hv18_burst,
    general_header_for,
    inline_cue_for,
    strip_inline_directions,
)


class _DummyTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [100 + (ord(ch) % 900) for ch in text]


class HV18StreamingTests(unittest.TestCase):
    def test_chunker_preserves_sentences_and_emits_cues_every_chunk(self):
        chunker = HV18InputChunker(allowed_paces={"normal"})
        text = (
            "[warm] Hallo Christoph, ich freue mich wirklich sehr dich heute zu hören! "
            "Wir testen jetzt das neue Streaming-Modell, das ganze Sätze flüssig zusammenhält. "
            "So klingen die Übergänge völlig natürlich und ohne abgehackte Pausen."
        )
        emitted = []
        # Stream token-by-token (3-char deltas) like live LLM SSE
        for i in range(0, len(text), 3):
            emitted.extend(chunker.feed(text[i : i + 3]))
        emitted.extend(chunker.feed(final=True))

        self.assertEqual(len(emitted), 3)
        # Every chunk receives a vivid English inline cue (GRPO v4 convention)
        for ch in emitted:
            self.assertIn("(", ch.rendered_text)
            self.assertEqual(strip_inline_directions(ch.rendered_text), ch.clean_text)
        self.assertTrue(emitted[0].direction_changed)
        # Terminal chunk gets is_final=True for TEXT_FINAL + final_stop_thresh
        self.assertTrue(emitted[-1].is_final)
        self.assertFalse(any(c.is_final for c in emitted[:-1]))
        # Full text preserved without loss
        joined = " ".join(c.clean_text for c in emitted)
        self.assertIn("Hallo Christoph,", joined)
        self.assertTrue(joined.endswith("abgehackte Pausen."))

    def test_chunker_fast_clause_c0_on_long_opening_sentence(self):
        chunker = HV18InputChunker(allowed_paces={"normal"})
        text = (
            "[storytelling] Die alte Straßenbahn Nummer sieben fuhr schon seit zwanzig Jahren "
            "dieselbe Runde durch die Stadt, bis sie eines Morgens einfach nach links abbog. "
            "Alle Fahrgäste lachten vergnügt."
        )
        emitted = []
        for i in range(0, len(text), 3):
            emitted.extend(chunker.feed(text[i : i + 3]))
        emitted.extend(chunker.feed(final=True))
        # Chunk 0 flushes cleanly at the natural comma (>=6w) for low TTFA; final sentence stays whole!
        self.assertTrue(emitted[0].clean_text.endswith("Stadt,"))
        self.assertEqual(emitted[-1].clean_text, "Alle Fahrgäste lachten vergnügt.")

    def test_chunker_slow_pace_adds_native_duration_hint(self):
        chunker = HV18InputChunker(allowed_paces={"normal", "slow"})
        out = list(chunker.feed("[warm] [slow] Wenn wir morgen früh losfahren, schaffen wir es ganz entspannt.", final=True))
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].pace, "slow")
        self.assertIn("seconds duration", out[0].rendered_text)
        self.assertEqual(strip_inline_directions(out[0].rendered_text), out[0].clean_text)

    def test_chunker_gates_pace_and_formats_bursts(self):
        # Disallowed [slow] must be gated back to normal
        c_blocked = HV18InputChunker(allowed_paces={"normal"})
        out_blocked = list(c_blocked.feed("[storytelling] [slow] Draußen fiel leise der Schnee.", final=True))
        self.assertEqual(len(out_blocked), 1)
        self.assertEqual(out_blocked[0].pace, "normal")
        self.assertNotIn("slowly", out_blocked[0].rendered_text)

        # Explicitly requested [fast] + [chuckle] must pass through
        c_fast = HV18InputChunker(allowed_paces={"normal", "fast"})
        out_fast = list(c_fast.feed("[amused] [fast] [chuckle] Na klar, jetzt gebe ich richtig Gas!", final=True))
        self.assertEqual(len(out_fast), 1)
        self.assertEqual(out_fast[0].pace, "fast")
        self.assertEqual(out_fast[0].effect, "chuckle")
        self.assertIn("warm spontaneous natural chuckle", out_fast[0].rendered_text)
        self.assertIn("briskly", out_fast[0].rendered_text)
        self.assertEqual(strip_inline_directions(out_fast[0].rendered_text), out_fast[0].clean_text)

    def test_chunker_respects_german_abbreviations_and_no_split_tails(self):
        chunker = HV18InputChunker(allowed_paces={"normal"}, first_words=4, next_words=6)
        text = "[neutral] Das gilt z. B. für die große Maschine in der alten Werkstatt."
        out = list(chunker.feed(text, final=True))
        for ch in out[:-1]:
            last_word = ch.clean_text.split()[-1].casefold()
            self.assertNotIn(last_word, {"z.", "für", "die", "der", "in"})

    def test_header_only_voice_ref_prefix_layout(self):
        tok = _DummyTokenizer()
        cfg = SimpleNamespace(
            audio_pad_token_id=1024,
            audio_user_slot_token_id=151654,
            audio_start_token_id=151669,
            audio_end_token_id=151670,
        )
        ref = np.full((25, MOSS_N_VQ), 7, dtype=np.uint16)
        prefix = build_streaming_prefix_13(
            tok, cfg, language="de", general_text=general_header_for("warm"), ref_codes_t12=ref,
        )
        self.assertEqual(prefix.shape[1], MOSS_N_VQ + 1)
        # Must contain AUDIO_START, 25 user_slot audio rows, and AUDIO_END inside user header
        col0 = prefix[:, 0].tolist()
        self.assertIn(cfg.audio_start_token_id, col0)
        self.assertIn(cfg.audio_end_token_id, col0)
        a_start = col0.index(cfg.audio_start_token_id)
        a_end = col0.index(cfg.audio_end_token_id)
        self.assertEqual(a_end - a_start - 1, 25)
        self.assertTrue((prefix[a_start + 1 : a_end, 0] == cfg.audio_user_slot_token_id).all())
        self.assertTrue((prefix[a_start + 1 : a_end, 1:] == 7).all())

        # Unconditional branch omits VOICE_REF audio completely
        uncond = build_streaming_prefix_13(tok, cfg, language="de", general_text="", ref_codes_t12=None)
        self.assertNotIn(cfg.audio_start_token_id, uncond[:, 0].tolist())

    def test_prompting_recipes_cover_40_emotions_and_bursts(self):
        self.assertEqual(format_hv18_burst("pause"), "[0.32 seconds pause]")
        self.assertEqual(format_hv18_burst("chuckle"), "(warm spontaneous natural chuckle)")
        self.assertEqual(format_hv18_burst("sob"), "(choked wet trembling sob, 0.70 seconds)")
        self.assertEqual(format_hv18_burst("shriek"), "(loud abrupt terrified shriek, 0.75 seconds)")
        self.assertEqual(format_hv18_burst("scream"), "(loud intense scream, 0.65 seconds)")
        self.assertIn("brisk", general_header_for("amused", "fast"))
        self.assertIn("slow", general_header_for("storytelling", "slow"))
        self.assertTrue(inline_cue_for("intoxicated"))
        self.assertTrue(inline_cue_for("triumph"))

    def test_dynamic_general_and_varied_inline_cues_prevent_emotion_decay(self):
        # Calm styles stay Mode 4 empty GENERAL="" at normal pace
        self.assertEqual(dynamic_general_for("warm", "normal", refresh_index=0), "")
        self.assertEqual(dynamic_general_for("neutral", "normal", refresh_index=2), "")
        # Expressive emotions get rotating vivid GENERAL headers across SW rebuilds
        g0 = dynamic_general_for("angry", "normal", refresh_index=0)
        g1 = dynamic_general_for("angry", "normal", refresh_index=1)
        g2 = dynamic_general_for("angry", "normal", refresh_index=2)
        self.assertTrue(g0 and g1 and g2)
        self.assertEqual(len({g0, g1, g2}), 3)
        # Consecutive chunks of an angry monologue get fresh varied inline cues every chunk
        chunker = HV18InputChunker(allowed_paces={"normal"})
        text = "[angry] " + " ".join(f"Das ist schon der {i}. verdammte Fehler heute!" for i in range(1, 7))
        out = list(chunker.feed(text, final=True))
        self.assertEqual(len(out), 6)
        cues = [c.rendered_text.split(")", 1)[0] for c in out]
        self.assertGreaterEqual(len(set(cues)), 4)

    def test_extreme_paces_and_formal_slurred_styles(self):
        from performance import allowed_paces_for_user
        self.assertIn("very_fast", allowed_paces_for_user("Rede bitte extrem schnell, so schnell du kannst!"))
        self.assertIn("very_slow", allowed_paces_for_user("Bitte sprich sehr langsam in Zeitlupe."))
        self.assertEqual(allowed_paces_for_user("Erzähl mir etwas über den Herbst."), frozenset({"normal"}))

        c_vf = HV18InputChunker(allowed_paces={"normal", "fast", "very_fast"})
        out_vf = list(c_vf.feed("[playful] [very_fast] Achtung, jetzt geht es im absoluten Eiltempo los!", final=True))
        self.assertEqual(out_vf[0].pace, "very_fast")
        self.assertIn("extremely fast", out_vf[0].rendered_text)

        c_vs = HV18InputChunker(allowed_paces={"normal", "slow", "very_slow"})
        out_vs = list(c_vs.feed("[storytelling] [very_slow] Ganz ruhig und langsam Wort für Wort.", final=True))
        self.assertEqual(out_vs[0].pace, "very_slow")
        self.assertIn("extremely slowly", out_vs[0].rendered_text)
        self.assertIn("seconds duration", out_vs[0].rendered_text)

        c_sl = HV18InputChunker(allowed_paces={"normal"})
        out_sl = list(c_sl.feed("[slurred] Boah ey, ich bin so verdammt müde heute.", final=True))
        self.assertEqual(out_sl[0].style, "slurred")
        self.assertIn("slurred", out_sl[0].rendered_text)
        self.assertTrue(dynamic_general_for("slurred", "normal"))
        self.assertTrue(dynamic_general_for("formal", "normal"))

    def test_inline_mid_sentence_bursts_and_adaptive_expressive_tiers(self):
        from hv18_streaming import contrastive_profile_for, is_abrupt_emotional_pivot

        # Mid-sentence [sob] / [sniffle] stay inside the SAME sentence chunk cleanly!
        chunker = HV18InputChunker(allowed_paces={"normal"})
        out = list(chunker.feed("[crying] Bitte, [sob] geh jetzt nicht einfach weg, [sniffle] ich halte das nicht aus!", final=True))
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].style, "crying")
        self.assertIn("(choked wet trembling sob, 0.70 seconds)", out[0].rendered_text)
        self.assertIn("(wet shaky tearful sniffle)", out[0].rendered_text)
        self.assertEqual(out[0].clean_text, "Bitte, geh jetzt nicht einfach weg, ich halte das nicht aus!")
        self.assertEqual(strip_inline_directions(out[0].rendered_text), out[0].clean_text)

        # Startled [shriek] + calming [deep_breath] render with verified natural durations
        shriek_out = list(
            HV18InputChunker(allowed_paces={"normal"}).feed(
                "[fear] [shriek] Aaah!! Was war das?! [relieved] [deep_breath] Puh, nur mein Mantel!",
                final=True,
            )
        )
        self.assertEqual(len(shriek_out), 2)
        self.assertIn("loud abrupt terrified shriek, 0.75 seconds", shriek_out[0].rendered_text)
        self.assertIn("shaky deep inhale and long calming exhale, 0.95 seconds", shriek_out[1].rendered_text)

        # Contrastive acting profiles: calm stays Mode-4 untouched; extreme styles activate opposite neg prompts
        b_calm, ng_calm, ni_calm, cfg_c, t_c, rc_c = contrastive_profile_for("warm", "normal")
        self.assertEqual((b_calm, ng_calm, ni_calm, cfg_c, t_c, rc_c), ("calm", "", "", 2.0, 0.76, None))

        b_scr, ng_scr, ni_scr, cfg_s, t_s, rc_s = contrastive_profile_for("shout", "normal", "scream")
        self.assertEqual(b_scr, "scream")
        self.assertIn("calm, quiet", ng_scr)
        self.assertEqual((cfg_s, t_s, rc_s), (2.9, 0.78, 100))

        b_wh, ng_wh, _, cfg_w, _, _ = contrastive_profile_for("whisper", "normal")
        self.assertEqual(b_wh, "whisper")
        self.assertIn("loud, booming", ng_wh)
        self.assertEqual(cfg_w, 2.5)

        b_cry, ng_cry, _, cfg_cr, _, _ = contrastive_profile_for("crying", "normal", "sob")
        self.assertEqual(b_cry, "cry")
        self.assertIn("cheerful", ng_cry)
        self.assertEqual(cfg_cr, 2.6)

        # Abrupt emotional pivots trigger KV-history flush; calm->calm does not
        self.assertTrue(is_abrupt_emotional_pivot("calm", "scream"))
        self.assertTrue(is_abrupt_emotional_pivot("scream", "relief"))
        self.assertTrue(is_abrupt_emotional_pivot("calm", "whisper"))
        self.assertFalse(is_abrupt_emotional_pivot("calm", "calm"))
        self.assertFalse(is_abrupt_emotional_pivot("scream", "anger"))


if __name__ == "__main__":
    unittest.main()
