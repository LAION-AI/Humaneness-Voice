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
        self.assertIn("short natural chuckle", out_fast[0].rendered_text)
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
        self.assertEqual(format_hv18_burst("chuckle"), "(short natural chuckle)")
        self.assertIn("brisk", general_header_for("amused", "fast"))
        self.assertIn("slow", general_header_for("storytelling", "slow"))
        self.assertTrue(inline_cue_for("intoxicated"))
        self.assertTrue(inline_cue_for("triumph"))


if __name__ == "__main__":
    unittest.main()
