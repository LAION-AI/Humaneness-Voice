"""Offline unit tests. A local tokenizer enables one additional check."""

import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

from assets import DEFAULT_ROOT, manifest, prepare, require_files, verify
from engine import (
    ASSIST,
    END,
    FINAL,
    LANGS,
    START,
    USER,
    Session,
    Settings,
    chunk,
    guided,
    header,
    mono,
)
from performance import Performance, assess, best, fork, headers, prior, rates
from profiles import Profile, direct
from streaming import Chunker, Event, Stream, input_events, json_events
from verifier import wer


class TestTokenizer:
    @staticmethod
    def encode(text, *, add_special_tokens):
        if add_special_tokens:
            raise AssertionError("Unexpected special tokens")
        return SimpleNamespace(ids=list(text.encode("utf-8")))


class Protocol(unittest.TestCase):
    tok = TestTokenizer()

    @unittest.skipUnless(
        (DEFAULT_ROOT / "tokenizer.json").is_file(), "Run assets.py for tokenizer check"
    )
    def test_text(self):
        self.tok = Tokenizer.from_file(str(DEFAULT_ROOT / "tokenizer.json"))
        for lang, name in LANGS.items():
            cfg = Settings(language=lang, instruction="A warm voice.")
            rows = header(self.tok, cfg)
            prompt = f"<|im_start|>user\nMODE: HV18_STREAM\nLANGUAGE: {name}\nGENERAL: A warm voice."
            self.assertEqual(
                rows[:, 0].tolist(),
                # The reference encodes the header and footer separately.
                # Combining them would merge a final period and newline.
                self.tok.encode(prompt, add_special_tokens=False).ids
                + [198, 151645, 198, 151644, 77091, 198],
            )
            self.assertTrue((rows[:, 1:] == 1024).all().item())

    def test_no_guidance_and_turn_reset(self):

        class Stub:
            text = mx.zeros((151936, 1))

            def embed(self, rows):
                return rows[..., :1]

            def backbone(self, x, cache):
                cache["rows"] = x
                return x[:, -1:]

        engine = SimpleNamespace(model=Stub(), tok=self.tok)
        turn = Session(engine, Settings(cfg=1, window=1))
        self.assertEqual(len(turn.headers), 1)
        turn.frame = lambda x, can_stop, threshold: None if can_stop else mx.arange(12)
        for i in range(3):
            self.assertEqual(len(list(turn.codes("Hello!", final=i == 2))), 4)
            if i < 2:
                self.assertEqual(turn.history[0][0][-1, 0].item(), 151670)
                self.assertEqual(len(turn.history), 1)
        self.assertEqual(turn.rebuilds, 1)
        self.assertTrue(turn.closed)
        self.assertIsNone(turn.cache)
        with self.assertRaises(RuntimeError):
            next(turn.codes("No", final=True))

    def test_reference(self):
        codes = mx.arange(36).reshape(3, 12)
        cfg = Settings()
        rows = header(self.tok, cfg, codes)
        i = rows[:, 0].tolist().index(151669)
        self.assertEqual(rows[i + 1 : i + 4, 1:].tolist(), codes.tolist())
        self.assertEqual(rows[i + 1 : i + 5, 0].tolist(), [151654] * 3 + [151670])
        self.assertEqual(
            header(self.tok, cfg, codes, True).tolist(),
            header(self.tok, cfg, None, True).tolist(),
        )

    def test_events(self):
        text = "That's it."
        for final in [False, True]:
            ids = chunk(self.tok, text, "quiet", final)
            self.assertEqual(
                ids[:, 0].tolist(),
                [151648]
                + self.tok.encode("(quiet) " + text, add_special_tokens=False).ids
                + [151649]
                + ([151661] if final else [])
                + [151669],
            )
        with self.assertRaises(ValueError):
            chunk(self.tok, "<|audio_end|>", "", True)

    def test_settings(self):
        self.assertEqual(Settings(window=0).window, 0)
        for args in (
            {"seed": -1},
            {"window": -1},
            {"cfg": float("nan")},
            {"top_k": 0},
            {"top_p": 0},
            {"language": "xx"},
        ):
            with self.assertRaises(ValueError):
                Settings(**args)

    def test_guidance(self):
        logits = mx.array([[[4.0, 1.0]], [[1.0, 2.0]]])
        self.assertEqual(guided(logits, 2).tolist(), [7.0, 0.0])
        self.assertEqual(guided(logits[:1], 1).tolist(), [4.0, 1.0])

    def test_deltas(self):
        text = "Dr. Miller hört zu. Überall ist es still! Jetzt geht es los."
        expected = [
            Event("Dr. Miller hört zu."),
            Event("Überall ist es still!"),
            Event("Jetzt geht es los.", final=True),
        ]
        for i in range(len(text) + 1):
            c = Chunker()
            self.assertEqual(c.feed(text[:i]) + c.feed(text[i:], final=True), expected)

        class ByteStream(io.BytesIO):
            def read1(self, n):
                return self.read(1)

        self.assertEqual(list(input_events(ByteStream(text.encode()), "")), expected)

    def test_json_lines(self):
        self.assertEqual(
            list(json_events(['{"text":"Yes","final":true}'], "happy")),
            [Event("Yes", "happy", True)],
        )
        for line in [
            '{"text":"Yes"}',
            '{"text":"Yes","final":"false"}',
            '{"text":"No","typo":true}',
        ]:
            with self.assertRaises(ValueError):
                list(json_events([line], ""))

    def test_blocks_and_drain(self):
        class Codec:
            def make_streaming_decoder(self, **kwargs):
                return self

            def decode_frames(self, codes):
                return mx.ones((len(codes) * 3840, 2))

        class Session:
            def codes(self, *args, **kwargs):
                for i in range(11):
                    yield mx.full((12,), i)

        session = Session()
        session.engine = session
        session.codec = Codec()
        s = Stream(session)
        self.assertEqual([len(x) for _, x in s.push(Event("A"))], [3, 6, 2])
        self.assertEqual([len(x) for _, x in s.push(Event("B", final=True))], [6, 5])
        self.assertEqual(s.frames, 22)
        partial = s.push(Event("C"))
        next(partial)
        partial.close()
        with self.assertRaises(RuntimeError):
            next(s.push(Event("D")))

    def test_wave_integrity(self):
        with self.assertRaises(ValueError):
            mono(mx.zeros((3840, 1)), 1)
        with self.assertRaises(ValueError):
            mono(mx.full((3840, 2), float("nan")), 1)

    def test_manifest(self):
        self.assertEqual(len(manifest()), 7)
        self.assertEqual(len(manifest(True)), 12)
        self.assertFalse(any(k.startswith("search/") for k in manifest()))
        for url, digest in manifest(True).values():
            self.assertRegex(
                url, r"^https://huggingface.co/[^/]+/[^/]+/(raw|resolve)/[a-f0-9]{40}/"
            )
            self.assertRegex(digest, r"^[a-f0-9]{64}$")

    def test_local_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                prepare(folder, check_only=True)
            for name in manifest():
                f = folder / name
                f.parent.mkdir(exist_ok=True)
                f.touch()
            require_files(folder)
            with self.assertRaisesRegex(FileNotFoundError, "--with-search"):
                require_files(folder, whisper=True)
            with self.assertRaises(ValueError):
                verify(folder / "tokenizer.json", "0" * 64)


class ContrastTests(unittest.TestCase):
    def performer(self, *, cfg=2, placement="header", reference=True, enabled=True):
        engine = SimpleNamespace(
            tok=TestTokenizer(),
            codec=SimpleNamespace(make_streaming_decoder=lambda **kw: object()),
            reference=lambda _: mx.zeros((120, 12), dtype=mx.int32),
        )
        engine.session = lambda settings: Session(engine, settings)
        return Performance(
            engine,
            Settings(cfg=cfg, window=0),
            object() if reference else None,
            placement=placement,
            transcript="Hello." if placement != "header" else None,
            contrastive=enabled,
        )

    def test_profile_priority_and_bounds(self):
        for text, bucket, scale, cap in [
            ("[warm]", "calm", 2, None),
            ("[formal]", "mod", 2.2, None),
            ("[sad]", "mod", 2.4, 63),
            ("[whisper]", "whisper", 2.5, 100),
            ("[asmr] [shriek]", "scream", 2.9, 100),
            ("[fear] [sob]", "cry", 2.6, 100),
            ("[surprised]", "fear", 2.6, 100),
            ("[rant]", "anger", 2.6, 100),
            ("[amused] [chuckle]", "laugh", 2.7, 100),
            ("[relieved] [sigh]", "relief", 2.5, 100),
        ]:
            with self.subTest(text=text):
                event, info = self.performer().prepare(Event(text + " Yes."))
                self.assertEqual(event.text, "Yes.")
                self.assertEqual(
                    (info["bucket"], info["cfg"], info["header_cap"]),
                    (bucket, scale, cap),
                )
                self.assertEqual(info["stop_cfg"], 2)
                self.assertFalse(info["pivot"])
        p = self.performer(cfg=3.2)
        self.assertEqual(p.prepare(Event("Hi", style="shout"))[1]["cfg"], 3.2)

    def test_reference_and_clean_words(self):
        for placement in ("header", "dual", "in-stream"):
            p = self.performer(placement=placement)
            event, info = p.prepare(Event("[whisper] Stay here."))
            self.assertTrue(info["negative"])
            self.assertEqual(event.text, "Stay here.")
            s = p.session
            pos, neg = [h[:, 0].tolist() for h in s.headers]
            self.assertEqual(pos.count(USER), 0 if placement == "in-stream" else 100)
            self.assertEqual(pos.count(ASSIST), 0 if placement == "header" else 120)
            self.assertEqual(neg.count(USER), 100)
            self.assertNotIn(ASSIST, neg)
            self.assertIn(b"GENERAL: loud", bytes(neg[: neg.index(START)]))
            self.assertIn("broadcast", s.negative_cue)
            # Capture the actual text branches before sampling.
            blocks = []
            s.prefill = blocks.extend
            s.frame = lambda *args: None
            list(s.codes(event.text, final=True))
            self.assertIn(b"broadcast", bytes(blocks[1][1:-3, 0].tolist()))
            self.assertNotIn(b"broadcast", bytes(blocks[0][1:-3, 0].tolist()))

    def test_stop_and_audio_guidance_are_independent(self):
        # At scale 2 the second logit loses. At 2.9 it wins decisively.
        logits = mx.array([[0.0, -30.0], [0.0, -50.0]])
        model = SimpleNamespace(
            talk=lambda x, cache: x,
            stop_logits=lambda x: logits,
            code_logits=lambda x, i: logits,
            audio=[mx.zeros((2, 1)) for _ in range(12)],
        )
        s = Session(
            SimpleNamespace(tok=TestTokenizer(), model=model),
            Settings(cfg=2.9, top_k=1),
        )
        x = mx.zeros((2, 1, 1))
        self.assertIsNone(s.frame(x, True, 0.5))
        s.cap_stop = True
        self.assertEqual(s.frame(x, True, 0.5).tolist(), [1] * 12)

    def test_fallback(self):
        for p in (self.performer(reference=False), self.performer(cfg=1)):
            _, info = p.prepare(Event("Hello", style="shout"))
            self.assertFalse(info["negative"])
            s = p.session
            self.assertEqual(s.negative_cue, "")
            if p.ref is None:
                self.assertEqual(
                    s.headers[1].tolist(),
                    header(s.engine.tok, s.cfg, neutral=True).tolist(),
                )
            else:
                self.assertEqual((len(s.headers), s.stop_scale), (1, 1))

    def test_pivot_preserves_reference_and_decoder(self):
        p = self.performer(placement="dual")
        decoder, s = p.stream.decoder, p.session
        for style, pivot in [
            ("warm", False),
            ("whisper", True),
            ("asmr", False),
            ("shout", True),
            ("angry", False),
            ("relieved", True),
            ("elation", False),
            ("fear", True),
            ("crying", True),
            ("warm", True),
        ]:
            s.history.append(["prior", "prior"])
            s.cache = [{}, {}]
            _, info = p.prepare(Event("Hi.", style=style))
            self.assertEqual(info["pivot"], pivot, style)
            self.assertEqual(len(s.history) == 0, pivot)
            if pivot:
                self.assertIsNone(s.cache)
            self.assertEqual(s.headers[0][:, 0].tolist().count(ASSIST), 120)
            self.assertIs(p.stream.decoder, decoder)
            s.completed += 1
        self.assertFalse(s.negative_cue)

    def test_transient_effect_and_legacy(self):
        p = self.performer()
        p.prepare(Event("Hi.", effect="gasp"))
        p.session.completed += 1
        _, info = p.prepare(Event("Okay."))
        self.assertEqual(
            (info["bucket"], info["pivot"], info["negative"]), ("calm", True, False)
        )
        p = self.performer(enabled=False)
        p.prepare(Event("Hi.", style="shout"))
        self.assertEqual(p.session.stop_scale, 2.6)
        self.assertFalse(p.session.negative_cue)


class PerformanceTests(unittest.TestCase):
    tok = TestTokenizer()

    def test_placements(self):
        codes = mx.arange(1200).reshape(-1, 12) % 1024
        history = prior(self.tok, "Come back.", codes)
        self.assertNotIn(FINAL, history[:, 0].tolist())
        self.assertEqual(history[-1, 0].item(), END)
        self.assertEqual(history[-101:-1, 1:].tolist(), codes.tolist())
        for placement, user, assist in [
            ("in-stream", 0, 100),
            ("dual", 40, 100),
            ("header", 40, 0),
        ]:
            h, u = headers(self.tok, Settings(), codes, placement, history, 40)
            ids = h[:, 0].tolist()
            self.assertEqual(ids.count(USER), user)
            self.assertEqual(ids.count(ASSIST), assist)
            self.assertEqual(ids.count(START), int(bool(user)) + int(bool(assist)))
            self.assertFalse({ASSIST, USER, START}.intersection(u[:, 0].tolist()))

    def test_clean_branch(self):
        event = Event("[fear] Please, [sob] come back.", pace="slow")
        profile, settings, cap, clean, rendered, tier = direct(
            Settings(), event, Profile(), 0
        )
        self.assertEqual(clean, "Please, come back.")
        self.assertIn("(sob)", rendered)
        self.assertIn("seconds duration", rendered)
        self.assertEqual((profile.style, tier, cap, settings.cfg), ("fear", 2, 63, 2.5))
        self.assertNotEqual(
            direct(Settings(), event, Profile(), 2)[1].instruction, settings.instruction
        )

    def test_all_tiers(self):
        for style, tier, cap, cfg in [
            ("warm", 0, None, 2),
            ("whisper", 1, 63, 2.2),
            ("angry", 2, 63, 2.5),
            ("shout", 3, 40, 2.6),
            ("formal", 1, None, 2.2),
        ]:
            _, s, c, _, _, i = direct(
                Settings(), Event("Yes.", style=style), Profile(), 0
            )
            self.assertEqual((i, c, s.cfg), (tier, cap, cfg))

    def test_json_directives(self):
        event = next(
            json_events(
                [
                    '{"text":"Yes.","style":"warm","pace":"slow","effect":"laugh","final":true}'
                ],
                "",
            )
        )
        self.assertEqual(event, Event("Yes.", "", True, "warm", "slow", "laugh"))
        with self.assertRaises(ValueError):
            direct(Settings(), Event("Yes.", style="missing"), Profile(), 0)

    def test_words(self):
        self.assertEqual(wer("Ça va ?", "ÇA VA."), 0.0)
        self.assertEqual(wer("We can go", "we go"), 1 / 3)
        self.assertEqual(wer("Do it", "Don't do it"), 0.5)
        self.assertEqual(wer("No", "no no no"), 2.0)

    def test_scores(self):
        self.assertEqual(rates(4, 0.76), [0.68, 0.72, 0.76, 0.82])
        self.assertEqual(
            best(
                [
                    {"score": 0.6, "wer": 0.2},
                    {"score": 0.72, "wer": 0.1},
                    {"score": 0.7, "wer": 0.1},
                ]
            ),
            1,
        )
        self.assertEqual(best([{"score": 0.6, "wer": 0}] * 2), 0)
        with self.assertRaises(ValueError):
            best(
                [
                    assess(None, np.zeros(50000), "hello", False),
                    assess(None, np.ones(50000), "hi", True),
                ]
            )

    def test_reject_spoken_direction(self):
        fake = SimpleNamespace(
            score=lambda *_: {
                "score": -1.5,
                "wer": 3.4,
                "hypothesis": "Spoken instructions",
            }
        )
        row = assess(fake, np.ones(22050), "Hello", False)
        self.assertIn("rejected", row)
        self.assertNotIn("score", row)
        with self.assertRaises(ValueError):
            best([row, row])

    def test_branch_isolation(self):
        s = Session(SimpleNamespace(tok=self.tok), Settings())
        s.cache = [{0: 1}, {0: 2}]
        decoder = SimpleNamespace(_decoder_caches=[[SimpleNamespace(offset=23)], None])
        original = SimpleNamespace(session=s, decoder=decoder)
        branch = fork(original, mx.random.key(789), 0.68)
        branch.session.cache[0][0] = 777
        branch.session.history.append(1)
        branch.session.truncated.append(7)
        branch.decoder._decoder_caches[0][0].offset += 111
        self.assertEqual(decoder._decoder_caches[0][0].offset, 23)
        self.assertEqual(s.cache[0][0], 1)
        self.assertFalse(s.history)
        self.assertFalse(s.truncated)
        self.assertEqual(s.cfg.temperature, 0.76)

    def test_required_refs(self):
        for opts in ({"chorus": 4}, {"placement": "dual"}, {"placement": "in-stream"}):
            with self.assertRaises(ValueError):
                Performance(None, Settings(), **opts)

    def test_chorus_limit(self):
        import contextlib
        from unittest.mock import patch

        import generate

        for limit in (10, 376):
            args = [
                "generate.py",
                "stream",
                "--chorus",
                "4",
                "--reference-wav",
                "voice.wav",
                "--output",
                "example.wav",
                "--limit",
                str(limit),
            ]
            with (
                patch("sys.argv", args),
                contextlib.redirect_stderr(io.StringIO()) as err,
            ):
                with self.assertRaises(SystemExit):
                    generate.options()
                self.assertIn("11–375", err.getvalue())

    def test_only_winner_survives(self):
        from unittest.mock import patch

        streams = []

        def candidate(parent, key, temperature):
            branch = SimpleNamespace(session=SimpleNamespace(truncated=[]))
            index = len(streams)
            branch.push = lambda _: [
                (np.ones(7680, dtype=np.float32) * (index + 1), mx.full((2, 12), index))
            ]
            streams.append(branch)
            return branch

        p = Performance.__new__(Performance)
        p.k = 3
        p.stream = SimpleNamespace(
            session=SimpleNamespace(key=mx.random.key(7), cfg=Settings())
        )
        p.verifier = SimpleNamespace(
            score=lambda wave, text: {
                "score": {1: 0.4, 2: 0.8, 3: 0.5}[int(wave[0])],
                "wer": 0,
            }
        )
        info = {}
        with patch("performance.fork", candidate):
            wave, codes = p.search(Event("Hello"), info)[0]
        self.assertIs(p.stream, streams[1])
        self.assertEqual(info["selected"], 1)
        self.assertEqual(wave[0], 2)
        self.assertTrue((codes == 1).all().item())


if __name__ == "__main__":
    unittest.main()
