"""Run with python -m unittest -v checks from the example directory."""

import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

import assets
from generate import render
from small_acting import Model, Take, attend, filtered_logits, prompt

WEIGHTS = os.environ.get("SMALL_ACTING_WEIGHTS")
TAKE = Take(
    "We finally made it home.",
    "GENERAL: relieved and warm, natural close-mic speech.\nSCRIPT:\n(relieved, exhaling) [2.7 seconds duration] We finally made it home.",
    34,
    alias="Alice",
)


class SmallActingTests(unittest.TestCase):
    def test_prompt(self):
        # Record segment boundaries without downloading the tokenizer.
        pieces = []

        class Recorder:
            def encode(_, text, add_special_tokens):
                self.assertFalse(add_special_tokens)
                pieces.append(text)
                return SimpleNamespace(ids=[len(pieces)])

        ids = prompt(TAKE, Recorder())
        self.assertEqual(ids, [151644, 1, 2, 3, 4, 5, 6, 151645, 7, 151644, 8, 151669])
        self.assertEqual(pieces[2], "Speaker: Alice")
        self.assertEqual(pieces[4], TAKE.text)
        self.assertIn(TAKE.instruction, pieces[3])
        pieces.clear()
        prompt(replace(TAKE, alias=None, language="de"), Recorder())
        self.assertEqual(pieces[2], "None")
        self.assertIn("- Language:\nGerman\n", pieces[3])

    def test_invalid_inputs(self):
        for change in (
            {"text": " "},
            {"instruction": ""},
            {"alias": "A\nB"},
            {"frames": 501},
            {"frames": 1},
            {"language": "fr"},
            {"seed": -1},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(TAKE, **change)

    def test_ties_and_nucleus(self):
        logits = mx.array([1.0, 3.0, 2.0, 2.0])
        _, scores = filtered_logits(logits, top_k=2, top_p=1.0)
        self.assertEqual(scores.tolist(), [3.0, 2.0, 2.0, -np.inf])
        _, scores = filtered_logits(mx.zeros(4), top_p=0.5)
        self.assertEqual(scores.tolist(), [0.0, 0.0, 0.0, -np.inf])

    def test_offline_integrity(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("assets.subprocess.run") as run,
        ):
            root = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                assets.prepare(root, check_only=True)
            (root / "tokenizer.json").write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                assets.prepare(root)
            run.assert_not_called()

    def test_stop_before_audio(self):
        model = object.__new__(Model)
        model.text = mx.zeros((1, 2))
        model.backbone = lambda x, c: x
        model.talk = lambda x, c: x
        model.stop_logits = lambda h: mx.array([0.0, 1.0])
        with self.assertRaisesRegex(ValueError, "two frames"):
            model.generate([0], TAKE, greedy=True)

    def test_rotary_attention(self):
        # Independent NumPy calculation for grouped Qwen heads and interleaved Talker heads.
        rng = np.random.default_rng(123)
        for local, dim, kv in [(False, 128, 1), (True, 80, 2)]:

            def sample(heads, dim=dim):
                return rng.normal(size=(1, 4, heads, dim)).astype(np.float32)

            q, k, v = sample(2), sample(kv), sample(kv)
            theta = np.arange(4)[:, None, None] * 1e6 ** (-np.arange(0, dim, 2) / dim)

            def rotate(x, local=local, theta=theta):
                a, b = (x[..., ::2], x[..., 1::2]) if local else np.split(x, 2, axis=-1)
                y = a * np.cos(theta) - b * np.sin(theta)
                z = a * np.sin(theta) + b * np.cos(theta)
                return (
                    np.stack([y, z], axis=-1).reshape(x.shape)
                    if local
                    else np.concatenate([y, z], axis=-1)
                )

            def heads(x):
                return x.transpose(0, 2, 1, 3)

            scores = heads(rotate(q)) @ heads(rotate(k)).swapaxes(-1, -2) / np.sqrt(dim)
            probs = np.exp(scores) * np.tri(4)
            expected = (
                (probs / probs.sum(-1, keepdims=True) @ heads(v))
                .transpose(0, 2, 1, 3)
                .reshape(1, 4, -1)
            )
            cache = {}
            got = mx.concatenate(
                [
                    attend(
                        *[mx.array(x[:, i : i + 1]) for x in (q, k, v)],
                        cache,
                        0,
                        dim,
                        local,
                    )
                    for i in range(4)
                ],
                axis=1,
            )
            np.testing.assert_allclose(np.asarray(got), expected, atol=2e-5)


@unittest.skipUnless(WEIGHTS, "Set SMALL_ACTING_WEIGHTS to run checkpoint tests")
class CheckpointTests(unittest.TestCase):
    def test_cache_and_heads(self):
        root = Path(WEIGHTS)
        tok = Tokenizer.from_file(str(root / "tokenizer.json"))
        ids = prompt(TAKE, tok)
        self.assertNotEqual(ids, prompt(replace(TAKE, alias=None), tok))
        model = Model(root)
        x = model.text[mx.array([ids])]
        cache = {}
        model.backbone(x, cache)
        mx.eval(cache)

        def compare(a, b):
            a, b = [np.asarray(z.astype(mx.float32)).flatten() for z in (a, b)]
            self.assertGreater(
                float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))), 0.995
            )

        for frame in [list(range(12)), list(range(1023, 1011, -1))]:
            row = model.embed(mx.array([[[151656] + frame]]))
            x = mx.concatenate([x, row], axis=1)
            y = model.backbone(row, cache)
            compare(y, model.backbone(x, {}))
            local = {}
            full = y
            h = model.talk(y, local)
            for j, code in enumerate(frame[:-1]):
                z = model.audio[j][code].reshape(1, 1, -1)
                full = mx.concatenate([full, z], axis=1)
                h = model.talk(z, local)
            compare(
                model.code_logits(h, 11),
                model.code_logits(model.talk(full, {})[:, -1:, :], 11),
            )

    def test_fixed_history(self):
        # Independent NumPy FP32 forward pass on the pinned weights. For head j,
        # teacher-force codes 0..j-1, rather than feeding back sampled predictions.
        root = Path(WEIGHTS)
        tok = Tokenizer.from_file(str(root / "tokenizer.json"))
        model = Model(root)
        ids = prompt(TAKE, tok)
        x = model.backbone(model.text[mx.array([ids])], {})
        cache = {}
        expected = [242, 126, 69, 1010, 627, 717, 151, 861, 59, 56, 162, 714]
        for j, code in enumerate(expected):
            h = model.talk(x, cache)
            if j == 0:
                stop = np.asarray(model.stop_logits(h).astype(mx.float32)).flatten()
                np.testing.assert_allclose(stop, [8.88944, -7.39229], atol=0.25)
            # Allow nearby ranks across Metal implementations and BF16 rounding.
            logits = model.code_logits(h, j).reshape(-1)
            self.assertLess(int(mx.sum(logits > logits[code]).item()), 5)
            x = model.audio[j][j].reshape(1, 1, -1)

    def test_waveform(self):
        wave = render(Path(WEIGHTS).resolve(), TAKE)
        self.assertEqual(wave.ndim, 1)
        self.assertEqual(len(wave) % 3840, 0)
        self.assertGreaterEqual(len(wave), 7680)
        self.assertLessEqual(len(wave), (TAKE.frames + 45) * 3840)
        self.assertTrue(np.isfinite(wave).all())
        self.assertGreater(np.std(wave), 1e-5)
