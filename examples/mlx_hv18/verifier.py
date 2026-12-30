"""Local MLX speaker verification and transcription from official data-only checkpoints."""

import json
import re
import unicodedata

import mlx.core as mx
import numpy as np
from mlx import nn
from tokenizers import Tokenizer

from assets import DEFAULT_ROOT

ROOT = DEFAULT_ROOT / "search"


def filters(n):
    # Slaney's piecewise-linear/logarithmic mel scale, area normalized.
    step = np.log(6.4) / 27
    mel = np.linspace(0, 15 + np.log(8) / step, n + 2)
    edges = np.where(mel < 15, mel * (200 / 3), 1000 * np.exp(step * (mel - 15)))
    hz = np.arange(201, dtype=float)[:, None] * 40
    ramp = hz - edges
    left = ramp[:, :-2] / np.diff(edges)[:-1]
    right = -ramp[:, 2:] / np.diff(edges)[1:]
    return (
        np.maximum(0, np.minimum(left, right)) * 2 / (edges[2:] - edges[:-2])
    ).astype(np.float32)


def audio16(wave):
    from scipy.signal import resample_poly

    if wave.ndim == 2:
        wave = wave.mean(axis=1)
    return resample_poly(wave.astype(np.float32), 1, 3).astype(np.float32)


def features(samples, n):
    if not 400 <= len(samples) <= 480000 or not np.isfinite(samples).all():
        raise ValueError("Expected finite 16 kHz speech up to 30 seconds")
    if n == 128:
        samples = np.pad(samples, (0, 480000 - len(samples)))
    frames = np.lib.stride_tricks.sliding_window_view(
        np.pad(samples, 200, mode="reflect"), 400
    )[::160][:-1]
    power = np.abs(np.fft.rfft(frames * np.hanning(401)[:-1], axis=-1)) ** 2
    mel = np.log10(np.maximum(1e-10, power @ filters(n)))
    result = (np.maximum(mel, mel.max() - 8) + 4) / 4
    if len(result) % 2:
        result = np.pad(result, ((0, 1), (0, 0)))
    return mx.array(result[None], dtype=mx.float32)


def normalized(x):
    return x / mx.maximum(mx.linalg.norm(x), 1e-9)


class Network:
    def __init__(self, file):
        self.weights = {
            k.removeprefix("model."): v for k, v in mx.load(str(ROOT / file)).items()
        }
        self.dtype = self.weights["encoder.conv1.weight"].dtype
        mx.eval(self.weights)

    def linear(self, x, p):
        v = x @ self.weights[p + ".weight"].T
        bias = self.weights.get(p + ".bias")
        return v + bias if bias is not None else v

    def norm(self, x, p):
        return mx.fast.layer_norm(
            x, self.weights[p + ".weight"], self.weights[p + ".bias"], 1e-5
        )

    def attention(self, x, p, source=None):
        cross = source is not None
        y = self.norm(x, p + "_layer_norm")

        def split(t):
            return t.reshape(1, t.shape[1], -1, 64).transpose(0, 2, 1, 3)

        q = split(self.linear(y, p + ".q_proj"))
        v = source if cross else y
        k = split(self.linear(v, p + ".k_proj"))
        v = split(self.linear(v, p + ".v_proj"))
        mask = "causal" if p.startswith("decoder") and not cross else None
        z = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125, mask=mask)
        return x + self.linear(
            z.transpose(0, 2, 1, 3).reshape(x.shape), p + ".out_proj"
        )

    def block(self, x, p, source=None):
        x = self.attention(x, p + ".self_attn")
        if source is not None:
            x = self.attention(x, p + ".encoder_attn", source)
        y = self.norm(x, p + ".final_layer_norm")
        return x + self.linear(nn.gelu(self.linear(y, p + ".fc1")), p + ".fc2")

    def encode(self, samples, n, layers):
        x = features(samples, n).astype(self.dtype)
        for i in (1, 2):
            p = f"encoder.conv{i}"
            w = self.weights[p + ".weight"].transpose(0, 2, 1)
            x = nn.gelu(
                mx.conv1d(x, w, stride=i, padding=1) + self.weights[p + ".bias"]
            )
        x = x + self.weights["encoder.embed_positions.weight"][: x.shape[1]]
        means = []
        for i in range(layers):
            x = self.block(x, f"encoder.layers.{i}")
            if n == 80:
                means.append(x[0].mean(axis=0))
        return self.norm(x, "encoder.layer_norm"), means


class Ears(Network):
    def __init__(self):
        super().__init__("ears.safetensors")

    def mlp(self, x, p):
        return self.linear(
            nn.gelu(self.linear(self.norm(x, p + ".0"), p + ".1")), p + ".3"
        )

    def speaker(self, samples):
        x, means = self.encode(samples, 80, 12)
        x = x[0]
        avg = x.mean(axis=0)
        std = mx.sqrt(mx.maximum(((x - avg) ** 2).mean(axis=0), 1e-8))
        pooled = mx.concatenate([avg, x.min(axis=0), x.max(axis=0), std])

        def head(name):
            p = name + "_mix."
            z = self.mlp(mx.stack(means), p + "project")
            gates = mx.softmax(
                self.linear(z, p + "gate")[:, 0] + self.weights[p + "layer_bias"]
            )
            mix = self.norm((z * gates[:, None]).sum(axis=0), p + "out_norm")
            return normalized(self.mlp(mx.concatenate([pooled, mix]), name + "_head"))

        a, b = head("identity"), head("timbre")
        mx.eval(a, b)
        return np.asarray(a), np.asarray(b)


class Whisper(Network):
    def __init__(self):
        super().__init__("whisper.safetensors")
        self.tok = Tokenizer.from_file(str(ROOT / "whisper.json"))
        self.conf = json.loads((ROOT / "generation.json").read_text())

    def transcribe(self, samples, language):
        c = self.conf
        src, _ = self.encode(samples, 128, 32)
        mx.eval(src)
        prefix = [
            c["decoder_start_token_id"],
            c["lang_to_id"][f"<|{language}|>"],
            c["task_to_id"]["transcribe"],
            c["no_timestamps_token_id"],
        ]
        ids = prefix.copy()
        table = self.weights["decoder.embed_tokens.weight"]
        project = self.weights.get("proj_out.weight", table)
        # Greedy decoding with forced language and no timestamps.
        for step in range(112):
            x = (
                table[mx.array(ids)][None]
                + self.weights["decoder.embed_positions.weight"][: len(ids)]
            )
            for i in range(4):
                x = self.block(x, f"decoder.layers.{i}", src)
            logits = self.norm(x[:, -1, :], "decoder.layer_norm") @ project.T
            scores = np.asarray(
                logits[0, : c["eos_token_id"] + 1].astype(mx.float32)
            ).copy()
            suppress = c["suppress_tokens"] + (
                c["begin_suppress_tokens"] if not step else []
            )
            scores[[j for j in suppress if j < len(scores)]] = -np.inf
            nxt = int(scores.argmax())
            if nxt == c["eos_token_id"]:
                break
            ids.append(nxt)
        return self.tok.decode(ids[len(prefix) :]).strip()


def words(text):
    text = (
        unicodedata.normalize("NFKC", text.casefold()).replace("’", "").replace("'", "")
    )
    return re.findall(r"[^\W_]+", text)


def wer(text, hypothesis):
    ref, hyp = words(text), words(hypothesis)
    if not ref:
        raise ValueError("Chorus needs spoken words")
    prev = list(range(len(hyp) + 1))
    for i, a in enumerate(ref, 1):
        row = [i]
        for j, b in enumerate(hyp, 1):
            row.append(min(row[-1] + 1, prev[j] + 1, prev[j - 1] + int(a != b)))
        prev = row
    return prev[-1] / len(ref)


class Verifier:
    def __init__(self, reference, language, whisper=None):
        self.language = language
        self.ears = Ears()
        self.ref = self.ears.speaker(audio16(reference))
        self.whisper = whisper or Whisper()

    def score(self, wave, text):
        samples = audio16(wave)
        hyp = self.whisper.transcribe(samples, self.language)
        error = wer(text, hyp)
        ids, timbre = self.ears.speaker(samples)
        a = float(ids @ self.ref[0])
        b = float(timbre @ self.ref[1])
        similarity = 0.7 * a + 0.3 * b
        return {
            "hypothesis": hyp,
            "wer": error,
            "identity": a,
            "timbre": b,
            "similarity": similarity,
            "score": similarity * (1 - error),
        }
