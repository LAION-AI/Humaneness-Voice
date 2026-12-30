"""HV18 interleaved stream v1. One user header, one or more text/audio events."""

import warnings
from collections import deque
from dataclasses import dataclass

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

from assets import DEFAULT_ROOT
from model import NQ, PAD, Model, filtered_logits

LANGS = {
    "en": "English",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "nl": "Dutch",
}
TEXT_START, TEXT_END, FINAL, START, END, USER, ASSIST = (
    151648,
    151649,
    151661,
    151669,
    151670,
    151654,
    151656,
)


@dataclass(frozen=True)
class Settings:
    instruction: str = ""
    language: str = "en"
    seed: int = 777
    cfg: float = 2.0
    temperature: float = 0.76
    top_p: float = 0.90
    top_k: int = 50
    window: int = 2
    limit: int = 160

    def __post_init__(self):
        if self.language not in LANGS or not 0 <= self.seed < 2**32:
            raise ValueError("Invalid language or seed")
        if (
            not 1 <= self.cfg <= 5
            or not 0 < self.temperature <= 3
            or not 0 < self.top_p <= 1
            or not 1 <= self.top_k <= 1024
        ):
            raise ValueError("Invalid sampling options")
        if not 0 <= self.window <= 8 or not 10 <= self.limit <= 512:
            raise ValueError("Expected window 0–8 and frame limit 10–512")
        validate(self.instruction)


def validate(text):
    if not isinstance(text, str) or "<|" in text or len(text) > 2000:
        raise ValueError(
            "Use plain text of at most 2000 characters without special tokens"
        )


def text_rows(ids):
    return mx.concatenate(
        [
            mx.array(ids, dtype=mx.int32)[:, None],
            mx.full((len(ids), NQ), PAD, dtype=mx.int32),
        ],
        axis=1,
    )


def audio_rows(codes, slot):
    return mx.concatenate(
        [mx.full((len(codes), 1), slot, dtype=mx.int32), codes.astype(mx.int32)], axis=1
    )


def enc(tok, s):
    return tok.encode(s, add_special_tokens=False).ids


def header(tok, cfg, ref=None, neutral=False):
    language = "" if neutral else LANGS[cfg.language]
    s = f"<|im_start|>user\nMODE: HV18_STREAM\nLANGUAGE: {language}"
    if not neutral and cfg.instruction.strip():
        s += "\nGENERAL: " + cfg.instruction.strip()
    if neutral:
        ref = None
    if ref is not None:
        if ref.ndim != 2 or ref.shape[1] != 12 or not 1 <= len(ref) <= 188:
            raise ValueError("Expected 1–188 reference frames with 12 codes each")
        s += "\nVOICE_REF: "
    rows = [text_rows(enc(tok, s))]
    if ref is not None:
        rows.extend([text_rows([START]), audio_rows(ref, USER), text_rows([END])])
    rows.append(text_rows(enc(tok, "\n<|im_end|>\n<|im_start|>assistant\n")))
    return mx.concatenate(rows)


def chunk(tok, text, cue, final):
    validate(text)
    validate(cue)
    if not text.strip():
        raise ValueError("Empty speech chunk")
    cue = cue.strip()
    if cue and not cue.startswith(("(", "[")):
        cue = f"({cue})"
    rendered = (cue + " " + text.strip()).strip()
    ids = (
        [TEXT_START]
        + enc(tok, rendered)
        + [TEXT_END]
        + ([FINAL] if final else [])
        + [START]
    )
    if len(ids) > 512:
        raise ValueError("Split this text into shorter chunks")
    return text_rows(ids)


def guided(logits, scale):
    rows = logits.astype(mx.float32).reshape(-1, logits.shape[-1])
    return rows[0] if scale == 1 else rows[1] + scale * (rows[0] - rows[1])


class Engine:
    def __init__(self, root=DEFAULT_ROOT):
        from mlx_audio.codec.models.moss_audio_tokenizer import MossAudioTokenizer

        self.tok = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.model = Model(root)
        self.codec = MossAudioTokenizer.from_pretrained(root / "codec")

    def session(self, settings, reference=None):
        return Session(self, settings, reference)

    def reference(self, samples):
        codes = self.codec.encode_audio(samples, sample_rate=48000, num_quantizers=12)
        mx.eval(codes)
        return codes


class Session:
    """Owns history, PRNG and cache for a single turn. Use one consumer."""

    def __init__(self, engine, cfg, reference=None):
        self.engine, self.cfg = engine, cfg
        self.headers = [header(engine.tok, cfg, reference)]
        if cfg.cfg > 1:
            self.headers.append(header(engine.tok, cfg, neutral=True))
        self.key = mx.random.key(cfg.seed)
        self.history = deque(maxlen=cfg.window or None)
        self.cache = None
        self.completed = 0
        self.rebuilds = 0
        self.closed = False
        self.truncated = []
        self.busy = False
        self.searching = False
        self.rendered = None
        self.negative_cue = ""
        self.cap_stop = False
        self.pace = "normal"

    @property
    def stop_scale(self):
        return min(self.cfg.cfg, 2.0) if self.cap_stop else self.cfg.cfg

    def prefill(self, blocks):
        m = self.engine.model
        if self.cache is None or (self.cfg.window and self.completed > self.cfg.window):
            if self.cache is not None:
                self.rebuilds += 1
            self.cache = [{} for _ in self.headers]
            blocks = [
                mx.concatenate([h, *(past[i] for past in self.history), blocks[i]])
                for i, h in enumerate(self.headers)
            ]
        return mx.concatenate(
            [m.backbone(m.embed(b[None]), c) for b, c in zip(blocks, self.cache)],
            axis=0,
        )

    def frame(self, x, can_stop, threshold):
        m, cfg = self.engine.model, self.cfg
        local = {}
        h = m.talk(x, local)
        if can_stop:
            prob = mx.softmax(guided(m.stop_logits(h), self.stop_scale))[1].item()
            if prob >= threshold:
                return None
        codes = []
        keys = mx.random.split(self.key, num=13)
        self.key = keys[12]
        for i in range(NQ):
            logits = guided(m.code_logits(h, i), cfg.cfg)
            order, scores = filtered_logits(
                logits / cfg.temperature, cfg.top_k, cfg.top_p
            )
            code = order[mx.random.categorical(scores, key=keys[i])]
            codes.append(code)
            if i + 1 < NQ:
                h = m.talk(mx.broadcast_to(m.audio[i][code], x.shape), local)
        result = mx.stack(codes).astype(mx.int32)
        mx.eval(result, self.key)
        return result

    def codes(self, text, cue="", *, final):
        if self.closed or self.busy:
            raise RuntimeError("Turn closed or already generating")
        tok = self.engine.tok
        rendered = self.rendered
        blocks = [chunk(tok, rendered or text, "" if rendered else cue, final)]
        if len(self.headers) == 2:
            blocks.append(chunk(tok, text, self.negative_cue, final))
        self.busy = True
        success = False
        try:
            x = self.prefill(blocks)
            minimum = min(10, 2 * len(text.split()) + 2)
            pace = self.pace
            if pace == "very_fast":
                minimum = max(4, min(8, len(text) // 4))
            factor = {"slow": 2.05, "very_slow": 2.65}.get(pace, 1.45)
            maximum = min(self.cfg.limit, max(50, int(len(text.strip()) * factor) + 40))
            searching = self.searching
            if searching:
                # Budget up to 115 frames for short Chorus phrases unless the caller sets a lower cap.
                minimum = 10
                maximum = min(self.cfg.limit, max(115, maximum))
            threshold = (0.5 if searching else 0.65) if final else 0.42
            frames = []
            for i in range(maximum):
                code = self.frame(x, i >= minimum, threshold)
                if code is None:
                    break
                frames.append(code)
                yield code
                m = self.engine.model
                feedback = m.embed(audio_rows(code[None], ASSIST)[None])
                x = mx.concatenate(
                    [m.backbone(feedback, c) for c in self.cache], axis=0
                )
            else:
                self.truncated.append(self.completed)
                warnings.warn(
                    "Reached the frame limit. Check for truncated speech.", stacklevel=2
                )
            end = text_rows([END])
            if not final:
                for cache in self.cache:
                    self.engine.model.backbone(
                        self.engine.model.text[end[:, 0]][None], cache
                    )
                    mx.eval(cache)
                tail = mx.concatenate([audio_rows(mx.stack(frames), ASSIST), end])
                self.history.append([mx.concatenate([b, tail]) for b in blocks])
            self.completed += 1
            success = True
        finally:
            self.busy = False
            if final or not success:
                self.closed = True
                self.cache = None
                self.history.clear()


def mono(stereo, count):
    data = np.asarray(stereo.astype(mx.float32))
    if data.shape != (3840 * count, 2) or not np.isfinite(data).all():
        raise ValueError(f"Invalid codec output {data.shape}")
    return data.mean(axis=1)


def baseline(session, text, cue=""):
    codes = mx.stack(list(session.codes(text, cue, final=True)))
    wave = mono(
        session.engine.codec.decode_audio_codes(codes, num_quantizers=12), len(codes)
    )
    if np.max(np.abs(wave)) < 1e-5:
        raise ValueError("Silent output")
    return wave, codes
