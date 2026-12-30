"""Reference placement, per-phrase direction and single-prefix Chorus Search."""

import math
import sys
from copy import copy
from dataclasses import replace

import mlx.core as mx
import numpy as np

from engine import ASSIST, END, audio_rows, chunk, header, text_rows
from profiles import NEGATIVE, Profile, abrupt, direct
from streaming import Stream
from verifier import Verifier, Whisper, audio16


def prior(tok, transcript, codes):
    """A prior assistant event, with no final marker and no audible playback."""
    return mx.concatenate(
        [chunk(tok, transcript, "", False), audio_rows(codes, ASSIST), text_rows([END])]
    )


def headers(tok, cfg, reference, placement, history, cap, negative=""):
    if placement not in ("header", "in-stream", "dual"):
        raise ValueError("Unknown placement")
    hdr = None if placement == "in-stream" or reference is None else reference[:cap]
    cond = header(tok, cfg, hdr)
    if placement != "header":
        if history is None:
            raise ValueError("Missing reference history")
        cond = mx.concatenate([cond, history])
    if cfg.cfg == 1:
        return [cond]
    if negative and reference is not None:
        # Only the comparison header gets this direction. No prior speech here.
        other = replace(cfg, instruction=negative)
        return [cond, header(tok, other, reference[:cap])]
    return [cond, header(tok, cfg, neutral=True)]


def fork(stream, key, temperature):
    """Mutable cache holders are private. MLX arrays are replaced, never mutated."""
    branch = copy(stream)
    parent = stream.session
    child = copy(parent)
    branch.session = child
    child.history = parent.history.copy()
    child.truncated = parent.truncated.copy()
    child.cache = None if parent.cache is None else [d.copy() for d in parent.cache]
    child.searching = True
    child.key = key
    child.cfg = replace(parent.cfg, temperature=temperature)
    # Pinned MLX-Audio 0.6.13 stores one list of attention states per codec stage.
    decoder = copy(stream.decoder)
    decoder._decoder_caches = [
        None if layer is None else [copy(state) for state in layer]
        for layer in decoder._decoder_caches
    ]
    branch.decoder = decoder
    return branch


def rates(k, temperature):
    if k == 1:
        return [temperature]
    offsets = {2: (-0.04, 0.04), 3: (-0.08, 0, 0.06), 4: (-0.08, -0.04, 0, 0.06)}
    return [round(min(3.0, max(0.01, temperature + d)), 6) for d in offsets[k]]


def assess(verifier, wave, text, truncated):
    if truncated:
        return {"rejected": "frame limit"}
    if len(wave) < 7680 or np.mean(wave.astype(np.float64) ** 2) < 0.004**2:
        return {"rejected": "silent or too short"}
    result = verifier.score(wave, text)
    if result["wer"] >= 1:
        return {
            "rejected": "word error rate >= 1",
            "wer": result["wer"],
            "hypothesis": result["hypothesis"],
        }
    if not math.isfinite(result["score"]):
        return {"rejected": "invalid score"}
    return result


def best(rows):
    valid = [i for i, row in enumerate(rows) if "score" in row]
    if not valid:
        raise ValueError(
            "No usable Chorus take. Check the words, cue, audio and frame limit."
        )
    return max(valid, key=lambda i: (rows[i]["score"], -rows[i]["wer"]))


class Performance:
    def __init__(
        self,
        engine,
        base,
        samples=None,
        *,
        placement="header",
        transcript=None,
        chorus=1,
        style=None,
        pace=None,
        effect=None,
        adaptive=False,
        contrastive=False,
        first=3,
        stride=6,
        metadata=False,
    ):
        if chorus not in (1, 2, 3, 4):
            raise ValueError("Chorus population must be 1–4")
        if samples is None and (
            placement != "header" or chorus > 1 or transcript is not None
        ):
            raise ValueError("This mode requires a reference waveform")
        if transcript is not None and (placement == "header" or not transcript.strip()):
            raise ValueError(
                "A nonempty reference transcript is for in-stream or dual placement"
            )
        self.base = base
        self.k = chorus
        self.metadata = metadata
        self.records = []
        self.profile = Profile(style or "neutral", pace or "normal")
        self.effect = effect
        self.contrastive = contrastive
        self.active = bool(adaptive or contrastive or style or pace or effect)
        self.placement = placement
        self.ref = engine.reference(samples) if samples is not None else None
        self.prior = None
        self.automatic = False
        whisper = None
        if placement != "header":
            if transcript is None:
                whisper = Whisper()
                transcript = whisper.transcribe(audio16(samples), base.language)
                self.automatic = True
                if not transcript.strip():
                    raise ValueError(
                        "No reference speech detected. Supply --reference-text."
                    )
            self.prior = prior(engine.tok, transcript, self.ref)
        self.verifier = (
            Verifier(samples, base.language, whisper) if chorus > 1 else None
        )
        session = engine.session(base)
        session.cap_stop = contrastive
        self.stream = Stream(session, first, stride)
        self.prefix = None
        self.failed = False

    @property
    def frames(self):
        return self.stream.frames

    @property
    def session(self):
        return self.stream.session

    def prepare(self, event):
        s = self.session
        if s.closed or self.failed:
            raise RuntimeError("Turn is closed")
        if self.effect and not s.completed and not event.effect:
            event = replace(event, effect=self.effect)
        self.active = self.active or bool(event.style or event.pace or event.effect)
        previous = self.profile.bucket
        if self.active:
            self.profile, cfg, cap, clean, rendered, tier = direct(
                self.base,
                event,
                self.profile,
                s.completed,
                contrastive=self.contrastive,
            )
            if self.base.cfg == 1:
                cfg = replace(cfg, cfg=1.0)
            event = replace(event, text=clean, cue="")
        else:
            cfg, cap, rendered, tier = self.base, None, None, None
        bucket = self.profile.bucket
        negative, s.negative_cue = (
            NEGATIVE.get(bucket, ("", ""))
            if self.ref is not None and cfg.cfg > 1
            else ("", "")
        )
        pivot = s.completed > 0 and abrupt(previous, bucket)
        if pivot:
            # Drop generated speech from both branches before forking candidates.
            # Reference events live in the prefix. The PCM decoder stays continuous.
            s.history.clear()
        fingerprint = (cfg.instruction, cap, cfg.cfg > 1, negative)
        if pivot or self.prefix != fingerprint:
            s.headers = headers(
                s.engine.tok, cfg, self.ref, self.placement, self.prior, cap, negative
            )
            if s.cache is not None:
                s.cache = None
                s.rebuilds += 1
            self.prefix = fingerprint
        s.cfg = cfg
        s.rendered = rendered
        s.pace = self.profile.pace
        info = {
            "tier": tier,
            "cfg": cfg.cfg,
            "temperature": cfg.temperature,
            "header_cap": cap,
            "style": self.profile.style if self.active else None,
            "pace": s.pace,
        }
        if self.contrastive:
            info.update(
                bucket=bucket,
                negative=bool(negative),
                pivot=pivot,
                stop_cfg=s.stop_scale,
            )
        return event, info

    def search(self, event, info):
        rows = []
        keys = mx.random.split(self.session.key, num=self.k)
        chosen = None
        for j, temp in enumerate(rates(self.k, self.session.cfg.temperature)):
            branch = fork(self.stream, keys[j], temp)
            before = len(branch.session.truncated)
            blocks = list(branch.push(event))
            wave = np.concatenate([w for w, _ in blocks])
            row = assess(
                self.verifier, wave, event.text, len(branch.session.truncated) > before
            )
            rows.append({"temperature": temp, "frames": len(wave) // 3840, **row})
            if "score" in row and best(rows) == j:
                chosen = (branch, blocks)
        index = best(rows)
        self.stream, winning_blocks = chosen
        info.update(selected=index, candidates=rows)
        print(
            f"Chorus chose candidate {index + 1}/{self.k}, score {rows[index]['score']:.4f}",
            file=sys.stderr,
        )
        return winning_blocks

    def push(self, event):
        success = False
        try:
            event, info = self.prepare(event)
            blocks = (
                self.stream.push(event) if self.k == 1 else self.search(event, info)
            )
            if self.metadata:
                self.records.append(info)
            yield from blocks
            success = True
        finally:
            if not success:
                self.failed = True
