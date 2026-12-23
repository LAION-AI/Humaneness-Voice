"""Bound the spoken-script and codec history of one TTS response."""
from collections import deque
from dataclasses import dataclass
import re

import numpy as np
import torch

VOICE_CONTEXT_FRAMES = 75
VOICE_STYLE_CHANGE_FRAMES = 15
LARGE_REFERENCE_MIN_FRAMES = 63
LARGE_REFERENCE_MAX_FRAMES = 187
CONTINUATION_TAKES = 4
CONTINUATION_FRAMES = 185
TOTAL_ASSISTANT_MAX_FRAMES = 310
SCRIPT_HEADER = "\nSCRIPT:\n"
DURATION_TAG = re.compile(r"\[(\d+(?:\.\d+)?)\s+seconds duration\]")


ANCHOR_FRAMES = 25
ANCHOR_SAMPLES = 76800


def replace_script_durations(script_block, actual_seconds, *, max_drift=None):
    """Scale duration tags in a completed SCRIPT block to match actual rendered audio duration."""
    if not script_block or actual_seconds <= 0.1:
        return script_block
    matches = list(DURATION_TAG.finditer(script_block))
    if not matches:
        return script_block
    planned = [float(match.group(1)) for match in matches]
    total_planned = sum(planned)
    if total_planned <= 0.1:
        return script_block
    scale = actual_seconds / total_planned
    if max_drift is not None:
        scale = min(1.0 + max_drift, max(1.0 - max_drift, scale))
    parts, cursor = [], 0
    for match, duration in zip(matches, planned):
        parts.append(script_block[cursor:match.start()])
        parts.append(f"[{max(0.45, duration * scale):.2f} seconds duration]")
        cursor = match.end()
    parts.append(script_block[cursor:])
    return "".join(parts)


@dataclass(frozen=True)
class VoiceAnchor:
    codes: torch.Tensor
    audio: np.ndarray
    style: str


@dataclass(frozen=True)
class CompletedTake:
    text: str
    script: str
    neutral_script: str
    codes: torch.Tensor


@dataclass(frozen=True)
class AssistantPrefix:
    takes: tuple[CompletedTake, ...]
    codes: torch.Tensor

    def extend(self, prompt, spec):
        general, _, current = prompt.partition(SCRIPT_HEADER)
        neutral = prompt == spec["unconditional"] and prompt != spec["prompt"]
        past = [take.neutral_script if neutral else take.script for take in self.takes]
        return SCRIPT_HEADER.join((general, "\n".join((*past, current)))), {
            **spec,
            "text": " ".join((*[take.text for take in self.takes], spec["text"])),
            "frames": spec["frames"] + len(self.codes),
        }


class VoiceContext:
    """Keep full matching script/code pairs, turn voice anchors, and a short fallback voice reference."""

    def __init__(self, previous=None, *, session_anchor=None, session_cps=None):
        self.previous = previous
        self.session_anchor = session_anchor
        self.anchor = None
        self.first_anchor = None
        self.turn_rms_db = None
        self.turn_cps = session_cps
        self.codec_primed_takes = 0
        self.chorus_join_takes = 0
        self.cross_turn_anchor_frames = 0
        self.tail = None
        self.style = None
        self.pace = "normal"
        self.history = deque(maxlen=CONTINUATION_TAKES)
        self.max_used_frames = 0
        self.max_prefix_takes = 0
        self.max_prefix_frames = 0
        self.continued_takes = 0
        self.chorus_blocks = 0
        self.chorus_fallbacks = 0
        self.verified_takes = 0
        self.unverified_takes = 0
        self.repaired_takes = 0
        self.verification_ms = 0

    def remember_anchor(self, style, codes, audio):
        if len(codes) and len(audio):
            anchor = VoiceAnchor(codes[-ANCHOR_FRAMES:].clone(),
                                 audio[-ANCHOR_SAMPLES:].copy(), style)
            self.anchor = anchor
            if self.first_anchor is None:
                # Keep up to 4.5s of the turn's opening take to prevent multi-sentence drift.
                self.first_anchor = VoiceAnchor(
                    codes[:ANCHOR_FRAMES].clone(),
                    audio[:48000 * 4].copy(),
                    style,
                )

    def for_piece(self, style, has_reference):
        # Never splice recent_voice onto an existing reference audio: dual-reference
        # concatenation (Round 1 C12) creates an acoustic cut that causes timbre/F0 jumps.
        # Use recent_voice ONLY when there is no base reference file.
        if has_reference:
            return None
        if self.tail is None:
            if self.previous is not None and len(self.previous.codes) >= LARGE_REFERENCE_MIN_FRAMES:
                self.cross_turn_anchor_frames = len(self.previous.codes)
                self.max_used_frames = max(self.max_used_frames, self.cross_turn_anchor_frames)
                return self.previous.codes
            return None
        frames = VOICE_CONTEXT_FRAMES if self.style == style else VOICE_STYLE_CHANGE_FRAMES
        tail = self.tail[-frames:]
        if len(tail) < LARGE_REFERENCE_MIN_FRAMES:
            return None
        self.max_used_frames = max(self.max_used_frames, len(tail))
        return tail

    def assistant_prefix(self, next_frames=0):
        if not self.history:
            return None
        budget = min(CONTINUATION_FRAMES, max(0, TOTAL_ASSISTANT_MAX_FRAMES - int(next_frames)))
        if budget < 20:
            return None
        takes = list(self.history)
        while takes and sum(len(take.codes) for take in takes) > budget:
            takes.pop(0)
        if not takes:
            return None
        return AssistantPrefix(tuple(takes), torch.cat([take.codes for take in takes]))

    def record_continuation(self, prefix):
        self.max_prefix_takes = max(self.max_prefix_takes, len(prefix.takes))
        self.max_prefix_frames = max(self.max_prefix_frames, len(prefix.codes))
        self.max_used_frames = max(self.max_used_frames, len(prefix.codes))
        self.continued_takes += 1

    def remember(self, style, codes, spec, *, script_verified=True, pace="normal"):
        if not len(codes):
            self.history.clear()
            return
        if self.tail is not None and style == self.style and pace == self.pace and len(codes) < VOICE_CONTEXT_FRAMES:
            previous = VOICE_CONTEXT_FRAMES - len(codes)
            self.tail = torch.cat((self.tail[-previous:], codes))
        else:
            self.tail = codes[-VOICE_CONTEXT_FRAMES:].clone()
        if pace != self.pace:
            self.history.clear()
            self.turn_cps = None
        self.style = style
        self.pace = pace
        if not script_verified or len(codes) > CONTINUATION_FRAMES:
            self.history.clear()
            return
        actual_seconds = len(codes) * 0.08
        raw_script = replace_script_durations(spec["prompt"].partition(SCRIPT_HEADER)[2], actual_seconds, max_drift=0.12)
        raw_neutral = replace_script_durations(spec["unconditional"].partition(SCRIPT_HEADER)[2], actual_seconds, max_drift=0.12)
        self.history.append(CompletedTake(
            spec["text"], raw_script, raw_neutral, codes.clone(),
        ))
        while sum(len(take.codes) for take in self.history) > CONTINUATION_FRAMES:
            self.history.popleft()
