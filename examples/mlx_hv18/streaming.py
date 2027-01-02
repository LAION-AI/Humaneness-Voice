"""Pull audio as soon as a small group of frames is ready. No playback device needed."""

import codecs
import json
import re
from dataclasses import dataclass

import mlx.core as mx

from engine import mono


@dataclass(frozen=True)
class Event:
    text: str
    cue: str = ""
    final: bool = False
    style: str = ""
    pace: str = ""
    effect: str = ""


class Chunker:
    """Hold the last phrase until EOF or more text, for an accurate final flag."""

    def __init__(self, cue=""):
        self.buffer = ""
        self.cue = cue
        self.closed = False

    def feed(self, delta, *, final=False):
        if self.closed:
            raise RuntimeError("Input already ended")
        self.buffer += delta
        result = []
        while True:
            cut = None
            words = list(re.finditer(r"\S+", self.buffer))
            for i, word in enumerate(words[:-1], 1):
                token = word.group()
                if re.fullmatch(r"(?:Dr|Mr|Ms|Mrs|St|Prof|Nr|[A-Z])\.", token):
                    continue
                if (
                    re.search(r"""[.!?…]["'”»)]*$""", token)
                    or (i >= 6 and token.endswith((",", ":", ";")))
                    or i >= 16
                ):
                    cut = word.end()
                    break
            if cut is None:
                break
            result.append(Event(self.buffer[:cut].strip(), self.cue))
            self.buffer = self.buffer[cut:].lstrip()
        if len(self.buffer.strip()) > 2000:
            raise ValueError("Excessively long text fragment")
        if final:
            self.closed = True
            if not self.buffer.strip():
                raise ValueError("Missing final text")
            result.append(Event(self.buffer.strip(), self.cue, True))
            self.buffer = ""
        return result


def input_events(raw, cue):
    parser = Chunker(cue)
    decoder = codecs.getincrementaldecoder("utf-8")()
    while data := raw.read1(4096):
        yield from parser.feed(decoder.decode(data))
    yield from parser.feed(decoder.decode(b"", final=True), final=True)


def json_events(lines, cue):
    for line in lines:
        if not line.strip():
            continue
        obj = json.loads(line)
        if (
            not isinstance(obj, dict)
            or not isinstance(obj.get("text"), str)
            or not isinstance(obj.get("cue", cue), str)
            or any(
                not isinstance(obj.get(k, ""), str) for k in ("style", "pace", "effect")
            )
            or set(obj) - {"text", "cue", "final", "style", "pace", "effect"}
            or type(obj.get("final", False)) is not bool
        ):
            raise ValueError(
                "Expected a text event with optional cue and boolean final"
            )
        event = Event(**{"cue": cue, **obj})
        yield event
        if event.final:
            return
    raise ValueError("Missing final event, set final to true on the last line")


class Stream:
    """Each push consumes one committed phrase and yields mono float32 blocks."""

    def __init__(self, session, first=3, stride=6):
        if not 1 <= first <= 24 or not 1 <= stride <= 24:
            raise ValueError("Decoder block sizes must be 1–24 frames")
        self.session = session
        self.decoder = session.engine.codec.make_streaming_decoder(num_quantizers=12)
        self.first, self.stride = first, stride
        self.frames = 0
        self.failed = False

    def decode(self, batch):
        codes = mx.stack(batch)
        wave = mono(self.decoder.decode_frames(codes), len(batch))
        self.frames += len(batch)
        return wave, codes

    def push(self, event):
        if self.failed:
            raise RuntimeError("Stream was interrupted")
        batch = []
        success = False
        try:
            for code in self.session.codes(event.text, event.cue, final=event.final):
                batch.append(code)
                if len(batch) == (self.first if self.frames == 0 else self.stride):
                    yield self.decode(batch)
                    batch = []
            if batch:
                yield self.decode(batch)
            success = True
        finally:
            if not success:
                self.failed = True
