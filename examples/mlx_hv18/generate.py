"""HV 1.8 v4 on Apple Silicon. Offline, seeded, local synthesis."""

import argparse
import json
import math
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import mlx.core as mx
import numpy as np
import soundfile as sf

from assets import CODEC_REVISION, DEFAULT_ROOT, REVISION, require_files
from engine import LANGS, Engine, Settings, baseline
from performance import Performance
from profiles import EFFECTS, PACES, STYLES
from streaming import Chunker, input_events, json_events

RATE = 48000


def reference_audio(path, normalize):
    with sf.SoundFile(path) as src:
        if src.channels not in (1, 2) or not 1 <= src.frames / src.samplerate <= 15:
            raise ValueError("Use a 1–15 second mono or stereo recording")
        samples = src.read(dtype="float32", always_2d=True)
        rate = src.samplerate
    if not np.isfinite(samples).all() or np.max(abs(samples)) < 1e-5:
        raise ValueError("Invalid or silent reference")
    if rate != RATE:
        from scipy.signal import resample_poly

        common = math.gcd(RATE, rate)
        samples = resample_poly(samples, RATE // common, rate // common, axis=0)
    if normalize:
        db = 10 * np.log10(np.mean(samples**2) + 1e-9)
        samples *= 10 ** (np.clip(-20 - db, -3, 3) / 20)
    return samples


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "mode", choices=["baseline", "stream"], nargs="?", default="baseline"
    )
    g = p.add_mutually_exclusive_group()
    g.add_argument("--text")
    g.add_argument("--text-file", type=Path)
    g.add_argument(
        "--jsonl", action="store_true", help="Read committed text events on stdin"
    )
    p.add_argument(
        "--pcm",
        action="store_true",
        help="Write raw 48 kHz mono signed 16-bit little-endian PCM to stdout",
    )
    p.add_argument("--first", type=int, default=3)
    p.add_argument("--stride", type=int, default=6)
    p.add_argument("--instruction", default="", help="General voice and direction")
    p.add_argument("--cue", default="", help="Delivery cue for this line")
    p.add_argument("--language", choices=LANGS, default="en")
    p.add_argument("--reference-wav", type=Path)
    p.add_argument("--placement", choices=("header", "in-stream", "dual"))
    p.add_argument(
        "--reference-text",
        help="Words in the reference clip, otherwise transcribed locally",
    )
    p.add_argument(
        "--chorus", nargs="?", type=int, const=4, default=1, choices=(1, 2, 3, 4)
    )
    p.add_argument("--adaptive", action="store_true")
    p.add_argument(
        "--contrastive",
        action="store_true",
        help="Enable adaptive profiles, stop guidance cap and history resets. "
        "A reference enables opposing prompts for strong styles.",
    )
    p.add_argument("--style", choices=sorted(STYLES))
    p.add_argument("--pace", choices=sorted(PACES))
    p.add_argument("--effect", choices=sorted(EFFECTS))
    p.add_argument("--seed", type=int, default=777)
    p.add_argument("--cfg", type=float, default=2)
    p.add_argument("--temperature", type=float, default=0.76)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument(
        "--window", type=int, help="Rolling history length. 0 keeps the full turn."
    )
    p.add_argument("--limit", type=int, default=160)
    p.add_argument("--output", type=Path)
    p.add_argument("--metadata", action="store_true")
    a = p.parse_args()
    if a.mode == "baseline" and (
        a.adaptive
        or a.contrastive
        or a.style
        or a.pace
        or a.effect
        or a.placement
        or a.reference_text is not None
        or a.chorus > 1
    ):
        p.error(
            "Choose stream for the extended controls. Use --output for an offline WAV."
        )
    a.placement = a.placement or ("dual" if a.chorus > 1 else "header")
    if a.window is None:
        a.window = 0 if a.chorus > 1 else 2
    if (a.placement != "header" or a.chorus > 1) and not a.reference_wav:
        p.error("Provide --reference-wav for in-stream, dual or Chorus")
    if a.reference_text is not None and (
        a.placement == "header" or not a.reference_text.strip()
    ):
        p.error(
            "--reference-text requires in-stream or dual placement and a transcript"
        )
    if a.chorus > 1 and not 11 <= a.limit <= 375:
        p.error(
            "Use --limit 11–375 for Chorus (10 required frames and 30 s scorer context)"
        )
    if a.text_file:
        a.text = a.text_file.read_text(encoding="utf-8").strip()
    if a.mode == "baseline" and (a.pcm or a.jsonl):
        p.error("--pcm and --jsonl require stream mode")
    if a.mode == "baseline" and (not a.text or not a.output):
        p.error("Specify --text or --text-file and --output")
    if a.pcm and sys.stdout.isatty():
        p.error("Redirect --pcm to a pipe or file")
    if (not a.output and not a.pcm) or (a.metadata and not a.output):
        p.error("Use --output or --pcm. Metadata requires --output")
    if not 1 <= a.first <= 24 or not 1 <= a.stride <= 24:
        p.error("--first and --stride must be between 1 and 24")
    if a.output:
        if a.output.suffix.lower() != ".wav":
            p.error("Use a .wav file")
        if a.output.exists() or (a.metadata and a.output.with_suffix(".json").exists()):
            p.error("Choose a new output name")
        a.output.parent.mkdir(parents=True, exist_ok=True)
    return a


def main():
    a = options()
    cfg = Settings(**{k: vars(a)[k] for k in Settings.__dataclass_fields__})
    start = time.monotonic()
    require_files(
        DEFAULT_ROOT,
        whisper=a.placement != "header" and a.reference_text is None,
        chorus=a.chorus > 1,
    )
    engine = Engine()
    samples = reference_audio(a.reference_wav, True) if a.reference_wav else None
    if a.mode == "baseline":
        session = engine.session(
            cfg, engine.reference(samples) if samples is not None else None
        )
    else:
        stream = Performance(
            engine,
            cfg,
            samples,
            placement=a.placement,
            transcript=a.reference_text,
            chorus=a.chorus,
            style=a.style,
            pace=a.pace,
            effect=a.effect,
            adaptive=a.adaptive,
            contrastive=a.contrastive,
            first=a.first,
            stride=a.stride,
            metadata=a.metadata,
        )
    ready = time.monotonic()
    if a.mode == "baseline":
        wave, codes = baseline(session, a.text, a.cue)
        with sf.SoundFile(
            a.output, mode="x", samplerate=RATE, channels=1, subtype="PCM_24"
        ) as f:
            f.write(wave)
        n = len(codes)
        all_codes = codes.tolist() if a.metadata else None
        extra = {}
    else:
        if a.jsonl:
            events = json_events(sys.stdin, a.cue)
        elif a.text is not None:
            events = Chunker(a.cue).feed(a.text, final=True)
        else:
            events = input_events(sys.stdin.buffer, a.cue)

        all_codes = [] if a.metadata else None
        first = None
        peak = 0.0
        active = 0.0
        blocks = 0
        sink = (
            sf.SoundFile(
                a.output, mode="x", samplerate=RATE, channels=1, subtype="PCM_24"
            )
            if a.output
            else nullcontext()
        )
        with sink as f:
            for event in events:
                begin = time.monotonic()
                for wave, part in stream.push(event):
                    if a.pcm:
                        sys.stdout.buffer.write(
                            np.clip(np.rint(wave * 32768), -32768, 32767)
                            .astype("<i2")
                            .tobytes()
                        )
                        sys.stdout.buffer.flush()
                    if f:
                        f.write(np.clip(wave, -1, 1))
                        f.flush()
                    if first is None:
                        first = round(1000 * (time.monotonic() - begin), 2)
                        print(
                            f"First PCM after {first} ms from first committed text",
                            file=sys.stderr,
                        )
                    blocks += 1
                    peak = max(peak, float(np.max(np.abs(wave))))
                    if a.metadata:
                        all_codes.extend(part.tolist())
                active += time.monotonic() - begin
        if peak < 1e-5:
            raise ValueError("No audible output")
        session = stream.session
        n = stream.frames
        extra = {
            "placement": a.placement if samples is not None else "none",
            "automatic_transcript": stream.automatic,
            "chorus": a.chorus,
            "first_pcm_ms": first,
            "blocks": blocks,
            "chunks": session.completed,
            "rebuilds": session.rebuilds,
            "active_rtf": round(active * 12.5 / n, 3),
            "peak": round(peak, 5),
        }
    elapsed = time.monotonic() - ready
    stats = dict(
        mode=a.mode,
        load_seconds=round(ready - start, 3),
        frames=n,
        seconds=n / 12.5,
        elapsed=round(elapsed, 3),
        rtf=round(elapsed * 12.5 / n, 3),
        peak_mlx_gib=round(mx.get_peak_memory() / 2**30, 3),
        truncated=session.truncated,
        **extra,
    )
    print(json.dumps(stats), file=sys.stderr)
    if a.metadata:
        with a.output.with_suffix(".json").open("x") as f:
            json.dump(
                dict(
                    **stats,
                    settings=asdict(cfg),
                    revision=REVISION,
                    codec=CODEC_REVISION,
                    decisions=stream.records if a.mode == "stream" else [],
                    codes=all_codes,
                ),
                f,
            )


if __name__ == "__main__":
    main()
