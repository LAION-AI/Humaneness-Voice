"""Pipe test. Withhold the last event until the first 240 ms of PCM has arrived."""

import argparse
import json
import os
import selectors
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent


def check_pipe():
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "live.wav"
        args = [
            sys.executable,
            "-B",
            "-u",
            str(ROOT / "generate.py"),
            "stream",
            "--jsonl",
            "--pcm",
            "--metadata",
            "--output",
            str(out),
            "--instruction",
            "A warm and natural adult voice, close microphone.",
        ]
        with subprocess.Popen(
            args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0
        ) as p:
            try:
                start = time.monotonic()
                p.stdin.write(b'{"text":"Do you see that light?","cue":"curious"}\n')
                data = bytearray()
                with selectors.DefaultSelector() as select:
                    select.register(p.stdout, selectors.EVENT_READ)
                    while len(data) < 3 * 3840 * 2:
                        if not select.select(45):
                            raise TimeoutError(
                                "No PCM received with the input pipe open"
                            )
                        block = os.read(p.stdout.fileno(), 3 * 3840 * 2 - len(data))
                        if not block:
                            raise RuntimeError("Unexpected end of PCM")
                        data.extend(block)
                elapsed = time.monotonic() - start
                assert p.poll() is None
                print(
                    "First 240 ms of PCM before final input, including Python startup and model load:",
                    round(elapsed, 3),
                    "s",
                )
                p.stdin.write(
                    b'{"text":"I think they found us!","cue":"excited and relieved","final":true}\n'
                )
                # Keep stdin open even after the last event. A final event must finish the turn.
                with selectors.DefaultSelector() as select:
                    select.register(p.stdout, selectors.EVENT_READ)
                    while True:
                        if not select.select(45):
                            raise TimeoutError(
                                "Did not finish while stdin remained open"
                            )
                        block = os.read(p.stdout.fileno(), 65536)
                        if not block:
                            break
                        data.extend(block)
                assert p.wait(timeout=10) == 0
            finally:
                if p.poll() is None:
                    p.kill()
                    p.wait()
        stats = json.loads(out.with_suffix(".json").read_text())
        assert stats["chunks"] == 2 and stats["blocks"] >= 3 and not stats["truncated"]
        wav, sr = sf.read(out, dtype="float32")
        assert sr == 48000 and len(wav) == stats["frames"] * 3840 == len(data) // 2
        pcm = np.frombuffer(data, dtype="<i2") / 32768
        assert np.max(abs(wav - pcm)) < 1 / 32768 and np.max(abs(wav)) > 0.01
        print(
            "PASS",
            len(data),
            "PCM bytes agree with 48 kHz WAV,",
            stats["chunks"],
            "chunks,",
            stats["blocks"],
            "blocks",
        )


def check_audio(with_search, contrastive=False):
    from engine import Engine, Settings, baseline
    from performance import Performance
    from streaming import Event

    engine = Engine()
    cfg = Settings(instruction="Warm, natural adult voice.")
    text = "We finally made it home."
    wave, codes = baseline(engine.session(cfg), text, "relieved")
    streamed = Performance(engine, cfg)
    blocks = list(streamed.push(Event(text, "relieved", True)))
    replay = np.concatenate([x for x, _ in blocks])
    assert np.array_equal(
        np.asarray(codes), np.concatenate([np.asarray(c) for _, c in blocks])
    )
    assert len(wave) == len(replay) == len(codes) * 3840
    corr = np.corrcoef(wave, replay)[0, 1]
    print("Same codes, full vs streaming correlation", corr)
    assert corr > 0.99
    if not with_search:
        return

    from verifier import ROOT as search_root
    from verifier import filters

    expected = json.loads((search_root / "mel.json").read_text())["mel_filters"]
    np.testing.assert_allclose(np.asarray(expected).T, filters(80), atol=1e-7)
    # Make the synthetic reference from this run. No recorded voice is needed.
    from generate import reference_audio

    with tempfile.TemporaryDirectory() as tmp:
        ref = Path(tmp) / "reference.wav"
        sf.write(ref, wave, 48000, subtype="PCM_24")
        samples = reference_audio(ref, True)
    performer = Performance(
        engine,
        Settings(window=0),
        samples,
        placement="dual",
        chorus=2,
        metadata=True,
        contrastive=contrastive,
    )
    assert performer.automatic
    events = [
        Event("I can hear them coming.", style="whisper"),
        Event("We finally made it home!", style="relieved", final=True),
    ]
    decoder = engine.codec.make_streaming_decoder(num_quantizers=12)
    for event in events:
        # Replay only the winners through a fresh decoder to detect cache leakage.
        parts = list(performer.push(event))
        decision = performer.records[-1]
        rows = decision["candidates"]
        assert len(rows) == 2
        chosen = rows[decision["selected"]]
        assert chosen["score"] == max(r["score"] for r in rows if "score" in r)
        assert sum(len(part) for _, part in parts) == chosen["frames"]
        for row in rows:
            if "score" in row:
                spk = 0.7 * row["identity"] + 0.3 * row["timbre"]
                assert np.isclose(row["score"], spk * (1 - row["wer"]))
        for audio, part in parts:
            ref_wave = np.asarray(decoder.decode_frames(part)).mean(axis=1)
            np.testing.assert_allclose(ref_wave, audio, atol=1e-6)
    if contrastive:
        first, second = performer.records
        assert first["negative"] and first["stop_cfg"] == 2.0
        assert second["pivot"] and not second["negative"]
    print("PASS dual reference, two Chorus decisions and winner-only replay")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-search", action="store_true")
    parser.add_argument(
        "--contrastive",
        action="store_true",
        help="Run the optional search test with opposing prompts and a history reset",
    )
    args = parser.parse_args()
    check_pipe()
    check_audio(args.with_search or args.contrastive, args.contrastive)
