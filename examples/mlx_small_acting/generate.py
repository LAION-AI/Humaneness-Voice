"""Render one Small Acting utterance as a local 48 kHz mono WAV."""

import argparse
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import soundfile as sf
from tokenizers import Tokenizer

from assets import FILES
from small_acting import Model, Take, prompt


def decode(root, codes):
    from mlx_audio.codec.models.moss_audio_tokenizer import MossAudioTokenizer

    codec = MossAudioTokenizer.from_pretrained(root / "codec")
    stereo = codec.decode_audio_codes(codes, num_quantizers=12)
    wave = np.asarray(stereo.astype(mx.float32))
    if wave.shape != (len(codes) * 3840, 2) or not np.isfinite(wave).all():
        raise ValueError(f"Invalid codec output {wave.shape}")
    mono = wave.mean(axis=1)
    peak = float(np.max(np.abs(mono)))
    if peak > 1:
        mono *= 0.99 / peak
    return mono


def render(root, take, greedy=False):
    for name in FILES:
        if not (root / name).is_file():
            raise FileNotFoundError(
                f"Missing {name}. Prepare weights with assets.py first."
            )
    ids = prompt(take, Tokenizer.from_file(str(root / "tokenizer.json")))
    model = Model(root)
    codes = model.generate(ids, take, greedy)
    del model
    mx.clear_cache()
    return decode(root, codes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--text", required=True, help="Only the words to speak")
    parser.add_argument(
        "--instruction",
        required=True,
        help=r"Acting instruction, including literal \n or newlines",
    )
    parser.add_argument(
        "--alias", help="Explicitly insert Speaker: NAME into the reference field"
    )
    parser.add_argument("--language", choices=("en", "de"), default="en")
    parser.add_argument(
        "--frames",
        type=int,
        required=True,
        help="Expected length at 12.5 frames per second",
    )
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".wav" or args.output.exists():
        parser.error("Choose a new .wav file")
    try:
        take = Take(
            args.text,
            args.instruction.replace("\\n", "\n"),
            args.frames,
            args.alias,
            args.language,
            args.seed,
        )
    except ValueError as exc:
        parser.error(str(exc))
    start = time.perf_counter()
    try:
        wave = render(args.weights.resolve(), take, args.greedy)
    except FileNotFoundError as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        sf.write(stream, wave, 48000, format="WAV", subtype="PCM_24")
    print(
        f"{args.output}: {len(wave) / 48000:.2f}s audio in {time.perf_counter() - start:.2f}s"
    )


if __name__ == "__main__":
    main()
