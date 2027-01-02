"""Fetch only the pinned data files used by the Small Acting MLX example."""

import argparse
import hashlib
import subprocess
import tempfile
from pathlib import Path

SPEECH = "laion/Humaneness-Voice-Small-Acting"
REVISION = "95d0bff7da24729d5a7c9c9d88986d52ed8c939c"
CODEC = "OpenMOSS-Team/MOSS-Audio-Tokenizer-v2"
CODEC_REVISION = "f6e20e543b33d2c252a7ef71bdf8aa71e5ff9169"
SPEECH_URL = f"https://huggingface.co/{SPEECH}/resolve/{REVISION}"
CODEC_URL = f"https://huggingface.co/{CODEC}/resolve/{CODEC_REVISION}"

FILES = {
    "tokenizer.json": (
        f"{SPEECH_URL}/assets/sft3/tokenizer.json",
        "06902d1fb775216338802205886a24bc715ccc606bd872a892e3d3c83ca1b9e2",
    ),
    "small.safetensors": (
        f"{SPEECH_URL}/checkpoints/step-00001725/model.safetensors",
        "0d41e22a45cbfcd6c5e62041521793ca3defea11559985d5b6fed0ccd825f725",
    ),
}
for name, digest in {
    "config.json": "aeb9a0e9d88c74bf9fbaa81ee54443d463e09b5f335b3306bb798e282a10e564",
    "model.safetensors.index.json": "912f52f053e04ff7e9abc8f05aa75dfbb40b31c86a0f4ad5c5a36e4aa28a624f",
    "model-00001-of-00003.safetensors": "2d9f9182f17b143a23937feb87c63c08221bd28e685e4bc2fa55dcdce17fcde7",
    "model-00002-of-00003.safetensors": "d4e48106d0254fe3b00ea0707e88fc6aee076993825e108dd9cef847f9db236e",
    "model-00003-of-00003.safetensors": "d0449fe1b0ef1f6045946867148d8166b9a91a58d0feca4a18b641494d0b22da",
}.items():
    FILES[f"codec/{name}"] = (f"{CODEC_URL}/{name}", digest)


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(
                f"SHA-256 mismatch: {path}. Move the file aside before retrying."
            )


def prepare(root, check_only=False):
    for name, (url, digest) in FILES.items():
        target = root / name
        if target.exists() or check_only:
            verify(target, digest)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
                part = Path(tmp) / "data"
                subprocess.run(
                    [
                        "curl",
                        "--fail",
                        "--location",
                        "--proto",
                        "=https",
                        "--retry",
                        "3",
                        "--output",
                        str(part),
                        url,
                    ],
                    check=True,
                )
                verify(part, digest)
                part.rename(target)
        print("Verified", name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Verify existing files without downloading",
    )
    args = parser.parse_args()
    prepare(args.directory, args.check_only)
