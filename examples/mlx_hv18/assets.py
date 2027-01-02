"""Fetch only the pinned data files used by the HV 1.8 v4 MLX runtime."""

import argparse
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

DEFAULT_ROOT = (
    Path(os.environ.get("HV18_WEIGHTS", Path(__file__).resolve().parent / "weights"))
    .expanduser()
    .resolve()
)
BASE = "laion/Humaneness-Voice-1.8-Streaming-GRPO-v4-FullFT"
REVISION = "ce9c153494cc2e1c37977c2d8efea74d41e6c2c6"
CODEC = "OpenMOSS-Team/MOSS-Audio-Tokenizer-v2"
CODEC_REVISION = "f6e20e543b33d2c252a7ef71bdf8aa71e5ff9169"
SPEECH_URL = f"https://huggingface.co/{BASE}/resolve/{REVISION}"
CODEC_URL = f"https://huggingface.co/{CODEC}/resolve/{CODEC_REVISION}"

FILES = {
    "v4.safetensors": (
        f"{SPEECH_URL}/model.safetensors",
        "3f24ebbc91a37e895279689d2907b67d72c1afdda12de5c07a20277954c849f7",
    ),
    "tokenizer.json": (
        f"{SPEECH_URL}/tokenizer.json",
        "06902d1fb775216338802205886a24bc715ccc606bd872a892e3d3c83ca1b9e2",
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


SEARCH = {
    "ears.safetensors": [
        "https://huggingface.co/laion/humaneness-ears-base-medium/resolve/818506970d93c809a3295a0a02c40dee8ff2bfc3/medium/model.safetensors",
        "00f30de0f7d656d2a1e86bdc629673ff8b576532e1263b02bcebdfc2763e54f1",
    ],
    "whisper.safetensors": [
        "https://huggingface.co/openai/whisper-large-v3-turbo/resolve/41f01f3fe87f28c78e2fbf8b568835947dd65ed9/model.safetensors",
        "542566a422ae4f3fd23f1ba11add198fca01bbf82e66e6a2857b3f608b1eb9d1",
    ],
    "whisper.json": [
        "https://huggingface.co/openai/whisper-large-v3-turbo/raw/41f01f3fe87f28c78e2fbf8b568835947dd65ed9/tokenizer.json",
        "297b13372ac43916285644fb9687add3cc62ee2a1adb60da3dc25cc94c1871fd",
    ],
    "generation.json": [
        "https://huggingface.co/openai/whisper-large-v3-turbo/raw/41f01f3fe87f28c78e2fbf8b568835947dd65ed9/generation_config.json",
        "cce11bfe3aaa6ae9e072ea2637caaec8795e68d9b67e655a5af16ee509681a4c",
    ],
    "mel.json": [
        "https://huggingface.co/laion/humaneness-ears-base-medium/raw/818506970d93c809a3295a0a02c40dee8ff2bfc3/medium/preprocessor_config.json",
        "9b5cd03a36fbb8a627c64d98a5b5b126ead95a77720723944487311f0110b666",
    ],
}


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(
                f"SHA-256 mismatch: {path}. Move the file aside before retrying."
            )


def manifest(with_search=False):
    files = FILES.copy()
    if with_search:
        files.update({"search/" + name: entry for name, entry in SEARCH.items()})
    return files


def require_files(root, *, whisper=False, chorus=False):
    needed = list(FILES)
    if whisper or chorus:
        needed.extend(
            "search/" + name
            for name in SEARCH
            if chorus or name.startswith(("whisper", "generation"))
        )
    for name in needed:
        if not (root / name).is_file():
            option = " --with-search" if whisper or chorus else ""
            raise FileNotFoundError(
                f"Missing {root / name}. Run python assets.py{option} first."
            )


def prepare(root, check_only=False, with_search=False):
    for name, (url, digest) in manifest(with_search).items():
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
                        "-q",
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
    parser.add_argument(
        "--with-search",
        action="store_true",
        help="Include Whisper and EARS for transcription and Chorus",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Verify existing files without downloading",
    )
    args = parser.parse_args()
    prepare(DEFAULT_ROOT, args.check_only, args.with_search)
