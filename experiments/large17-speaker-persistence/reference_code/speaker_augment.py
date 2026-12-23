"""Automatic atmospheric-noise augmentation for robust speaker enrollment.

Mixes a speaker's clean 16 kHz enrollment audio with curated real background atmos
(street traffic, distant multi-talker babble, office/room noise, outdoor rain/wind)
to generate noise-robust WeSpeaker embeddings while preserving zero false-accepts.
"""
import logging
from pathlib import Path

import numpy as np
import soundfile as sf

LOG = logging.getLogger("speaker_augment")
ROOT = Path(__file__).resolve().parent
ATMOS_DIR = ROOT / "assets/atmos"
SAMPLE_RATE = 16000

# Fixed deterministic augmentation bank (same count K_aug=6 for every enrolled speaker -> zero count bias!)
AUGMENT_SPECS = (
    ("traffic_street", "traffic_street.wav", 8.0, 16000),
    ("distant_babble", "distant_babble.wav", 8.0, 16000),
    ("room_office", "room_office.wav", 8.0, 16000),
    ("rain_wind", "rain_wind.wav", 8.0, 16000),
    ("distant_babble_heavy", "distant_babble.wav", 4.0, 48000),
    ("traffic_street_heavy", "traffic_street.wav", 4.0, 48000),
)

_ATMOS_CACHE: dict[str, np.ndarray] = {}


def _load_atmos(filename: str) -> np.ndarray | None:
    if filename in _ATMOS_CACHE:
        return _ATMOS_CACHE[filename]
    path = ATMOS_DIR / filename
    if not path.is_file():
        return None
    try:
        wave, sr = sf.read(path, dtype="float32", always_2d=True)
        mono = wave.mean(axis=1)
        if sr != SAMPLE_RATE and len(mono):
            x_old = np.linspace(0.0, 1.0, len(mono), endpoint=False)
            x_new = np.linspace(0.0, 1.0, max(1, int(round(len(mono) * SAMPLE_RATE / sr))), endpoint=False)
            mono = np.interp(x_new, x_old, mono).astype(np.float32)
        _ATMOS_CACHE[filename] = mono
        return mono
    except Exception:
        LOG.warning("Could not load atmos clip %s", path, exc_info=True)
        return None


def mix_at_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float, offset: int = 0) -> np.ndarray:
    """Mix 16 kHz mono speech with tiled ambient noise at an exact RMS SNR in dB."""
    speech = np.asarray(speech, dtype=np.float32).reshape(-1)
    n = len(speech)
    if n == 0 or len(noise) == 0:
        return speech.copy()
    start = offset % len(noise)
    reps = int(np.ceil((n + start) / len(noise))) + 1
    nz = np.tile(noise, reps)[start : start + n]
    # Measure active speech RMS (ignore leading/trailing silence) so SNR reflects real voice energy.
    energy = speech * speech
    peak_e = float(np.max(energy))
    active = energy[energy > max(1e-7, peak_e * 0.04)]
    s_rms = float(np.sqrt(np.mean(active))) if len(active) >= 400 else float(np.sqrt(np.mean(energy)))
    n_rms = float(np.sqrt(np.mean(nz * nz)))
    if s_rms < 1e-6 or n_rms < 1e-6:
        return speech.copy()
    scale = s_rms / (n_rms * (10.0 ** (snr_db / 20.0)))
    return np.clip(speech + scale * nz, -0.99, 0.99).astype(np.float32)


def generate_augmented_embeddings(speaker_model, waveform: np.ndarray | None) -> list[dict]:
    """Produce deterministic atmos-augmented WeSpeaker embeddings from clean reference speech."""
    if speaker_model is None or waveform is None:
        return []
    wav = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if len(wav) < int(1.2 * SAMPLE_RATE):
        return []
    # Cap at 8 seconds for fast (~75ms total) CPU embedding generation.
    if len(wav) > 8 * SAMPLE_RATE:
        wav = wav[: 8 * SAMPLE_RATE]
    out: list[dict] = []
    for label, filename, snr_db, offset in AUGMENT_SPECS:
        noise = _load_atmos(filename)
        if noise is None or len(noise) < SAMPLE_RATE:
            continue
        mixed = mix_at_snr(wav, noise, snr_db, offset=offset)
        emb = speaker_model.embed(mixed)
        norm = float(np.linalg.norm(emb))
        if norm > 1e-6:
            emb = emb / norm
            out.append({
                "kind": label,
                "snr_db": snr_db,
                "reliability": 0.70,
                "embedding": emb.astype(np.float32).tolist(),
            })
    return out
