"""Verify direct TTS endings and recover an unheard suffix without replaying PCM."""
import base64
import math
import time

import httpx
import numpy as np
from scipy.signal import resample_poly

from asr_chunk_search import align_prefix
from streaming_boundaries import boundary_tokens, written_suffixes

PCM_RATE = 48000
FRAME_SAMPLES = 3840
FIRST_HOLD_SAMPLES = int(.20 * PCM_RATE)
HOLD_SAMPLES = int(.36 * PCM_RATE)


class CapturedTake:
    def __init__(self, emit):
        self.emit = emit
        self.chunks = []
        self.pending = np.empty(0, np.float32)
        self.sent = 0

    def feed(self, samples):
        self.chunks.append(samples)
        self.pending = np.concatenate((self.pending, samples))
        hold = FIRST_HOLD_SAMPLES if len(self.chunks) == 1 else HOLD_SAMPLES
        return self.release(self.sent + max(0, len(self.pending) - hold))

    def release(self, until):
        count = min(max(0, until - self.sent), len(self.pending))
        if not count:
            return False
        chunk, self.pending = self.pending[:count], self.pending[count:]
        self.sent += count
        return self.emit(chunk)

    def finish(self):
        return self.release(self.sent + len(self.pending))

    def waveform(self):
        return np.concatenate(self.chunks) if self.chunks else self.pending


def merge_compound_words(target_tokens, word_tuples):
    """Merge adjacent ASR tokens whose concatenation matches a German compound target token.
    word_tuples: list of (token, end, start).
    """
    target_set = set(target_tokens)
    merged = []
    i = 0
    n = len(word_tuples)
    while i < n:
        hit = False
        for span in (3, 2):
            if i + span <= n:
                joined = "".join(word_tuples[i + k][0] for k in range(span))
                if joined in target_set:
                    merged.append((joined, word_tuples[i + span - 1][1], word_tuples[i][2]))
                    i += span
                    hit = True
                    break
        if not hit:
            merged.append(word_tuples[i])
            i += 1
    return merged


_PHONETIC_MAP = str.maketrans({
    "ä": "e", "ö": "o", "ü": "u", "p": "b", "t": "d", "k": "g", "v": "f", "w": "f",
})


def _similar_word(a, b):
    if a == b:
        return True
    if not a or not b:
        return False
    na = a.lower().replace("ß", "ss").replace("ck", "g").replace("dt", "d").translate(_PHONETIC_MAP)
    nb = b.lower().replace("ß", "ss").replace("ck", "g").replace("dt", "d").translate(_PHONETIC_MAP)
    if na == nb:
        return True
    if abs(len(a) - len(b)) >= 2 and (a.startswith(b) or b.startswith(a)):
        return False
    if abs(len(na) - len(nb)) > 2:
        return False
    prev = list(range(len(nb) + 1))
    for i, ca in enumerate(na, 1):
        cur = [i]
        for j, cb in enumerate(nb, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] <= (1 if min(len(na), len(nb)) < 6 else 2)


def _fuzzy_matches(target, heard, matches):
    anchors = [(-1, -1), *matches, (len(target), len(heard))]
    out = list(matches)
    for (t0, h0), (t1, h1) in zip(anchors, anchors[1:]):
        t_gap = range(t0 + 1, t1)
        h_gap = list(range(h0 + 1, h1))
        if not h_gap:
            continue
        hi = 0
        for ti in t_gap:
            while hi < len(h_gap):
                if _similar_word(heard[h_gap[hi]], target[ti]):
                    out.append((ti, h_gap[hi]))
                    hi += 1
                    break
                hi += 1
    out.sort()
    return out


def check_ending(text, timestamps, samples, sent=0):
    """Return (verified, unheard suffix, end of the last matched word)."""
    target = boundary_tokens(text)
    if not target:
        return True, "", 0.
    words = []
    for value in timestamps:
        try:
            end = float(value["end"])
            if not math.isfinite(end) or not 0 <= end <= samples / PCM_RATE + .08:
                continue
            start = float(value.get("start", end))
            if not math.isfinite(start) or not 0 <= start <= end:
                continue
            words.extend((token, end, start) for token in boundary_tokens(value["word"]))
        except (KeyError, TypeError, ValueError):
            continue
    if not words:
        return False, None, 0.
    words = merge_compound_words(target, words)
    heard = [word for word, _, _ in words]
    matches = _fuzzy_matches(target, heard, align_prefix(target, heard, final=True)["matches"])
    ending = min(2, len(target))
    if (len(matches) >= max(ending, math.ceil(len(target) * .72))
            and [i for i, _ in matches[-ending:]] == list(range(len(target) - ending, len(target)))):
        return True, "", words[matches[-1][1]][1]
    # Exact prefix match (strictest case, handles short prefixes safely).
    if len(heard) < len(target) and heard == target[:len(heard)]:
        suffix = written_suffixes(text).get(len(heard))
        if suffix:
            return False, suffix, words[-1][1]
    # A visibly clipped last word can be replaced only while all of it is
    # still buffered, so the listener does not hear the same onset twice.
    matched = len(heard) - 1
    if (len(heard) <= len(target) and heard[:-1] == target[:matched]
            and 3 <= len(heard[-1]) < len(target[matched])
            and target[matched].startswith(heard[-1])
            and words[-1][2] * PCM_RATE >= math.ceil(sent / FRAME_SAMPLES) * FRAME_SAMPLES):
        suffix = written_suffixes(text).get(matched)
        if suffix:
            return False, suffix, words[matched-1][1] if matched else 0.
    # Alignment-tolerant prefix recovery for longer/expressive takes where ASR had
    # one earlier spelling hiccup AND the take genuinely stopped before the end.
    if matches and len(target) >= 6:
        last_t, last_h = matches[-1]
        if (last_t < len(target) - 1
                and last_h == len(heard) - 1
                and len(matches) >= max(4, math.ceil((last_t + 1) * .78))
                and len(matches) >= 2
                and matches[-2][0] == last_t - 1):
            suffix = written_suffixes(text).get(last_t + 1)
            if suffix:
                return False, suffix, words[last_h][1]
    return False, None, 0.


class CompletionVerifier:
    def __init__(self, url):
        self.client = httpx.Client(base_url=url, timeout=httpx.Timeout(.9, connect=.25), trust_env=False)

    def close(self):
        self.client.close()

    def check(self, text, waveform, sent=0):
        started = time.monotonic()
        if len(waveform) < 4800 or float(np.mean(waveform**2)) < 1e-8:
            return (False, None, 0.), 0
        wave = np.clip(resample_poly(waveform, 1, 3), -1, 1).astype("<f4")
        clip = base64.b64encode(wave.tobytes()).decode("ascii")
        try:
            response = self.client.post("/batch/parakeet_ultra", json={"audio": [clip]})
            response.raise_for_status()
            words = response.json()["results"][0]["timestamps"]
            result = check_ending(text, words, len(waveform), sent)
        except (httpx.HTTPError, ValueError, TypeError, KeyError, IndexError):
            result = (False, None, 0.)
        return result, round((time.monotonic() - started) * 1000)
