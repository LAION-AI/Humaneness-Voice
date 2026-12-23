"""Four-way block search for the live Humaneness Large 1.7 voice."""
import logging
import math
import os
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio

from asr_chunk_search import ASRSearchScorer, OrderedSearchCommitter, align_prefix
from beam_search import ChunkSearch
from codec_continuity import codec_prefix
from performance import CALM_STYLES, STYLES, target_cps_for
from quality_chunk_search import combine
from speaker import SpeakerModel
from streaming_boundaries import BoundaryASR, UnverifiedSpeechError, boundary_tokens, written_suffixes
from voice_context import ANCHOR_SAMPLES

SEARCH_STREAMS = 4
BLOCK_FRAMES = 10
SAMPLE_RATE = 48000
STOP_TEMPERATURE = float(os.getenv("ROBBY_CHORUS_STOP_TEMP", "0.15"))
CHORUS_TEMPERATURE = float(os.getenv("ROBBY_CHORUS_TEMP", "0.72"))
CHORUS_CALM_TEMPERATURE = float(os.getenv("ROBBY_CHORUS_CALM_TEMP", "0.66"))
LOG = logging.getLogger(__name__)


class ChorusCancelled(Exception):
    """The listening WebSocket interrupted an in-progress search."""


def _measured_cps(spans):
    """Estimate speaking rate in chars/sec across ASR-aligned word timestamps (active from Block 1 >= 0.40s)."""
    if not spans or len(spans) < 2:
        return None
    span_s = float(spans[-1]["end"]) - float(spans[0]["start"])
    if span_s < 0.40:
        return None
    chars = sum(len(w["word"]) for w in spans) + max(0, len(spans) - 1)
    return chars / span_s


def _rms_db(sig):
    frame = 320
    if len(sig) < frame:
        return None
    frames = sig[:len(sig) // frame * frame].reshape(-1, frame)
    power = np.mean(frames * frames, axis=1)
    active = power[power > max(1e-6, float(power.max()) * 0.05)]
    if not len(active):
        return None
    return float(10.0 * np.log10(np.mean(active)))


def _spectral_centroid(sig, sr=16000):
    frame, hop = 640, 320
    if len(sig) < frame:
        return None
    freqs = np.fft.rfftfreq(frame, 1.0 / sr)
    win = np.hanning(frame)
    vals = []
    for i in range(0, len(sig) - frame, hop):
        w = sig[i:i + frame]
        if float(np.mean(w * w)) < 1e-4:
            continue
        mag = np.abs(np.fft.rfft(w * win))
        total = float(np.sum(mag))
        if total > 1e-6:
            vals.append(float(np.sum(freqs * mag) / total))
    return float(np.median(vals)) if vals else None


def _median_f0_hz(sig, sr=16000):
    """Fast autocorrelation median pitch estimator (70-320 Hz) for cross-sentence F0 stability."""
    frame, hop = 800, 400
    if len(sig) < frame:
        return None
    min_lag, max_lag = sr // 320, sr // 70
    f0s = []
    for i in range(0, len(sig) - frame, hop):
        w = sig[i:i + frame]
        e = float(np.dot(w, w))
        if e < 0.015:
            continue
        w = w - float(np.mean(w))
        e = float(np.dot(w, w))
        if e < 0.01:
            continue
        corr = np.correlate(w, w, mode="full")[frame - 1:]
        seg = corr[min_lag:max_lag + 1]
        if not len(seg):
            continue
        peak_idx = int(np.argmax(seg))
        if float(seg[peak_idx]) / e >= 0.42:
            f0s.append(sr / float(min_lag + peak_idx))
    return float(np.median(f0s)) if len(f0s) >= 2 else None


_PHONETIC_MAP = str.maketrans({
    "ä": "e", "ö": "o", "ü": "u", "p": "b", "t": "d", "k": "g", "v": "f", "w": "f",
})


def _phonetic_norm(word):
    return word.lower().replace("ß", "ss").replace("ck", "g").replace("dt", "d").translate(_PHONETIC_MAP)


def _similar_word(a, b):
    """Fuzzy + German-phonetic word equality for shouted/whispered ASR tolerance.
    Rejects clipped prefixes (e.g. 'roll' for 'roller') so genuine cutoffs are never masked.
    """
    if a == b:
        return True
    if not a or not b:
        return False
    na, nb = _phonetic_norm(a), _phonetic_norm(b)
    if na == nb:
        return True
    # Reject clipped words where one token is a strict shorter prefix by >=2 chars.
    if abs(len(a) - len(b)) >= 2 and (a.startswith(b) or b.startswith(a)):
        return False
    if abs(len(na) - len(nb)) > 2:
        return False
    # Fast Levenshtein distance on phonetically normalized tokens
    prev = list(range(len(nb) + 1))
    for i, ca in enumerate(na, 1):
        cur = [i]
        for j, cb in enumerate(nb, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    limit = 1 if min(len(na), len(nb)) < 6 else 2
    return prev[-1] <= limit


def _rescue_fuzzy_matches(target, heard, matches):
    """Fill monotone 1-to-1 slots where ASR phonetically misheard a screamed/whispered word."""
    anchors = [(-1, -1), *matches, (len(target), len(heard))]
    rescued = list(matches)
    for (t0, h0), (t1, h1) in zip(anchors, anchors[1:]):
        t_gap = list(range(t0 + 1, t1))
        h_gap = list(range(h0 + 1, h1))
        if not t_gap or not h_gap:
            continue
        hi = 0
        for ti in t_gap:
            while hi < len(h_gap):
                if _similar_word(heard[h_gap[hi]], target[ti]):
                    rescued.append((ti, h_gap[hi]))
                    hi += 1
                    break
                hi += 1
    rescued.sort()
    return rescued


def merge_german_compounds(target_tokens, heard_spans):
    """Merge adjacent ASR tokens whose concatenation matches a German compound target token."""
    target_set = set(target_tokens)
    out = []
    i = 0
    n = len(heard_spans)
    while i < n:
        hit = False
        for span_len in (3, 2):
            if i + span_len <= n:
                joined = "".join(heard_spans[i + k]["word"] for k in range(span_len))
                if joined in target_set:
                    out.append({
                        "word": joined,
                        "start": heard_spans[i]["start"],
                        "end": heard_spans[i + span_len - 1]["end"],
                    })
                    i += span_len
                    hit = True
                    break
        if not hit:
            out.append(heard_spans[i])
            i += 1
    return out


def aligned_progress(target_text, spans, is_final, *, expressive=False):
    """Compound-aware, fuzzy-phonetic alignment tolerant to shouted/whispered ASR quirks."""
    target = boundary_tokens(target_text)
    suffixes = written_suffixes(target_text)
    if not target or not spans:
        return {"ordered_words": 0, "ordered_start_s": None, "ordered_end_s": None,
                "complete": False, "terminal": bool(is_final)}
    merged = merge_german_compounds(target, spans)
    heard = [w["word"] for w in merged]
    alignment = align_prefix(target, heard, final=is_final)
    matches = _rescue_fuzzy_matches(target, heard, alignment["matches"])
    max_onset_skip = 2 if expressive and len(target) >= 5 else 1
    if not matches or matches[0][0] > max_onset_skip:
        return {"ordered_words": 0, "ordered_start_s": None, "ordered_end_s": None,
                "complete": False, "terminal": bool(is_final)}
    # Never crop word 0 if ASR missed the onset of a loud shout or soft whisper.
    start_s = merged[matches[0][1]]["start"] if matches[0][0] == 0 else 0.0
    best_count = 0
    best_end_s = None
    matched_so_far = 0
    prev_t = -1
    min_ratio = 0.72 if expressive else 0.78
    for t_idx, h_idx in matches:
        if t_idx - prev_t - 1 > (3 if expressive else 2):
            break
        matched_so_far += 1
        prev_t = t_idx
        count = t_idx + 1
        if matched_so_far / max(1, count) >= min_ratio:
            best_count = count
            best_end_s = merged[h_idx]["end"]
    while best_count > 0 and best_count not in suffixes:
        best_count -= 1
    complete_ratio = 0.72 if expressive else 0.80
    complete = (
        best_count == len(target)
        and matches[-1][0] == len(target) - 1
        and matched_so_far / max(1, len(target)) >= complete_ratio
    )
    # Prevent fake 1-word fallbacks on natural EOS when ASR slightly misspelled the final word.
    if not complete and is_final and len(target) >= 3:
        last_t, last_h = matches[-1]
        if (last_t == len(target) - 2
                and matched_so_far / len(target) >= complete_ratio
                and last_h + 1 < len(merged)
                and _similar_word(merged[-1]["word"], target[-1])):
            complete = True
            best_count = len(target)
            best_end_s = merged[-1]["end"]
    return {
        "ordered_words": best_count,
        "ordered_start_s": start_s,
        "ordered_end_s": best_end_s,
        "complete": bool(complete),
        "terminal": bool(is_final),
    }


def speaker_wer_reward(row, similarity):
    gate = 1. - min(1., max(0., float(row["prefix_wer"])))
    speaker = min(1., max(0., float(similarity)))
    return {**row, "speaker_similarity": float(similarity), "speaker_score": speaker,
            "gate": gate, "reward": gate * speaker, "reward_model": "speaker_wer"}


class SpeakerQuality:
    def __init__(self, reference):
        self.speaker = SpeakerModel()
        self._ref_cache = {}
        self.reference = self.reference_embedding(reference)

    def reference_embedding(self, reference=None):
        if reference is None:
            return self.reference
        key = Path(reference).resolve()
        if key not in self._ref_cache:
            wave, rate = sf.read(reference, dtype="float32", always_2d=True)
            anchor = torch.from_numpy(wave[:15 * rate].mean(axis=1))
            self._ref_cache[key] = self.speaker.embed(
                torchaudio.functional.resample(anchor, rate, 16000).numpy()
            )
        return self._ref_cache[key]

    def embedding(self, audio):
        if len(audio) < 3200 or float(audio.square().mean()) <= 1e-8:
            return None
        return self.speaker.embed(audio.numpy())

    def identity(self, audio, reference_path=None):
        ref = self.reference_embedding(reference_path)
        vectors = [self.embedding(wave) for wave in audio]
        return [float(vector @ ref) if vector is not None else -1. for vector in vectors]

    def score(self, audio, style, rows, anchor=None, weight=0., *,
              first_anchor=None, session_anchor=None, prev_db=None, prev_cent=None, prev_f0=None,
              same_style=True, reference_path=None, target_cps=None, prev_cps=None):
        ref = self.reference_embedding(reference_path)
        vectors = [self.embedding(wave) for wave in audio]
        scored = []
        anchor_cps = None
        has_prev_segment = target_cps is not None and prev_cps is not None
        if has_prev_segment:
            # Blend Segment k's active cadence with target_cps (60/40) so adjacent segments stay
            # locked smoothly without locking in a slow outlier.
            anchor_cps = 0.60 * float(prev_cps) + 0.40 * float(target_cps)
        elif target_cps is not None:
            anchor_cps = float(target_cps)
        elif prev_cps is not None:
            anchor_cps = float(prev_cps)
        if same_style:
            w_ref, w_prev, w_first, w_sess = 0.25, 0.40, 0.20, 0.15
        else:
            w_ref, w_prev, w_first, w_sess = 0.45, 0.15, 0.20, 0.20
        for row, vector, wave in zip(rows, vectors, audio, strict=True):
            similarity = float(vector @ ref) if vector is not None else -1.
            result = speaker_wer_reward(row, similarity)
            if vector is not None and (anchor is not None or first_anchor is not None or session_anchor is not None):
                parts = [(w_ref, result["speaker_score"])]
                if anchor is not None:
                    join = float(np.clip(vector @ anchor, 0., 1.))
                    result["join_similarity"] = join
                    parts.append((w_prev, join))
                if first_anchor is not None:
                    first_sim = float(np.clip(vector @ first_anchor, 0., 1.))
                    result["turn_first_similarity"] = first_sim
                    parts.append((w_first, first_sim))
                if session_anchor is not None:
                    sess_sim = float(np.clip(vector @ session_anchor, 0., 1.))
                    result["session_similarity"] = sess_sim
                    parts.append((w_sess, sess_sim))
                wsum = sum(w for w, _ in parts)
                voice_score = sum(w * v for w, v in parts) / wsum
            else:
                voice_score = result["speaker_score"]
            penalty = 0.0
            if anchor_cps is not None:
                cur_cps = _measured_cps(row.get("timestamps"))
                if cur_cps is not None:
                    result["measured_cps"] = round(cur_cps, 2)
                    rel_err = abs(cur_cps - anchor_cps) / max(anchor_cps, 1.0)
                    if has_prev_segment:
                        # Tighter cross-segment guard (+/-6% free zone, up to 0.35 penalty) to prevent sudden speed jumps.
                        penalty += min(0.35, max(0.0, (rel_err - 0.06) * 0.90))
                    else:
                        # Opening segment or explicit [fast]/[slow] switch: +/-10% natural micro-variation free zone.
                        penalty += min(0.24, max(0.0, (rel_err - 0.10) * 0.55))
            if same_style and len(wave) >= 6400:
                w_np = wave.numpy()
                if prev_db is not None:
                    cur_db = _rms_db(w_np)
                    if cur_db is not None:
                        penalty += min(0.24, max(0.0, (abs(cur_db - prev_db) - 1.5) * 0.038))
                if prev_cent is not None:
                    cur_cent = _spectral_centroid(w_np)
                    if cur_cent is not None:
                        penalty += min(0.20, max(0.0, (abs(cur_cent - prev_cent) - 110.0) / 1400.0))
                if prev_f0 is not None and style in {"neutral", "warm"}:
                    cur_f0 = _median_f0_hz(w_np)
                    if cur_f0 is not None and cur_f0 > 0 and prev_f0 > 0:
                        st_diff = abs(12.0 * math.log2(cur_f0 / prev_f0))
                        penalty += min(0.18, max(0.0, (st_diff - 1.8) * 0.045))
                # Intra-take stability: penalize mid-take voice timbre drift on longer takes (>4s).
                if len(wave) >= 64000 and style in {"neutral", "warm", "sad", "relieved"}:
                    e_head = self.embedding(wave[:32000])
                    e_tail = self.embedding(wave[-32000:])
                    if e_head is not None and e_tail is not None:
                        intra = float(e_head @ e_tail)
                        penalty += min(0.20, max(0.0, (0.72 - intra) * 0.65))
            result["reward"] = result["gate"] * max(0.0, voice_score - penalty)
            scored.append(result)
        return scored


class VoiceQuality(SpeakerQuality):
    def __init__(self, path, reference, device):
        from transformers import AutoModel, AutoTokenizer

        super().__init__(reference)
        self.device = device
        self.model = AutoModel.from_pretrained(path, local_files_only=True, trust_remote_code=True)
        self.model = self.model.eval().to(device)
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        directions = [f"{general} {cue}" for general, cue, *_ in STYLES.values()]
        self.center = self.text_vectors(directions).mean(0)
        self.targets = {}

    @torch.inference_mode()
    def text_vectors(self, directions):
        batch = self.tokenizer(directions, truncation=True, max_length=128, padding=True, return_tensors="pt")
        return self.model.encode_text(batch["input_ids"].to(self.device), batch["attention_mask"].to(self.device))

    @torch.inference_mode()
    def score(self, audio, style, rows, anchor=None, weight=0., *, reference_path=None, **_):
        batch = torch.nn.utils.rnn.pad_sequence(audio, batch_first=True).to(self.device)
        embedded = self.model.encode_waveform(batch, sample_rate=16000).float()
        if style not in self.targets:
            general, cue, *_ = STYLES[style]
            self.targets[style] = F.normalize(self.text_vectors([f"{general} {cue}"])[0] - self.center, dim=0)
        clap = (F.normalize(embedded - self.center, dim=-1) @ self.targets[style]).cpu().tolist()
        return [combine(row, direction, speaker)
                for row, direction, speaker in zip(rows, clap, self.identity(audio, reference_path=reference_path), strict=True)]


class ChorusBoundaryASR(BoundaryASR):
    def transcribe(self, waves, *, allow_local_fallback=True):
        # The resampler can overshoot PCM limits near peaks. Match the clipping
        # of the live PCM output before invoking the strict Photon decoder.
        return super().transcribe([wave.clamp(-1, 1) for wave in waves], allow_local_fallback=False)


def _valley_tail_cap(pending, cursor, ordered_end_s, full_end):
    """Keep full final consonant/reverb decay, but trim any post-EOS extra speech burst after a quiet valley."""
    max_cap = min(full_end, int((ordered_end_s + 0.70) * SAMPLE_RATE))
    scan_start = max(cursor, int((ordered_end_s + 0.12) * SAMPLE_RATE))
    if max_cap <= scan_start + 1920:
        return max_cap
    rel_start = scan_start - cursor
    rel_end = min(len(pending), max_cap - cursor)
    tail = pending[rel_start:rel_end]
    frame = SAMPLE_RATE // 50  # 20ms
    n_frames = len(tail) // frame
    if n_frames < 5:
        return max_cap
    rms = np.sqrt(np.mean(tail[:n_frames * frame].reshape(n_frames, frame) ** 2, axis=1))
    quiet_run = 0
    valley_frame = None
    for idx, val in enumerate(rms):
        if val < 0.018:
            quiet_run += 1
            if quiet_run >= 5 and valley_frame is None:
                valley_frame = idx
        else:
            if valley_frame is not None and val > 0.055:
                # A new vocal burst started after a real >=100ms silence valley past the last target word.
                return scan_start + valley_frame * frame
            if valley_frame is None:
                quiet_run = 0
    return max_cap


class SmoothOrderedCommitter(OrderedSearchCommitter):
    """Gentle 25ms start fade, consonant-safe streaming, and valley-trimmed post-EOS silence."""

    def release(self, score, detail, final=False):
        self.check_cancel()
        count = score.get("ordered_words", 0)
        stop = self.cursor
        if count and count >= self.confirmed:
            if self.start is None:
                self.start = max(0, int((score["ordered_start_s"] - 0.06) * SAMPLE_RATE))
                self.report["start_verified"] = True
            self.confirmed = count
            self.report["ordered_target_words"] = count
            self.report["end_verified"] |= score["complete"]
            stop = int((score["ordered_end_s"] + 0.06) * SAMPLE_RATE)
        capped_tail = False
        if final and self.report["end_verified"]:
            full_end = self.cursor + len(self.pending)
            tail_cap = full_end
            if score.get("ordered_end_s") is not None:
                tail_cap = _valley_tail_cap(self.pending, self.cursor, score["ordered_end_s"], full_end)
            capped_tail = tail_cap < full_end
            stop = max(stop, tail_cap)
        elif final and not self.report["end_verified"] and stop < self.cursor + len(self.pending):
            capped_tail = True
        end = min(len(self.pending), max(0, stop - self.cursor))
        begin = max(0, (self.start or 0) - self.cursor)
        if end > begin:
            audio = self.pending[begin:end].copy()
            fade_n = int(0.025 * SAMPLE_RATE)
            if self.cursor + begin < self.start + fade_n:
                audio *= np.clip((np.arange(begin, end) + self.cursor - self.start) / fade_n, 0, 1)
            if capped_tail and len(audio) > 1:
                out_n = min(int(0.025 * SAMPLE_RATE), len(audio))
                audio[-out_n:] *= np.linspace(1.0, 0.0, out_n, dtype=np.float32)
            self.report["emitted_seconds"] += len(audio) / SAMPLE_RATE
            self.emit(audio, {**detail, "live_alignment": dict(self.report)})
        self.pending = self.pending[end:]
        self.cursor += end


class ChorusScorer(ASRSearchScorer):
    ordered_search = True

    @staticmethod
    def selection_key(row):
        # 1. Never prefer an incomplete premature EOS over a live branch.
        # 2. Prefer low-WER, non-stalled candidates.
        # 3. Among valid live candidates, rank PRIMARILY by voice/continuity reward
        #    (not raw word speed, which previously favored rushed, brighter wrong-timbre candidates).
        incomplete_term = (not row["complete"] and row["terminal"])
        incomplete_progress = -row["ordered_words"] if incomplete_term else 0
        bad_wer = row["prefix_wer"] > (0.28 if row.get("expressive") else 0.18)
        stalled = row["ordered_words"] == 0 and row["sec"] >= 2.2
        return (incomplete_term, bad_wer, stalled, incomplete_progress, -row["reward"], row["prefix_wer"], -row["ordered_words"])

    def __init__(self, quality, text, style, check, previous=None, first_anchor=None, session_anchor=None,
                 reference_path=None, pace="normal", target_cps=None, prev_cps=None):
        # The existing boundary reader uses the loopback Photon batch endpoint.
        super().__init__(None, check)
        self.reader = ChorusBoundaryASR(None)
        self.quality = quality
        self.style = style
        self.pace = pace
        self.target_cps = target_cps
        self.prev_cps = prev_cps
        self.reference_path = reference_path
        self.anchor = None
        self.first_anchor = None
        self.session_anchor = None
        self.prev_db = None
        self.prev_cent = None
        self.prev_f0 = None
        self.same_style = previous is None or previous.style == style
        self.anchor_weight = 0.
        if previous is not None:
            wave = torchaudio.functional.resample(torch.from_numpy(previous.audio), SAMPLE_RATE, 16000)
            self.anchor = quality.embedding(wave)
            self.anchor_weight = 0.40 if self.same_style else 0.15
            if self.same_style:
                w_np = wave.numpy()
                self.prev_db = _rms_db(w_np)
                self.prev_cent = _spectral_centroid(w_np)
                self.prev_f0 = _median_f0_hz(w_np)
        if first_anchor is not None:
            f_wave = torchaudio.functional.resample(torch.from_numpy(first_anchor.audio), SAMPLE_RATE, 16000)
            self.first_anchor = quality.embedding(f_wave)
        if session_anchor is not None:
            s_wave = torchaudio.functional.resample(torch.from_numpy(session_anchor.audio), SAMPLE_RATE, 16000)
            self.session_anchor = quality.embedding(s_wave)
            if self.prev_f0 is None and style in {"neutral", "warm"}:
                self.prev_f0 = _median_f0_hz(s_wave.numpy())
        self.suffixes = written_suffixes(text)

    def ordered_score(self, text, stable, samples, is_final):
        expressive = self.style not in CALM_STYLES or self.pace == "fast"
        result = aligned_progress(text, stable, is_final, expressive=expressive)
        result["expressive"] = expressive
        return result

    def score(self, waves, text, final):
        rows = super().score(waves, text, final)
        self.check_cancel()
        started = time.perf_counter()
        audio = [torchaudio.functional.resample(torch.from_numpy(wave[-15 * SAMPLE_RATE:]), SAMPLE_RATE, 16000)
                 if len(wave) else torch.zeros(1600) for wave in waves]
        self.rows = self.quality.score(
            audio, self.style, rows, self.anchor, self.anchor_weight,
            first_anchor=self.first_anchor, session_anchor=self.session_anchor,
            prev_db=self.prev_db, prev_cent=self.prev_cent, prev_f0=self.prev_f0,
            same_style=self.same_style, reference_path=self.reference_path,
            target_cps=self.target_cps, prev_cps=self.prev_cps,
        )
        elapsed = time.perf_counter() - started
        self.last_timing.update(quality_seconds=elapsed, total_seconds=self.last_timing["asr_seconds"] + elapsed)
        return self.rows


class Chorus:
    streams = SEARCH_STREAMS

    def __init__(self, engine, reference, reward_mode=None):
        self.reward_mode = reward_mode or os.getenv("ROBBY_CHORUS_REWARD", "speaker_wer")
        if self.reward_mode == "speaker_wer":
            self.quality = SpeakerQuality(reference)
            return
        if self.reward_mode != "style_speaker":
            raise ValueError(f"Unknown Chorus reward {self.reward_mode!r}")
        default = Path("/mnt/block-storage/humaneness/voiceclap-commercial")
        if not default.is_dir():
            default = Path(__file__).parent / "models/voiceclap-commercial"
        path = Path(os.getenv("ROBBY_CHORUS_MODEL", default))
        self.quality = VoiceQuality(path, reference, engine.device)

    def generate(self, engine, spec, piece, seconds, guidance, reference, audio, stopped, *, seed=777):
        def check():
            if stopped():
                raise ChorusCancelled()

        emitted = []

        def emit(wave, _):
            emitted.append(wave)
            if audio(wave):
                raise ChorusCancelled()

        previous = spec.get("speaker_anchor") if self.reward_mode == "speaker_wer" else None
        first_anchor = spec.get("first_anchor") if self.reward_mode == "speaker_wer" else None
        session_anchor = spec.get("session_anchor") if self.reward_mode == "speaker_wer" else None
        pace = getattr(piece, "pace", "normal")
        lang = spec.get("language", "de")
        target_cps = target_cps_for(lang, pace)
        prev_cps = spec.get("prev_cps")
        scorer = ChorusScorer(
            self.quality, spec["text"], piece.style, check, previous, first_anchor, session_anchor,
            reference_path=reference, pace=pace, target_cps=target_cps, prev_cps=prev_cps,
        )
        committer = SmoothOrderedCommitter(emit, spec["text"], check)
        report = None
        temp = CHORUS_CALM_TEMPERATURE if piece.style in CALM_STYLES and pace == "normal" and not piece.effect else CHORUS_TEMPERATURE

        # Stabilize the binary stop head inside Chorus to prevent random premature mid-sentence EOS.
        orig_frame = engine.fast.frame

        def stabilized_frame(local_input, n, nb, g, p, graph=False):
            return orig_frame(local_input, n, nb, g, {**p, "text_temperature": STOP_TEMPERATURE}, graph=graph)

        try:
            engine.fast.frame = stabilized_frame
            with codec_prefix(spec.get("codec_prefix")):
                _, report = ChunkSearch(engine, scorer).generate(
                    spec, n=SEARCH_STREAMS, beam_width=1, chunk_frames=BLOCK_FRAMES,
                    max_seconds=seconds + 8.0, guidance=guidance, temperature=temp, seed=seed,
                    reference_path=reference, on_commit=committer.feed, check_cancel=check,
                    semantic_graph=True, codec_graph=True,
                )
            committer.finish(report["final_search_score"])
        except UnverifiedSpeechError:
            LOG.info("Chorus could not verify a candidate boundary")
        except torch.cuda.OutOfMemoryError:
            LOG.warning("Chorus exceeded the available GPU memory")
            engine.fast.clear_graphs()
            torch.cuda.empty_cache()
        except RuntimeError as error:
            if "Search generated no audio" not in str(error):
                raise
        finally:
            engine.fast.frame = orig_frame
        if report is not None and emitted:
            frame_samples = SAMPLE_RATE * 80 // 1000
            start = math.ceil((committer.start or 0) / frame_samples)
            end = committer.cursor // frame_samples
            report["anchor_codes"] = engine.last_codes[0][max(start, end - 25):end]
            report["emitted_codes"] = engine.last_codes[0][:end].clone() if end > 0 else None
            report["anchor_audio"] = np.concatenate(emitted)[-ANCHOR_SAMPLES:]
            report["join_ranked"] = any("join_similarity" in row for item in report["timeline"] for row in item["scores"])
            final_cps = _measured_cps((report.get("final_search_score") or {}).get("timestamps"))
            if final_cps is not None:
                report["measured_cps"] = final_cps
        if committer.report["end_verified"] and report is not None:
            return "", report
        # Preserve a confirmed opening if ASR loses the tail. Only the exact
        # unreleased suffix is eligible for the regular low-latency decoder.
        confirmed = committer.confirmed if committer.report["emitted_seconds"] else 0
        remaining = committer.suffixes[confirmed] if confirmed else spec["text"]
        return remaining, report
