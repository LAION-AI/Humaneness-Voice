"""Select 1,000 maximally diverse, highest-DNSMOS reference voices from 6k-diverse-reference-voices
and normalize them to -17 LUFS / -1 dBTP, 48 kHz mono (6.0-14.6 s)."""
import json
import subprocess
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile as sf

OUT = Path("/mnt/block-storage/humaneness/gp-dpo-pilot")
RAW = OUT / "hf_raw"
MP3_DIR = OUT / "tmp_mp3"
WAV_DIR = OUT / "voices"
MP3_DIR.mkdir(parents=True, exist_ok=True)
WAV_DIR.mkdir(parents=True, exist_ok=True)

# 1. Scan all 12 tar shards for JSON metadata
records = []
for shard in sorted(RAW.glob("voices-*.tar")):
    with tarfile.open(shard) as tf:
        for m in tf.getmembers():
            if not m.name.endswith(".json"):
                continue
            rec = json.loads(tf.extractfile(m).read().decode("utf-8"))
            cid = rec["cid"]
            best_v = rec.get("best_version") or "orig"
            dns = rec.get("dnsmos", {})
            score = float(dns.get(best_v, dns.get("orig", 0.0)))
            lang = (rec.get("language") or "").strip().lower()
            gender = (rec.get("gender") or "unknown").strip().lower()
            src = (rec.get("source") or "other").strip().lower()
            records.append({
                "cid": cid,
                "shard": shard.name,
                "best_version": best_v,
                "dnsmos": score,
                "language": lang,
                "gender": gender,
                "source": src,
            })

print(f"Scanned {len(records)} voices across 12 shards.", flush=True)
records.sort(key=lambda r: -r["dnsmos"])

# Stratified selection: ~320 German (all cleanest DE), ~530 English (balanced M/F across sources), ~150 other/null (for ES/FR/NL/DE/EN)
de_pool = [r for r in records if "german" in r["language"] or r["source"] == "mediathek"]
en_f_pool = [r for r in records if "english" in r["language"] and "female" in r["gender"] and r not in de_pool]
en_m_pool = [r for r in records if "english" in r["language"] and "male" in r["gender"] and "female" not in r["gender"] and r not in de_pool]
other_pool = [r for r in records if r not in de_pool and r not in en_f_pool and r not in en_m_pool]

print(f"Pools: DE={len(de_pool)} EN_F={len(en_f_pool)} EN_M={len(en_m_pool)} OTHER={len(other_pool)}", flush=True)

# Over-select slightly (1,250) so after duration filtering (5.3s-14.8s) we get a clean 1,000!
chosen_candidates = []
seen = set()
def take(pool, n, target_lang=None):
    c = 0
    for r in pool:
        if r["cid"] in seen:
            continue
        seen.add(r["cid"])
        item = dict(r)
        if target_lang:
            item["assign_lang"] = target_lang
        chosen_candidates.append(item)
        c += 1
        if c >= n:
            break

take(de_pool, 390, "de")
take(en_f_pool, 330, "en")
take(en_m_pool, 330, "en")
# Spread other_pool across es/fr/nl/en/de
langs_cycle = ["es", "fr", "nl", "de", "en"]
for idx, r in enumerate(other_pool):
    if len(chosen_candidates) >= 1280:
        break
    if r["cid"] in seen:
        continue
    seen.add(r["cid"])
    item = dict(r)
    item["assign_lang"] = langs_cycle[idx % len(langs_cycle)]
    chosen_candidates.append(item)

# Group by shard and extract selected mp3s
by_shard = {}
for item in chosen_candidates:
    by_shard.setdefault(item["shard"], []).append(item)

extracted = []
for shard_name, items in sorted(by_shard.items()):
    want = {f"{it['cid']}.{it['best_version']}.mp3": it for it in items}
    with tarfile.open(RAW / shard_name) as tf:
        for m in tf.getmembers():
            if m.name in want:
                it = want[m.name]
                mp3_path = MP3_DIR / m.name
                if not mp3_path.exists():
                    mp3_path.write_bytes(tf.extractfile(m).read())
                it["mp3"] = str(mp3_path)
                extracted.append(it)

print(f"Extracted {len(extracted)} mp3s. Normalizing to -17 LUFS 48kHz mono...", flush=True)

def norm_one(it):
    wav_path = WAV_DIR / f"{it['cid']}.wav"
    if not wav_path.exists():
        # Trim to max 14.5s and loudness-normalize
        cmd = [
            "ffmpeg", "-y", "-v", "error", "-i", it["mp3"],
            "-t", "14.5",
            "-af", "loudnorm=I=-17:TP=-1.0:LRA=7",
            "-ar", "48000", "-ac", "1", str(wav_path),
        ]
        r = subprocess.run(cmd)
        if r.returncode != 0 or not wav_path.exists():
            return None
    try:
        info = sf.info(wav_path)
        dur = float(info.duration)
    except Exception:
        wav_path.unlink(missing_ok=True)
        return None
    if dur < 5.3:
        wav_path.unlink(missing_ok=True)
        return None
    out = dict(it)
    out["wav"] = str(wav_path)
    out["duration_s"] = round(dur, 3)
    out.pop("mp3", None)
    return out

valid = []
with ThreadPoolExecutor(max_workers=20) as ex:
    for res in ex.map(norm_one, extracted):
        if res is not None:
            valid.append(res)

# Keep exact 1,000 balanced voices
valid.sort(key=lambda r: -r["dnsmos"])
de_v = [r for r in valid if r["assign_lang"] == "de"][:300]
en_f_v = [r for r in valid if r["assign_lang"] == "en" and "female" in r["gender"]][:275]
en_m_v = [r for r in valid if r["assign_lang"] == "en" and "male" in r["gender"] and "female" not in r["gender"]][:275]
used = {r["cid"] for r in de_v + en_f_v + en_m_v}
rest_v = [r for r in valid if r["cid"] not in used][:150]
final = de_v + en_f_v + en_m_v + rest_v
if len(final) < 1000:
    used = {r["cid"] for r in final}
    final += [r for r in valid if r["cid"] not in used][:1000 - len(final)]

# Clean up unused wavs & tmp_mp3
keep_cids = {r["cid"] for r in final}
for p in WAV_DIR.glob("*.wav"):
    if p.stem not in keep_cids:
        p.unlink()
for p in MP3_DIR.glob("*.mp3"):
    p.unlink()
MP3_DIR.rmdir()

(OUT / "selected_1k_voices.json").write_text(json.dumps(final, indent=2))
from collections import Counter
print(f"FINAL SELECTED: {len(final)} voices")
print("  by assign_lang:", Counter(r["assign_lang"] for r in final))
print("  by source:     ", Counter(r["source"] for r in final))
print("  by gender:     ", Counter(r["gender"] for r in final).most_common(5))
print("  dur min/med/max:", round(min(r["duration_s"] for r in final), 2),
      round(sorted(r["duration_s"] for r in final)[len(final)//2], 2),
      round(max(r["duration_s"] for r in final), 2))
print("  mean DNSMOS:   ", round(sum(r["dnsmos"] for r in final)/len(final), 3))
