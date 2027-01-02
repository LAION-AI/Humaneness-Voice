"""Context-aware, bias-free bounded speaker memory (K_max=8) & BUD-E wiki keyword memory.

Implements the architecture from voice_agent_speaker_enrollment_proposal.pdf:
- Per-client-IP persistent storage (SQLite) across sessions and server restarts
- Bounded Core-Set Memory (K_max=8 prototypes, slots #0-#1 pinned, max 2 new/day)
- Count-invariant hybrid scoring: reliability-weighted L2 centroid (70%) + 1/K-normalized LSE (30%)
  + variance-aware centroid radius tightening + Bayes gallery prior shift
- 4-Tier Epistemic Trust Ladder (Tier 0 Guest -> Tier 1 Soft Hypothesis -> Tier 2 Self-Declared -> Tier 3 Verified)
- Hard Anti-Hijack & Same-Name Collision Write-Guard (acoustic evidence strictly overrides verbal claims)
- BUD-E-inspired keyword-triggered semantic wiki articles (1st-order triggerWords + 2nd-order relatedConcepts)
- Transparent enrollment & memory activity log for live inspection in the Web UI
"""
import json
import math
import os
import re
import secrets
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from speaker_augment import generate_augmented_embeddings

K_MAX = 8
PINNED_SLOTS = 2
MAX_PROTOS_PER_DAY = 2
NON_REDUNDANCY_COS = 0.92
PINNED_ANCHOR_MIN_SIM = 0.65

# Calibrated for WeSpeaker 256-d L2-normalized embeddings (same-speaker ~0.70-0.82, cross-speaker ~0.05-0.52)
R1_BASE_RADIUS = 0.44      # Cosine distance radius at K=1 (corresponds to cos >= 0.56)
RADIUS_LAMBDA = 0.022      # Variance-aware tightening: r_cen(K) = r_1 - lambda * log(K_eff)
LSE_BETA = 8.0
PLATT_A = 14.0
PLATT_B = 0.35

ACCEPT_PROB = 0.72
UNKNOWN_PROB = 0.25
ANTI_HIJACK_MIN_PROB = 0.25
ANTI_HIJACK_MIN_COS = 0.42
AUTO_GROW_MIN_PROB = 0.95
AUTO_GROW_MIN_MARGIN = 0.25
AUTO_GROW_MIN_DUR_S = 3.0
TIER2_MIN_DUR_S = 1.4

GUEST_TTL_SECONDS = 24 * 3600
MAX_EVENTS = 80


def _default_db_path() -> Path:
    env = os.getenv("ROBBY_MEMORY_DB")
    if env:
        return Path(env)
    block = Path("/mnt/block-storage/humaneness/robby-memory")
    if block.parent.is_dir():
        block.mkdir(parents=True, exist_ok=True)
        return block / "speaker_memory.sqlite3"
    local = Path(__file__).resolve().parent / "run/memory"
    local.mkdir(parents=True, exist_ok=True)
    return local / "speaker_memory.sqlite3"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _today_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _l2_norm(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    return arr / max(norm, 1e-8)


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(x, 40.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -40.0))
    return z / (1.0 + z)


def _bayes_prior_shift(prob: float, n_speakers: int) -> float:
    """Adjust single-speaker match probability gently for gallery size N."""
    if n_speakers <= 1:
        return float(np.clip(prob, 0.0, 1.0))
    p = float(np.clip(prob, 1e-5, 1.0 - 1e-5))
    # Log-odds penalty proportional to log(1 + 0.15 * (N - 1)) prevents gallery false-accept inflation
    logit = math.log(p / (1.0 - p)) - math.log(1.0 + 0.15 * (n_speakers - 1))
    return float(_sigmoid(logit))


SELF_CLAIM_RE = re.compile(
    r"\b(?:ich\s+bin|ich\s+heiße|ich\s+heisse|mein\s+name\s+ist|hier\s+ist|i\s+am|i'm|my\s+name\s+is)\s+(?:der\s+|die\s+)?([A-ZÄÖÜa-zäöüß]{2,28})\b",
    re.I,
)


def _norm_tokens(text: str) -> set[str]:
    return {tok for tok in re.findall(r"[^\W_]+", (text or "").casefold()) if len(tok) >= 2}


_GUEST_ID_RE = re.compile(r"\bGUEST_\d+\b", re.I)
RECALL_QUERY_RE = re.compile(
    r"\b(?:was\s+wei(?:ß|ss)t\s+du|woran\s+erinnerst|erinnerst\s+du\s+dich|kennst\s+du\s+mich|"
    r"wer\s+bin\s+ich|wie\s+hei(?:ß|ss)e\s+ich|wie\s+hei(?:ß|ss)t\s+mein\w*|"
    r"was\s+hab(?:e)?\s+ich\s+(?:dir\s+)?(?:erzählt|gesagt)|was\s+hatten\s+wir|"
    r"letztes\s+mal|über\s+mich|dein\s+gedächtnis|merk(?:e)?\s+dir|"
    r"what\s+do\s+you\s+know\s+about\s+me|do\s+you\s+remember|who\s+am\s+i|last\s+time)\b",
    re.I,
)
_MEMORY_STOPWORDS = frozenset({
    "aber", "alle", "alles", "also", "auch", "beim", "bist", "bitte", "dabei", "dafür", "damit",
    "dann", "dass", "dein", "deine", "deinen", "deiner", "denn", "diese", "diesem", "diesen",
    "dieser", "dieses", "doch", "dort", "durch", "eigentlich", "eine", "einem", "einen", "einer",
    "eines", "einfach", "etwas", "euch", "euer", "ganz", "genau", "gerade", "gern", "gerne",
    "gibt", "ging", "gute", "guten", "habe", "haben", "habt", "halt", "hast", "hatte", "hatten",
    "heute", "hier", "ihre", "ihrem", "ihren", "ihrer", "immer", "irgendwie", "jetzt", "kann",
    "kannst", "kein", "keine", "keinen", "klar", "komme", "kommt", "können", "könnte", "kurz",
    "lange", "lass", "mach", "machen", "macht", "mehr", "mein", "meine", "meinem", "meinen",
    "meiner", "mich", "mir", "muss", "musst", "nach", "nein", "nicht", "noch", "oder", "ohne",
    "richtig", "robby", "robbie", "robbi", "sagen", "sagt", "schon", "sehr", "sein", "seine",
    "seinem", "seinen", "seiner", "seit", "selbst", "sich", "sind", "sofort", "soll", "sollte",
    "sonst", "über", "unter", "viel", "viele", "vielleicht", "wann", "ware", "waren", "warum",
    "weiß", "weiss", "weiter", "welche", "welcher", "welches", "wenn", "werde", "werden", "wieder",
    "wieso", "will", "willst", "wird", "wirklich", "wirst", "woher", "wohin", "wollen", "wurde",
    "würde", "about", "after", "again", "could", "from", "have", "here", "just", "know", "like",
    "more", "much", "only", "really", "some", "that", "their", "them", "then", "there", "these",
    "they", "this", "very", "want", "what", "when", "where", "which", "with", "would", "your",
})


def _sanitize_guest_refs(text: str, speaker_name: str | None = None) -> str:
    clean = " ".join((text or "").split())
    if not clean:
        return ""
    replacement = speaker_name.strip() if (speaker_name and not _GUEST_ID_RE.search(speaker_name)) else "der Nutzer"
    return _GUEST_ID_RE.sub(replacement, clean)


def _kw_matches_text(kw: str, tokens: set[str], text_lower: str) -> bool:
    if not kw:
        return False
    if kw in tokens:
        return True
    if len(kw) >= 4:
        if kw in text_lower:
            return True
        # Bidirectional stem/inflection match for German compounds/plurals (e.g. "kaninchens" <-> "kaninchen", "hunde" <-> "hund")
        for tok in tokens:
            if len(tok) >= 4 and (tok in kw or kw in tok):
                return True
    return False


def client_namespace(headers, client_host: str | None = None, explicit_key: str | None = None) -> str:
    """Derive a stable, sanitized persistence namespace per client IP (or explicit test key)."""
    key = explicit_key or (headers.get("x-robby-memory-key") if headers is not None else None)
    if key and isinstance(key, str):
        clean = re.sub(r"[^a-zA-Z0-9._-]", "_", key.strip())[:64]
        if clean:
            return f"ns_{clean}"
    raw_ip = None
    if headers is not None:
        raw_ip = (
            headers.get("cf-connecting-ip")
            or headers.get("x-real-ip")
            or (headers.get("x-forwarded-for", "").split(",")[0].strip() or None)
        )
    ip = (raw_ip or client_host or "local").strip()
    clean_ip = re.sub(r"[^a-zA-Z0-9._-]", "_", ip)[:64] or "local"
    return f"ip_{clean_ip}"


class SpeakerMemoryStore:
    """Persistent bounded speaker memory + BUD-E keyword wiki store, isolated per namespace."""

    def __init__(self, db_path: Path | str | None = None):
        self.db_path = Path(db_path) if db_path is not None else _default_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        # Ephemeral Tier-0 / Tier-1 guest clusters (RAM only, 24h TTL) keyed by namespace -> guest_id -> dict
        self._guests: dict[str, dict[str, dict]] = {}
        self._guest_seq: dict[str, int] = {}
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        with self.lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS speakers (
                    namespace TEXT NOT NULL,
                    speaker_id TEXT NOT NULL,
                    display_name TEXT NOT NULL,
                    epistemic_tier INTEGER NOT NULL DEFAULT 2,
                    gender TEXT NOT NULL DEFAULT 'unknown',
                    voice_summary TEXT NOT NULL DEFAULT '',
                    centroid_json TEXT NOT NULL,
                    prototypes_json TEXT NOT NULL,
                    augmented_prototypes_json TEXT NOT NULL DEFAULT '[]',
                    turn_count INTEGER NOT NULL DEFAULT 1,
                    temp_override_until REAL DEFAULT NULL,
                    created_at TEXT NOT NULL,
                    last_seen_at TEXT NOT NULL,
                    PRIMARY KEY (namespace, speaker_id)
                );
                CREATE TABLE IF NOT EXISTS memory_articles (
                    namespace TEXT NOT NULL,
                    article_id TEXT NOT NULL,
                    speaker_id TEXT DEFAULT NULL,
                    speaker_name TEXT DEFAULT NULL,
                    title TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    trigger_words_json TEXT NOT NULL,
                    related_concepts_json TEXT NOT NULL,
                    hit_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (namespace, article_id)
                );
                CREATE TABLE IF NOT EXISTS enrollment_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    namespace TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    action TEXT NOT NULL,
                    speaker_id TEXT DEFAULT NULL,
                    display_name TEXT DEFAULT NULL,
                    tier INTEGER DEFAULT NULL,
                    reason TEXT NOT NULL,
                    quote TEXT DEFAULT '',
                    confidence REAL DEFAULT NULL,
                    details_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS idx_events_ns ON enrollment_events(namespace, id DESC);
                """
            )
            cols = {row["name"] for row in conn.execute("PRAGMA table_info(speakers)").fetchall()}
            if "augmented_prototypes_json" not in cols:
                conn.execute("ALTER TABLE speakers ADD COLUMN augmented_prototypes_json TEXT NOT NULL DEFAULT '[]'")

    def _prune_guests(self, namespace: str):
        now = time.time()
        bucket = self._guests.get(namespace)
        if not bucket:
            return
        expired = [gid for gid, g in bucket.items() if now - g["last_seen_ts"] > GUEST_TTL_SECONDS]
        for gid in expired:
            bucket.pop(gid, None)

    def _compute_centroid(self, prototypes: list[dict]) -> np.ndarray:
        weights = np.array([max(0.1, float(p.get("reliability", 0.7))) for p in prototypes], dtype=np.float32)
        vecs = np.stack([_l2_norm(np.asarray(p["embedding"], dtype=np.float32)) for p in prototypes], axis=0)
        weighted = np.sum(vecs * weights[:, None], axis=0)
        return _l2_norm(weighted)

    def _load_speakers(self, namespace: str) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM speakers WHERE namespace = ? ORDER BY created_at ASC",
                (namespace,),
            ).fetchall()
        out = []
        for row in rows:
            protos = json.loads(row["prototypes_json"])
            aug_raw = row["augmented_prototypes_json"] if "augmented_prototypes_json" in row.keys() else "[]"
            aug_protos = json.loads(aug_raw or "[]")
            centroid = np.asarray(json.loads(row["centroid_json"]), dtype=np.float32)
            aug_centroid = self._compute_centroid(aug_protos) if aug_protos else None
            out.append({
                "speaker_id": row["speaker_id"],
                "display_name": row["display_name"],
                "epistemic_tier": int(row["epistemic_tier"]),
                "gender": row["gender"],
                "voice_summary": row["voice_summary"],
                "centroid": _l2_norm(centroid),
                "prototypes": protos,
                "augmented_prototypes": aug_protos,
                "aug_centroid": aug_centroid,
                "turn_count": int(row["turn_count"]),
                "temp_override_until": row["temp_override_until"],
                "created_at": row["created_at"],
                "last_seen_at": row["last_seen_at"],
            })
        return out

    def _save_speaker(self, namespace: str, spk: dict):
        centroid = self._compute_centroid(spk["prototypes"])
        spk["centroid"] = centroid
        aug_protos = spk.get("augmented_prototypes") or []
        spk["aug_centroid"] = self._compute_centroid(aug_protos) if aug_protos else None
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO speakers (
                    namespace, speaker_id, display_name, epistemic_tier, gender, voice_summary,
                    centroid_json, prototypes_json, augmented_prototypes_json, turn_count, temp_override_until, created_at, last_seen_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(namespace, speaker_id) DO UPDATE SET
                    display_name=excluded.display_name,
                    epistemic_tier=excluded.epistemic_tier,
                    gender=excluded.gender,
                    voice_summary=excluded.voice_summary,
                    centroid_json=excluded.centroid_json,
                    prototypes_json=excluded.prototypes_json,
                    augmented_prototypes_json=excluded.augmented_prototypes_json,
                    turn_count=excluded.turn_count,
                    temp_override_until=excluded.temp_override_until,
                    last_seen_at=excluded.last_seen_at
                """,
                (
                    namespace,
                    spk["speaker_id"],
                    spk["display_name"],
                    int(spk["epistemic_tier"]),
                    spk["gender"],
                    spk["voice_summary"],
                    json.dumps(centroid.tolist()),
                    json.dumps(spk["prototypes"]),
                    json.dumps(aug_protos),
                    int(spk["turn_count"]),
                    spk.get("temp_override_until"),
                    spk["created_at"],
                    spk["last_seen_at"],
                ),
            )

    def _log_event(
        self,
        namespace: str,
        action: str,
        reason: str,
        *,
        speaker_id: str | None = None,
        display_name: str | None = None,
        tier: int | None = None,
        quote: str = "",
        confidence: float | None = None,
        details: dict | None = None,
    ):
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO enrollment_events (
                    namespace, created_at, action, speaker_id, display_name, tier, reason, quote, confidence, details_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    namespace,
                    _now_iso(),
                    action,
                    speaker_id,
                    display_name,
                    tier,
                    reason,
                    (quote or "")[:240],
                    None if confidence is None else round(float(confidence), 3),
                    json.dumps(details or {}, ensure_ascii=False),
                ),
            )
            conn.execute(
                """
                DELETE FROM enrollment_events WHERE namespace = ? AND id NOT IN (
                    SELECT id FROM enrollment_events WHERE namespace = ? ORDER BY id DESC LIMIT ?
                )
                """,
                (namespace, namespace, MAX_EVENTS),
            )

    def score_against_speaker(self, q_emb: np.ndarray, spk: dict, acoustic: dict, n_speakers: int) -> dict:
        """Count-invariant hybrid scoring (Rule 4 & Rule 5 of Proposal)."""
        q = _l2_norm(q_emb)
        protos = spk["prototypes"]
        k_s = max(1, len(protos))
        weights = np.array([max(0.1, float(p.get("reliability", 0.7))) for p in protos], dtype=np.float32)
        k_eff = float((weights.sum() ** 2) / max(float((weights ** 2).sum()), 1e-8))

        # Quality-adaptive query adjustment: short queries require tighter evidence;
        # only penalize background noise if this speaker has no atmos-augmented prototypes yet.
        q_dur = float(acoustic.get("duration_s", 3.0))
        q_noise = float(acoustic.get("noise_severity_z", 0.0))
        aug_protos = spk.get("augmented_prototypes") or []
        q_pen = 0.0
        if q_dur < 2.2:
            q_pen += 0.04 * (2.2 - q_dur)
        if not aug_protos and q_noise > 0.6:
            q_pen += min(0.05, 0.025 * (q_noise - 0.6))

        # Rule 5: Variance-aware centroid radius tightening (larger K -> sharper, never greedier!)
        r_cen = max(0.32, R1_BASE_RADIUS - RADIUS_LAMBDA * math.log(max(1.0, k_eff)) - q_pen)
        cos_cen = float(np.dot(q, spk["centroid"]))
        m_cen = r_cen - (1.0 - cos_cen)

        # Rule 4: 1/K_s-normalized Log-Sum-Exp margin pooling (eliminates lottery-ticket bias!)
        proto_margins = []
        max_proto_cos = -1.0
        for p in protos:
            u = _l2_norm(np.asarray(p["embedding"], dtype=np.float32))
            c = float(np.dot(q, u))
            max_proto_cos = max(max_proto_cos, c)
            p_rad = max(0.34, R1_BASE_RADIUS - q_pen)
            proto_margins.append(p_rad - (1.0 - c))
        arr = np.asarray(proto_margins, dtype=np.float64)
        shift = float(np.max(LSE_BETA * arr))
        m_lse = (shift + math.log(float(np.mean(np.exp(LSE_BETA * arr - shift))))) / LSE_BETA

        hybrid_clean = 0.70 * m_cen + 0.30 * m_lse
        hybrid = hybrid_clean
        cos_aug_best = None
        if aug_protos:
            aug_vecs = [_l2_norm(np.asarray(p["embedding"], dtype=np.float32)) for p in aug_protos]
            aug_cos_list = [float(np.dot(q, u)) for u in aug_vecs]
            cos_aug_best = max(aug_cos_list)
            # Top-2 noise-regime pooling (fixed K_aug per speaker -> zero count bias).
            # Different atmos regimes (babble vs traffic vs rain) shift embeddings in
            # distinct directions, so averaging all 6 regimes dilutes the matching one.
            # Requiring clean centroid >= 0.38 keeps impostors out while unlocking noisy matches.
            if cos_cen >= 0.38:
                top_k = sorted(aug_cos_list, reverse=True)[: min(2, len(aug_cos_list))]
                top2_cos = float(sum(top_k) / len(top_k))
                r_aug = max(0.38, R1_BASE_RADIUS + 0.06 - q_pen)
                m_aug = r_aug - (1.0 - top2_cos)
                if q_noise > 0.35 or m_aug > hybrid_clean + 0.03:
                    hybrid = max(hybrid_clean, m_aug)

        p_raw = _sigmoid(PLATT_A * hybrid + PLATT_B)
        p_final = _bayes_prior_shift(p_raw, n_speakers)
        return {
            "speaker_id": spk["speaker_id"],
            "display_name": spk["display_name"],
            "epistemic_tier": spk["epistemic_tier"],
            "gender": spk["gender"],
            "cos_centroid": round(cos_cen, 3),
            "cos_max_proto": round(max_proto_cos, 3),
            "cos_aug_max": None if cos_aug_best is None else round(cos_aug_best, 3),
            "m_cen": round(m_cen, 4),
            "m_lse": round(m_lse, 4),
            "hybrid_score": round(hybrid, 4),
            "p_final": round(p_final, 3),
            "k_protos": k_s,
            "k_aug": len(aug_protos),
        }

    def identify(self, namespace: str, embedding: np.ndarray, acoustic: dict, *, waveform: np.ndarray | None = None, speaker_model=None) -> dict:
        """Fast synchronous identification (<1 ms): ACCEPTED / UNCERTAIN / UNKNOWN (+ Tier-0 guest clustering)."""
        q = _l2_norm(embedding)
        with self.lock:
            self._prune_guests(namespace)
            speakers = self._load_speakers(namespace)
            n_spk = len(speakers)
            scored = [self.score_against_speaker(q, spk, acoustic, n_spk) for spk in speakers]
            scored.sort(key=lambda row: -row["p_final"])

            top = scored[0] if scored else None
            second = scored[1] if len(scored) > 1 else None
            margin = round((top["p_final"] - second["p_final"]), 3) if (top and second) else (top["p_final"] if top else 0.0)

            # Determine 3-way status
            if top and top["p_final"] >= ACCEPT_PROB and (second is None or margin >= 0.12):
                spk = next(s for s in speakers if s["speaker_id"] == top["speaker_id"])
                spk["turn_count"] += 1
                spk["last_seen_at"] = _now_iso()
                # Tier 2 -> Tier 3 automatic promotion on consistent multi-turn acoustic match
                promoted = False
                if spk["epistemic_tier"] == 2 and spk["turn_count"] >= 2 and top["p_final"] >= 0.85:
                    spk["epistemic_tier"] = 3
                    promoted = True
                    self._log_event(
                        namespace,
                        "PROMOTED_TIER3",
                        f"Konsistente akustische Wiedererkennung über {spk['turn_count']} Turns (p={top['p_final']:.2f}).",
                        speaker_id=spk["speaker_id"],
                        display_name=spk["display_name"],
                        tier=3,
                        confidence=top["p_final"],
                    )
                # Automatic one-time Atmos augmentation backfill for legacy profiles that have 0 augmented embeddings
                aug_backfilled = False
                if (not spk.get("augmented_prototypes") and waveform is not None and speaker_model is not None
                        and float(acoustic.get("duration_s", 0.0)) >= 1.8 and float(acoustic.get("noise_severity_z", 0.0)) <= 0.6):
                    aug_list = generate_augmented_embeddings(speaker_model, waveform)
                    if aug_list:
                        spk["augmented_prototypes"] = aug_list
                        aug_backfilled = True
                        self._log_event(
                            namespace,
                            "ATMOS_AUGMENTED",
                            f"{len(aug_list)} Hintergrundgeräusch-Embeddings (Verkehr, Stimmengewirr, Büro, Regen) automatisch ergänzt.",
                            speaker_id=spk["speaker_id"],
                            display_name=spk["display_name"],
                            tier=spk["epistemic_tier"],
                        )
                # Rule 2 & 3: Strict 5-Gate Auto-Growth
                grew_reason = self._maybe_auto_grow(namespace, spk, q, acoustic, top, margin, second is None)
                self._save_speaker(namespace, spk)
                return {
                    "status": "ACCEPTED",
                    "cluster_id": spk["speaker_id"],
                    "speaker_id": spk["speaker_id"],
                    "display_name": spk["display_name"],
                    "epistemic_tier": spk["epistemic_tier"],
                    "confidence": top["p_final"],
                    "cos_centroid": top["cos_centroid"],
                    "margin": margin,
                    "turns_in_session": spk["turn_count"],
                    "acoustic": acoustic,
                    "promoted": promoted,
                    "auto_grew": grew_reason or ("atmos_backfilled" if aug_backfilled else None),
                    "candidates": scored[:3],
                }

            # Otherwise cluster into ephemeral Tier-0 guest (or match existing guest in RAM)
            guest = self._match_or_create_guest(namespace, q, acoustic, waveform=waveform)

            # Check if gender matches an enrolled speaker when uncertain (for natural "Hey Christoph, bist du das?")
            gender = acoustic.get("gender", "unknown")
            gender_hint_candidates = [
                row for row in scored
                if row["gender"] == gender and gender != "unknown"
            ]

            if top and top["p_final"] > UNKNOWN_PROB:
                return {
                    "status": "UNCERTAIN",
                    "cluster_id": guest["guest_id"],
                    "speaker_id": None,
                    "display_name": guest["guest_id"],
                    "epistemic_tier": guest["epistemic_tier"],
                    "name_hint": guest.get("name_hint"),
                    "collision_with": guest.get("collision_with"),
                    "confidence": top["p_final"],
                    "top_candidate": top["display_name"],
                    "top_candidate_id": top["speaker_id"],
                    "top_candidate_gender": top["gender"],
                    "turns_in_session": guest["turns"],
                    "acoustic": acoustic,
                    "candidates": scored[:3],
                    "gender_matches": [r["display_name"] for r in gender_hint_candidates[:2]],
                }

            return {
                "status": "UNKNOWN",
                "cluster_id": guest["guest_id"],
                "speaker_id": None,
                "display_name": guest["guest_id"],
                "epistemic_tier": guest["epistemic_tier"],
                "name_hint": guest.get("name_hint"),
                "collision_with": guest.get("collision_with"),
                "confidence": top["p_final"] if top else 0.0,
                "top_candidate": top["display_name"] if top else None,
                "top_candidate_gender": top["gender"] if top else None,
                "turns_in_session": guest["turns"],
                "acoustic": acoustic,
                "candidates": scored[:3],
                "gender_matches": [r["display_name"] for r in gender_hint_candidates[:2]],
            }

    def _match_or_create_guest(self, namespace: str, q: np.ndarray, acoustic: dict, *, waveform: np.ndarray | None = None) -> dict:
        bucket = self._guests.setdefault(namespace, {})
        now_ts = time.time()
        dur_s = float(acoustic.get("duration_s", 0.0))
        noise_z = float(acoustic.get("noise_severity_z", 0.0))
        cur_gender = acoustic.get("gender", "unknown")

        best_gid = None
        best_cos = -1.0
        for gid, g in bucket.items():
            c = float(np.dot(q, g["centroid"]))
            if c > best_cos:
                best_cos = c
                best_gid = gid

        wav_clip = np.asarray(waveform[: 8 * 16000], dtype=np.float32).copy() if waveform is not None and len(waveform) >= 16000 else None
        # Gender-aware merge threshold: 0.50 when gender is compatible, 0.58 if explicitly opposing.
        merge_thresh = 0.50
        if best_gid is not None:
            g_gender = bucket[best_gid].get("gender", "unknown")
            if cur_gender in ("male", "female") and g_gender in ("male", "female") and cur_gender != g_gender:
                merge_thresh = 0.58
        # Short/noisy fragments should attach loosely to existing guests instead of spawning GUEST_06..GUEST_20 spam!
        is_noisy_fragment = (dur_s > 0.0 and dur_s < 1.1) or (dur_s > 0.0 and dur_s < 1.8 and noise_z > 0.75)
        if best_gid is not None and (best_cos >= merge_thresh or (is_noisy_fragment and best_cos >= 0.38)):
            g = bucket[best_gid]
            g["turns"] += 1
            g["last_seen_ts"] = now_ts
            g["last_seen_at"] = _now_iso()
            if cur_gender in ("male", "female") and not is_noisy_fragment:
                g["gender"] = cur_gender
            if dur_s >= 1.4 and noise_z <= 0.75 and len(g["samples"]) < 4:
                g["samples"].append({
                    "embedding": q.tolist(),
                    "dur_s": dur_s,
                    "quality_z": acoustic.get("quality_overall_z", 0.0),
                    "noise_z": noise_z,
                    "reliability": acoustic.get("reliability", 0.6),
                    "voice_caption": acoustic.get("voice_caption", ""),
                    "waveform": wav_clip,
                })
                g["centroid"] = self._compute_centroid(g["samples"])
            return g

        # If this is a short/noisy fragment and we already have guests/speakers, return an ephemeral non-stored guest
        # without polluting the RAM guest gallery or event log!
        if is_noisy_fragment and (bucket or self._load_speakers(namespace)):
            return {
                "guest_id": "FRAGMENT",
                "epistemic_tier": 0,
                "name_hint": None,
                "collision_with": None,
                "gender": cur_gender,
                "voice_caption": acoustic.get("voice_caption", ""),
                "turns": 1,
                "centroid": q,
                "samples": [],
                "created_at": _now_iso(),
                "last_seen_at": _now_iso(),
                "last_seen_ts": now_ts,
                "ephemeral_fragment": True,
            }

        # Cap RAM guest gallery at 8 entries (evicting oldest 1-turn guests first)
        if len(bucket) >= 8:
            evict_id = min(bucket.keys(), key=lambda gid: (bucket[gid]["turns"], bucket[gid]["last_seen_ts"]))
            bucket.pop(evict_id, None)

        seq = self._guest_seq.get(namespace, 0) + 1
        self._guest_seq[namespace] = seq
        gid = f"GUEST_{seq:02d}"
        sample = {
            "embedding": q.tolist(),
            "dur_s": dur_s,
            "quality_z": acoustic.get("quality_overall_z", 0.0),
            "noise_z": noise_z,
            "reliability": acoustic.get("reliability", 0.6),
            "voice_caption": acoustic.get("voice_caption", ""),
            "waveform": wav_clip,
        }
        g = {
            "guest_id": gid,
            "epistemic_tier": 0,
            "name_hint": None,
            "collision_with": None,
            "gender": cur_gender,
            "voice_caption": acoustic.get("voice_caption", ""),
            "turns": 1,
            "centroid": q,
            "samples": [sample],
            "created_at": _now_iso(),
            "last_seen_at": _now_iso(),
            "last_seen_ts": now_ts,
        }
        bucket[gid] = g
        self._log_event(
            namespace,
            "GUEST_CREATED",
            f"Unbekannte Stimme erkannt ({acoustic.get('voice_caption', 'Stimme')}); temporär als {gid} (Tier 0) geclustert.",
            speaker_id=gid,
            display_name=gid,
            tier=0,
            details={"dur_s": dur_s, "gender": g["gender"]},
        )
        return g

    def _maybe_auto_grow(
        self,
        namespace: str,
        spk: dict,
        q: np.ndarray,
        acoustic: dict,
        top: dict,
        margin: float,
        only_speaker: bool,
    ) -> str | None:
        """Rule 2 (Strict 5-Gate Filter) + Rule 3 (Pinned Anchors + Quality-Diversity Replacement)."""
        # Gate 1: Ultra-high confidence + margin
        if top["p_final"] < AUTO_GROW_MIN_PROB:
            return None
        if not only_speaker and margin < AUTO_GROW_MIN_MARGIN:
            return None
        if only_speaker and top["cos_centroid"] < 0.68:
            return None
        # Gate 2: Usable speech duration >= 3.0s
        dur_s = float(acoustic.get("duration_s", 0.0))
        if dur_s < AUTO_GROW_MIN_DUR_S:
            return None
        # Gate 3: Clean EARS acoustics
        q_z = float(acoustic.get("quality_overall_z", -1.0))
        n_z = float(acoustic.get("noise_severity_z", 1.0))
        if q_z < -0.30 or n_z > 0.50:
            return None
        # Gate 4: Session diversity throttle (max 2 new prototypes per calendar day)
        today = _today_str()
        today_count = sum(1 for p in spk["prototypes"] if p.get("session_date") == today)
        if today_count >= MAX_PROTOS_PER_DAY:
            return None
        # Gate 5: Non-redundancy gate (max_cos < 0.92)
        if top["cos_max_proto"] >= NON_REDUNDANCY_COS:
            return None

        new_proto = {
            "proto_id": f"p_{secrets.token_hex(3)}",
            "pinned": len(spk["prototypes"]) < PINNED_SLOTS,
            "session_date": today,
            "dur_s": dur_s,
            "quality_z": q_z,
            "noise_z": n_z,
            "reliability": float(acoustic.get("reliability", 0.8)),
            "voice_caption": acoustic.get("voice_caption", ""),
            "embedding": q.tolist(),
        }

        if len(spk["prototypes"]) < K_MAX:
            spk["prototypes"].append(new_proto)
            reason = f"5-Gate Auto-Growth: Slot #{len(spk['prototypes'])}/{K_MAX} hinzugefügt (p={top['p_final']:.2f}, {dur_s:.1f}s, sauber)."
            self._log_event(
                namespace, "AUTO_GROWTH", reason,
                speaker_id=spk["speaker_id"], display_name=spk["display_name"],
                tier=spk["epistemic_tier"], confidence=top["p_final"],
            )
            return reason

        # Rule 3: When K == 8, keep slots #0-#1 PINNED; replace unpinned only if quality improves or diversity expands
        pinned = [p for p in spk["prototypes"] if p.get("pinned")]
        if pinned:
            min_pin_sim = min(float(np.dot(q, _l2_norm(np.asarray(p["embedding"], np.float32)))) for p in pinned)
            if min_pin_sim < PINNED_ANCHOR_MIN_SIM:
                return None

        unpinned_idx = [i for i, p in enumerate(spk["prototypes"]) if not p.get("pinned")]
        if not unpinned_idx:
            return None
        # Replace lowest-quality unpinned slot if strictly cleaner
        worst_i = min(unpinned_idx, key=lambda i: float(spk["prototypes"][i].get("quality_z", 0.0)))
        if q_z > float(spk["prototypes"][worst_i].get("quality_z", 0.0)) + 0.15:
            spk["prototypes"][worst_i] = new_proto
            reason = f"Core-Set Qualitäts-Upgrade in Slot #{worst_i + 1}/{K_MAX} (EARS z={q_z:.2f}, Anker #1-#2 gepinnt)."
            self._log_event(
                namespace, "AUTO_GROWTH", reason,
                speaker_id=spk["speaker_id"], display_name=spk["display_name"],
                tier=spk["epistemic_tier"], confidence=top["p_final"],
            )
            return reason
        return None

    def check_verbal_claim_collision(self, namespace: str, identity: dict | None, user_text: str) -> dict | None:
        """Synchronous Anti-Hijack check BEFORE the main LLM replies.

        If an UNKNOWN/UNCERTAIN voice explicitly claims an already-enrolled speaker's name
        (e.g. 'Ich bin Christoph!'), immediately verify acoustic similarity so the Write-Guard
        blocks impersonation and the LLM receives `collision_with=...` on the very same turn.
        """
        if not identity or identity.get("status") not in ("UNKNOWN", "UNCERTAIN") or not user_text:
            return identity
        claims = [m.group(1).strip() for m in SELF_CLAIM_RE.finditer(user_text)]
        if not claims:
            return identity
        target = identity.get("cluster_id")
        with self.lock:
            speakers = self._load_speakers(namespace)
            guest = self._guests.get(namespace, {}).get(target)
            if not speakers or guest is None:
                return identity
            for claimed in claims:
                existing = next((s for s in speakers if s["display_name"].casefold() == claimed.casefold()), None)
                if existing is None:
                    continue
                best_sample = max(guest["samples"], key=lambda s: float(s.get("dur_s", 0.0)))
                q = _l2_norm(np.asarray(best_sample["embedding"], dtype=np.float32))
                sc = self.score_against_speaker(
                    q, existing,
                    {"duration_s": best_sample.get("dur_s", 2.0), "noise_severity_z": best_sample.get("noise_z", 0.0)},
                    len(speakers),
                )
                if sc["p_final"] < ANTI_HIJACK_MIN_PROB or sc["cos_centroid"] < ANTI_HIJACK_MIN_COS:
                    guest["collision_with"] = existing["display_name"]
                    identity["collision_with"] = existing["display_name"]
                    identity["anti_hijack_blocked"] = True
                    self._log_event(
                        namespace,
                        "ANTI_HIJACK_BLOCKED",
                        f"Sofortiger Anti-Hijack-Schutz: {target} behauptete '{existing['display_name']}' zu sein, aber akustische Prüfung ergab p={sc['p_final']:.2f}, cos={sc['cos_centroid']:.2f} < Schwelle. Profil geschützt!",
                        speaker_id=existing["speaker_id"],
                        display_name=existing["display_name"],
                        tier=existing["epistemic_tier"],
                        quote=user_text[:180],
                        confidence=sc["p_final"],
                    )
                    break
        return identity

    def build_active_speaker(self, namespace: str, identity: dict | None, embedding: np.ndarray | None) -> dict | None:
        """Capture the acoustic reference of the speaker who triggered Robby's current reply."""
        if embedding is None:
            return None
        q = _l2_norm(np.asarray(embedding, dtype=np.float32))
        speaker_id = (identity or {}).get("speaker_id") if (identity or {}).get("status") == "ACCEPTED" else None
        cluster_id = (identity or {}).get("cluster_id")
        display_name = (identity or {}).get("display_name") or cluster_id or "Aktiver Sprecher"
        prototypes: list[np.ndarray] = []
        with self.lock:
            if speaker_id:
                speakers = self._load_speakers(namespace)
                spk = next((s for s in speakers if s["speaker_id"] == speaker_id), None)
                if spk is not None:
                    prototypes.append(spk["centroid"])
                    for p in spk["prototypes"]:
                        prototypes.append(_l2_norm(np.asarray(p["embedding"], dtype=np.float32)))
                    if spk.get("aug_centroid") is not None:
                        prototypes.append(spk["aug_centroid"])
                    for ap in spk.get("augmented_prototypes") or ():
                        prototypes.append(_l2_norm(np.asarray(ap["embedding"], dtype=np.float32)))
            elif cluster_id:
                guest = self._guests.get(namespace, {}).get(cluster_id)
                if guest is not None:
                    prototypes.append(_l2_norm(np.asarray(guest["centroid"], dtype=np.float32)))
                    for s in guest.get("samples", []):
                        prototypes.append(_l2_norm(np.asarray(s["embedding"], dtype=np.float32)))
        return {
            "embedding": q,
            "speaker_id": speaker_id,
            "cluster_id": cluster_id,
            "display_name": display_name,
            "prototypes": prototypes,
        }

    def match_active_speaker(
        self,
        namespace: str,
        probe_embedding: np.ndarray | list[np.ndarray] | None,
        active_speaker: dict | None,
        *,
        min_cos: float = 0.50,
        probe_identity: dict | None = None,
        tts_embedding: np.ndarray | None = None,
    ) -> tuple[bool, float, str]:
        """Decide whether mid-playback speech comes from the active turn speaker (and not another person or TTS echo)."""
        if active_speaker is None or probe_embedding is None:
            return False, 0.0, "no_active_speaker"
        if isinstance(probe_embedding, (list, tuple)):
            probes = [_l2_norm(np.asarray(e, dtype=np.float32)) for e in probe_embedding if e is not None]
        else:
            probes = [_l2_norm(np.asarray(probe_embedding, dtype=np.float32))]
        if not probes:
            return False, 0.0, "no_probe"

        active_refs = [active_speaker["embedding"], *active_speaker.get("prototypes", ())]
        active_cos = max(float(np.dot(q, ref)) for q in probes for ref in active_refs)

        # Reject Robby's own loudspeaker voice unless the active user genuinely sounds similar to the TTS voice
        # (critical when Robby speaks with the user's own cloned voice, e.g. chris_sidon_hybrid!).
        if tts_embedding is not None:
            tts_vec = _l2_norm(np.asarray(tts_embedding, dtype=np.float32))
            active_tts_cos = max(float(np.dot(ref, tts_vec)) for ref in active_refs)
            tts_cos = max(float(np.dot(q, tts_vec)) for q in probes)
            if active_tts_cos < 0.45 and tts_cos >= 0.45 and tts_cos > active_cos + 0.08:
                return False, active_cos, "tts_voice_echo"

        # If full sidecar identity already matched an enrolled speaker, trust exact enrolled ID match/mismatch.
        active_sid = active_speaker.get("speaker_id")
        if probe_identity and active_sid and probe_identity.get("status") == "ACCEPTED" and probe_identity.get("speaker_id"):
            if probe_identity["speaker_id"] == active_sid:
                return True, active_cos, "same_enrolled_speaker"
            return False, active_cos, "different_enrolled_speaker"

        # Guard against another enrolled speaker in this namespace matching more strongly than the active speaker.
        with self.lock:
            speakers = self._load_speakers(namespace)
        for spk in speakers:
            if active_sid and spk["speaker_id"] == active_sid:
                continue
            other_refs = [spk["centroid"], *(_l2_norm(np.asarray(p["embedding"], dtype=np.float32)) for p in spk["prototypes"])]
            other_cos = max(float(np.dot(q, ref)) for q in probes for ref in other_refs)
            if other_cos >= 0.48 and other_cos > active_cos + 0.05:
                return False, active_cos, "other_enrolled_speaker"

        if active_cos >= min_cos:
            return True, active_cos, "same_speaker_cos"
        return False, active_cos, "other_speaker_cos"

    def apply_resolver_proposal(self, namespace: str, proposal: dict, *, speaker_model=None) -> dict:
        """Deterministic 4-Tier Epistemic Write-Guard + Anti-Hijack Rule.

        The LLM NEVER writes directly to the speaker DB — every proposal passes through here.
        """
        if not isinstance(proposal, dict):
            return {"applied": False, "status": "invalid_proposal"}
        action = str(proposal.get("action") or "NONE").upper()
        target = str(proposal.get("target_cluster") or "").strip()
        cand_name = " ".join(str(proposal.get("candidate_name") or "").split())[:40]
        evidence = str(proposal.get("evidence_type") or "MENTION_ONLY").upper()
        quote = str(proposal.get("supporting_quote") or "")[:240]
        res_conf = float(proposal.get("resolver_confidence") or 0.0)

        if action == "NONE":
            return {"applied": False, "status": "noop"}

        with self.lock:
            self._prune_guests(namespace)
            speakers = self._load_speakers(namespace)

            # One-sentence voice deletion ("Vergiss meine Stimme")
            if action == "FORGET_SPEAKER":
                match = next(
                    (s for s in speakers if s["speaker_id"] == target or (cand_name and s["display_name"].casefold() == cand_name.casefold())),
                    None,
                )
                if match is not None:
                    self.delete_speaker(namespace, match["speaker_id"], reason=f"Nutzerbefehl: {quote or 'Stimme löschen'}")
                    return {"applied": True, "status": "deleted", "display_name": match["display_name"]}
                return {"applied": False, "status": "speaker_not_found"}

            # Explicit identity confirmation ("Ja, ich bin Christoph")
            if action == "CONFIRM_IDENTITY" and res_conf >= 0.75:
                existing = next(
                    (s for s in speakers if s["speaker_id"] == target or (cand_name and s["display_name"].casefold() == cand_name.casefold())),
                    None,
                )
                if existing is not None:
                    # Check if a guest is claiming an existing name -> enforce Anti-Hijack!
                    guest = self._guests.get(namespace, {}).get(target)
                    if guest is not None:
                        best_sample = max(guest["samples"], key=lambda s: s["dur_s"])
                        q = _l2_norm(np.asarray(best_sample["embedding"], np.float32))
                        sc = self.score_against_speaker(q, existing, {"duration_s": best_sample["dur_s"], "noise_severity_z": best_sample["noise_z"]}, len(speakers))
                        if sc["p_final"] < ANTI_HIJACK_MIN_PROB or sc["cos_centroid"] < ANTI_HIJACK_MIN_COS:
                            guest["collision_with"] = existing["display_name"]
                            self._log_event(
                                namespace,
                                "ANTI_HIJACK_BLOCKED",
                                f"Anti-Hijack Guard: {target} behauptete '{existing['display_name']}' zu sein, aber akustische Ähnlichkeit zu niedrig (p={sc['p_final']:.2f}, cos={sc['cos_centroid']:.2f}). Schreibzugriff BLOCKIERT.",
                                speaker_id=existing["speaker_id"],
                                display_name=existing["display_name"],
                                tier=existing["epistemic_tier"],
                                quote=quote,
                                confidence=sc["p_final"],
                            )
                            return {"applied": False, "status": "anti_hijack_blocked", "collision_with": existing["display_name"]}
                    if existing["epistemic_tier"] < 3:
                        existing["epistemic_tier"] = 3
                        existing["last_seen_at"] = _now_iso()
                        self._save_speaker(namespace, existing)
                        self._log_event(
                            namespace,
                            "PROMOTED_TIER3",
                            f"Explizite Bestätigung durch Nutzer → Tier 3 Verified Identity.",
                            speaker_id=existing["speaker_id"],
                            display_name=existing["display_name"],
                            tier=3,
                            quote=quote,
                            confidence=res_conf,
                        )
                        return {"applied": True, "status": "promoted_tier3", "display_name": existing["display_name"]}
                return {"applied": False, "status": "noop"}

            if action != "PROPOSE_NAME" or not cand_name:
                return {"applied": False, "status": "ignored"}

            # MENTION_ONLY is ALWAYS rejected
            if evidence == "MENTION_ONLY":
                return {"applied": False, "status": "mention_only_ignored"}

            guest = self._guests.get(namespace, {}).get(target)
            if guest is None:
                # If no exact guest key, pick most recent guest in namespace if one exists
                bucket = self._guests.get(namespace, {})
                if bucket:
                    guest = max(bucket.values(), key=lambda g: g["last_seen_ts"])
                    target = guest["guest_id"]
                else:
                    return {"applied": False, "status": "no_guest_audio"}

            # Check for existing profile with same display name -> HARD ANTI-HIJACK GUARD!
            existing = next((s for s in speakers if s["display_name"].casefold() == cand_name.casefold()), None)
            best_sample = max(guest["samples"], key=lambda s: float(s.get("dur_s", 0.0)))
            q_best = _l2_norm(np.asarray(best_sample["embedding"], dtype=np.float32))

            if existing is not None:
                sc = self.score_against_speaker(
                    q_best, existing,
                    {"duration_s": best_sample.get("dur_s", 2.0), "noise_severity_z": best_sample.get("noise_z", 0.0)},
                    len(speakers),
                )
                if sc["p_final"] < ANTI_HIJACK_MIN_PROB or sc["cos_centroid"] < ANTI_HIJACK_MIN_COS:
                    guest["collision_with"] = existing["display_name"]
                    self._log_event(
                        namespace,
                        "ANTI_HIJACK_BLOCKED",
                        f"Anti-Hijack & Namenskollision: {target} gab sich als '{existing['display_name']}' aus ({evidence}), aber akustische Prüfung ergab p={sc['p_final']:.2f}, cos={sc['cos_centroid']:.2f} < Schwelle. Profil '{existing['display_name']}' geschützt!",
                        speaker_id=existing["speaker_id"],
                        display_name=existing["display_name"],
                        tier=existing["epistemic_tier"],
                        quote=quote,
                        confidence=sc["p_final"],
                    )
                    return {"applied": False, "status": "anti_hijack_blocked", "collision_with": existing["display_name"]}
                # Acoustic match is plausible (e.g., hoarse/cold or borderline) + direct confirmation -> temporary session override or promote
                if evidence == "DIRECT_SELF_ID" and res_conf >= 0.80:
                    existing["last_seen_at"] = _now_iso()
                    existing["temp_override_until"] = time.time() + GUEST_TTL_SECONDS
                    self._save_speaker(namespace, existing)
                    self._guests.get(namespace, {}).pop(target, None)
                    self._log_event(
                        namespace,
                        "TEMP_RECOVERY_LINK",
                        f"{target} bestätigte '{existing['display_name']}' bei plausibler Akustik (p={sc['p_final']:.2f}) → 24h-Session-Link ohne gepinnte Anker #1-#2 zu überschreiben.",
                        speaker_id=existing["speaker_id"],
                        display_name=existing["display_name"],
                        tier=existing["epistemic_tier"],
                        quote=quote,
                        confidence=sc["p_final"],
                    )
                    return {"applied": True, "status": "temp_recovery_link", "display_name": existing["display_name"]}
                return {"applied": False, "status": "existing_name_unconfirmed"}

            # Tier 1: Indirect contextual clue / third-party address -> NEVER permanent DB!
            if evidence in ("THIRD_PARTY_ADDRESS", "CONTEXTUAL"):
                if res_conf >= 0.70:
                    guest["epistemic_tier"] = 1
                    guest["name_hint"] = cand_name
                    self._log_event(
                        namespace,
                        "SOFT_HYPOTHESIS_TIER1",
                        f"Indirekter Kontexthinweis ({evidence}, conf={res_conf:.2f}) → vorläufige Hypothese '{cand_name}' für {target} (Tier 1, nicht permanent gespeichert).",
                        speaker_id=target,
                        display_name=cand_name,
                        tier=1,
                        quote=quote,
                        confidence=res_conf,
                    )
                    return {"applied": True, "status": "tier1_hypothesis", "display_name": cand_name}
                return {"applied": False, "status": "low_confidence_hypothesis"}

            # Tier 2: Direct Self-Identification -> Provisional persistent profile (K=1..3, slot #0 pinned)
            if evidence == "DIRECT_SELF_ID" and res_conf >= 0.75:
                clean_samples = [
                    s for s in guest["samples"]
                    if float(s.get("dur_s", 0.0)) >= TIER2_MIN_DUR_S and float(s.get("noise_z", 0.0)) <= 1.0
                ]
                if not clean_samples:
                    # Keep as Tier 1 hypothesis until we get a >=2.0s clean clip!
                    guest["epistemic_tier"] = 1
                    guest["name_hint"] = cand_name
                    self._log_event(
                        namespace,
                        "PENDING_LONGER_CLIP",
                        f"Selbstvorstellung als '{cand_name}' erkannt, aber bisherige Sprache zu kurz ({best_sample.get('dur_s', 0):.1f}s < {TIER2_MIN_DUR_S}s) → als Tier-1-Hypothese gemerkt.",
                        speaker_id=target,
                        display_name=cand_name,
                        tier=1,
                        quote=quote,
                        confidence=res_conf,
                    )
                    return {"applied": True, "status": "waiting_clean_clip", "display_name": cand_name}

                # Sort best clean samples and pin slot #0 (and #1 if 2+ distinct clean clips)
                clean_samples.sort(key=lambda s: float(s.get("reliability", 0.5)), reverse=True)
                today = _today_str()
                prototypes = []
                for idx, s in enumerate(clean_samples[:2]):
                    prototypes.append({
                        "proto_id": f"p_{secrets.token_hex(3)}",
                        "pinned": idx < PINNED_SLOTS,
                        "session_date": today,
                        "dur_s": float(s.get("dur_s", 2.5)),
                        "quality_z": float(s.get("quality_z", 0.0)),
                        "noise_z": float(s.get("noise_z", 0.0)),
                        "reliability": float(s.get("reliability", 0.75)),
                        "voice_caption": s.get("voice_caption", ""),
                        "embedding": _l2_norm(np.asarray(s["embedding"], np.float32)).tolist(),
                    })
                # Generate noise-augmented embeddings from the cleanest reference waveform (traffic, babble, office, rain)
                ref_wav = next((s.get("waveform") for s in clean_samples if s.get("waveform") is not None), None)
                aug_protos = generate_augmented_embeddings(speaker_model, ref_wav) if (speaker_model is not None and ref_wav is not None) else []
                slug = re.sub(r"[^a-z0-9]+", "_", cand_name.casefold()).strip("_")[:20] or "speaker"
                spk_id = f"spk_{slug}_{secrets.token_hex(2)}"
                now_iso = _now_iso()
                spk = {
                    "speaker_id": spk_id,
                    "display_name": cand_name,
                    "epistemic_tier": 2,
                    "gender": guest.get("gender", "unknown"),
                    "voice_summary": best_sample.get("voice_caption", guest.get("voice_caption", "")),
                    "prototypes": prototypes,
                    "augmented_prototypes": aug_protos,
                    "turn_count": guest.get("turns", 1),
                    "temp_override_until": None,
                    "created_at": now_iso,
                    "last_seen_at": now_iso,
                }
                self._save_speaker(namespace, spk)
                self._guests.get(namespace, {}).pop(target, None)
                aug_note = f" + {len(aug_protos)} Atmos-Augmentierungen" if aug_protos else ""
                self._log_event(
                    namespace,
                    "ENROLLED_TIER2",
                    f"Direkte Selbstvorstellung ({evidence}, conf={res_conf:.2f}) + {prototypes[0]['dur_s']:.1f}s saubere Sprache → als '{cand_name}' (Tier 2, {len(prototypes)}/{K_MAX} Prototypen{aug_note}, Anker gepinnt) gespeichert.",
                    speaker_id=spk_id,
                    display_name=cand_name,
                    tier=2,
                    quote=quote,
                    confidence=res_conf,
                )
                return {"applied": True, "status": "enrolled_tier2", "speaker_id": spk_id, "display_name": cand_name, "augmented_count": len(aug_protos)}

            return {"applied": False, "status": "unhandled"}

    def enroll_reference_audio(
        self,
        namespace: str,
        display_name: str,
        waveform: np.ndarray,
        embedding: np.ndarray,
        *,
        speaker_model=None,
        acoustic: dict | None = None,
    ) -> dict:
        """Explicitly enroll a speaker from reference audio with automatic atmos noise augmentation."""
        name = " ".join((display_name or "Stimmprofil").split())[:40] or "Stimmprofil"
        q = _l2_norm(embedding)
        dur_s = round(len(waveform) / 16000.0, 2)
        ac = acoustic or {}
        aug_protos = generate_augmented_embeddings(speaker_model, waveform) if speaker_model is not None else []
        now_iso = _now_iso()
        today = _today_str()
        proto = {
            "proto_id": f"p_{secrets.token_hex(3)}",
            "pinned": True,
            "session_date": today,
            "dur_s": dur_s,
            "quality_z": float(ac.get("quality_overall_z", 0.5)),
            "noise_z": float(ac.get("noise_severity_z", -0.3)),
            "reliability": float(ac.get("reliability", 0.85)),
            "voice_caption": ac.get("voice_caption", "Manuelle Stimmprobe"),
            "embedding": q.tolist(),
        }
        with self.lock:
            speakers = self._load_speakers(namespace)
            existing = next((s for s in speakers if s["display_name"].casefold() == name.casefold()), None)
            if existing is not None:
                existing["prototypes"] = [proto, *[p for p in existing["prototypes"][: K_MAX - 1]]]
                if aug_protos:
                    existing["augmented_prototypes"] = aug_protos
                existing["epistemic_tier"] = 3
                existing["last_seen_at"] = now_iso
                self._save_speaker(namespace, existing)
                spk_id = existing["speaker_id"]
            else:
                slug = re.sub(r"[^a-z0-9]+", "_", name.casefold()).strip("_")[:20] or "speaker"
                spk_id = f"spk_{slug}_{secrets.token_hex(2)}"
                spk = {
                    "speaker_id": spk_id,
                    "display_name": name,
                    "epistemic_tier": 3,
                    "gender": ac.get("gender", "unknown"),
                    "voice_summary": ac.get("voice_caption", "Manuelle Stimmprobe"),
                    "prototypes": [proto],
                    "augmented_prototypes": aug_protos,
                    "turn_count": 1,
                    "temp_override_until": None,
                    "created_at": now_iso,
                    "last_seen_at": now_iso,
                }
                self._save_speaker(namespace, spk)
            aug_note = f" + {len(aug_protos)} Atmos-Augmentierungen" if aug_protos else ""
            self._log_event(
                namespace,
                "ENROLLED_MANUAL",
                f"Stimmprobe für '{name}' ({dur_s:.1f}s){aug_note} als Tier 3 gespeichert.",
                speaker_id=spk_id,
                display_name=name,
                tier=3,
            )
            return {"speaker_id": spk_id, "display_name": name, "augmented_count": len(aug_protos)}

    # --- BUD-E Wiki-Style Keyword Memory ---

    def upsert_memory_article(
        self,
        namespace: str,
        *,
        title: str,
        summary: str,
        trigger_words: list[str],
        related_concepts: list[str] | None = None,
        speaker_id: str | None = None,
        speaker_name: str | None = None,
    ) -> dict | None:
        title = " ".join((title or "").split())[:96]
        if speaker_name and _GUEST_ID_RE.search(speaker_name):
            speaker_name = None
        summary = _sanitize_guest_refs(summary, speaker_name=speaker_name)[:500]
        if not title or not summary:
            return None
        # Never pollute long-context wiki memory with ephemeral GUEST_xx cluster IDs
        if _GUEST_ID_RE.search(title):
            return None
        triggers = sorted({
            w.strip().casefold()
            for w in (trigger_words or [])
            if isinstance(w, str) and len(w.strip()) >= 2 and not _GUEST_ID_RE.search(w)
        })[:16]
        related = sorted({
            c.strip()
            for c in (related_concepts or [])
            if isinstance(c, str) and len(c.strip()) >= 2 and not _GUEST_ID_RE.search(c)
        })[:10]
        if speaker_name:
            triggers = sorted(set(triggers) | {speaker_name.strip().casefold()})
        now_iso = _now_iso()
        with self.lock, self._connect() as conn:
            # Resolve speaker_id from display_name if omitted
            if not speaker_id and speaker_name:
                row = conn.execute(
                    "SELECT speaker_id FROM speakers WHERE namespace = ? AND lower(display_name) = lower(?)",
                    (namespace, speaker_name),
                ).fetchone()
                if row:
                    speaker_id = row["speaker_id"]
            existing = conn.execute(
                "SELECT * FROM memory_articles WHERE namespace = ? AND lower(title) = lower(?)",
                (namespace, title),
            ).fetchone()
            if existing:
                old_triggers = set(json.loads(existing["trigger_words_json"]))
                old_related = set(json.loads(existing["related_concepts_json"]))
                merged_triggers = sorted(old_triggers | set(triggers))[:16]
                merged_related = sorted(old_related | set(related))[:10]
                conn.execute(
                    """
                    UPDATE memory_articles SET
                        speaker_id = COALESCE(?, speaker_id),
                        speaker_name = COALESCE(?, speaker_name),
                        summary = ?,
                        trigger_words_json = ?,
                        related_concepts_json = ?,
                        updated_at = ?
                    WHERE namespace = ? AND article_id = ?
                    """,
                    (
                        speaker_id, speaker_name, summary,
                        json.dumps(merged_triggers, ensure_ascii=False),
                        json.dumps(merged_related, ensure_ascii=False),
                        now_iso, namespace, existing["article_id"],
                    ),
                )
                art_id = existing["article_id"]
                action = "MEMORY_UPDATED"
            else:
                art_id = f"mem_{secrets.token_hex(4)}"
                conn.execute(
                    """
                    INSERT INTO memory_articles (
                        namespace, article_id, speaker_id, speaker_name, title, summary,
                        trigger_words_json, related_concepts_json, hit_count, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                    """,
                    (
                        namespace, art_id, speaker_id, speaker_name, title, summary,
                        json.dumps(triggers, ensure_ascii=False),
                        json.dumps(related, ensure_ascii=False),
                        now_iso, now_iso,
                    ),
                )
                action = "MEMORY_SAVED"
        self._log_event(
            namespace,
            action,
            f"Wiki-Notiz „{title}“ gespeichert (Keywords: {', '.join(triggers[:5])}).",
            speaker_id=speaker_id,
            display_name=speaker_name,
        )
        return {"article_id": art_id, "title": title, "summary": summary, "trigger_words": triggers, "related_concepts": related}

    def delete_matching_articles(self, namespace: str, query: str, *, speaker_id: str | None = None) -> list[str]:
        """Delete memory articles whose title or trigger words match an explicit user forget request."""
        q_lower = (query or "").strip().casefold()
        q_tokens = {t for t in _norm_tokens(q_lower) if len(t) >= 3 and t not in _MEMORY_STOPWORDS}
        if not q_lower and not q_tokens:
            return []
        deleted_titles: list[str] = []
        with self.lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT article_id, speaker_id, title, trigger_words_json FROM memory_articles WHERE namespace = ?",
                (namespace,),
            ).fetchall()
            for r in rows:
                if speaker_id and r["speaker_id"] and r["speaker_id"] != speaker_id:
                    continue
                title_l = (r["title"] or "").casefold()
                kws = [w.casefold() for w in json.loads(r["trigger_words_json"] or "[]")]
                matched = (q_lower == title_l) or (len(q_lower) >= 4 and q_lower in title_l)
                if not matched and q_tokens:
                    hay = _norm_tokens(title_l) | set(kws)
                    matched = any(_kw_matches_text(tok, hay, title_l + " " + " ".join(kws)) for tok in q_tokens)
                if matched:
                    conn.execute(
                        "DELETE FROM memory_articles WHERE namespace = ? AND article_id = ?",
                        (namespace, r["article_id"]),
                    )
                    deleted_titles.append(r["title"])
        for t in deleted_titles:
            self._log_event(namespace, "MEMORY_DELETED", f"Wiki-Notiz „{t}“ auf Nutzerwunsch vergessen.")
        return deleted_titles

    def retrieve_memories(
        self,
        namespace: str,
        query_text: str,
        active_speaker_id: str | None = None,
        active_speaker_name: str | None = None,
        *,
        context_text: str = "",
        anti_hijack_blocked: bool = False,
        max_articles: int = 8,
    ) -> list[dict]:
        """BUD-E hybrid retrieval: speaker-aware + bidirectional stem/content matching + recall mode + 1-hop graph + core grounding."""
        if anti_hijack_blocked:
            return []
        q_tokens = _norm_tokens(query_text)
        q_content = {t for t in q_tokens if len(t) >= 4 and t not in _MEMORY_STOPWORDS}
        q_lower = (query_text or "").casefold()
        ctx_tokens = _norm_tokens(context_text)
        ctx_lower = (context_text or "").casefold()
        is_recall = bool(RECALL_QUERY_RE.search(query_text or ""))

        with self.lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM memory_articles WHERE namespace = ? ORDER BY updated_at DESC",
                (namespace,),
            ).fetchall()
        if not rows:
            return []

        articles = []
        for r in rows:
            articles.append({
                "article_id": r["article_id"],
                "speaker_id": r["speaker_id"],
                "speaker_name": r["speaker_name"],
                "title": r["title"],
                "summary": r["summary"],
                "trigger_words": json.loads(r["trigger_words_json"]),
                "related_concepts": json.loads(r["related_concepts_json"]),
                "hit_count": int(r["hit_count"]),
                "updated_at": r["updated_at"],
            })

        # Multi-speaker privacy filter: if an enrolled speaker is confirmed, don't leak another speaker's
        # private notes unless explicitly referenced by name in the query.
        accessible = []
        for art in articles:
            if active_speaker_id and art["speaker_id"] and art["speaker_id"] != active_speaker_id:
                other_name = (art.get("speaker_name") or "").casefold()
                if not (other_name and len(other_name) >= 2 and other_name in q_lower):
                    continue
            accessible.append(art)

        first_order = []
        seen = set()
        for art in accessible:
            score = 0.0
            is_active_owner = bool(
                (active_speaker_id and art["speaker_id"] == active_speaker_id)
                or (
                    active_speaker_name
                    and art["speaker_name"]
                    and art["speaker_name"].casefold() == active_speaker_name.casefold()
                )
            )
            if is_active_owner:
                score += 4.0
            for kw in art["trigger_words"]:
                kw_l = kw.casefold()
                if _kw_matches_text(kw_l, q_tokens, q_lower):
                    score += 3.0
                elif ctx_tokens and _kw_matches_text(kw_l, ctx_tokens, ctx_lower):
                    score += 1.5
            # Title & summary content token overlap catches natural phrasings beyond trigger_words
            if q_content:
                art_text = f"{art['title']} {art['summary']}".casefold()
                art_tokens = {t for t in _norm_tokens(art_text) if len(t) >= 4 and t not in _MEMORY_STOPWORDS}
                overlap = sum(1 for tok in q_content if _kw_matches_text(tok, art_tokens, art_text))
                score += min(4.5, overlap * 1.5)
            if is_recall:
                if is_active_owner or art["speaker_id"] is None or active_speaker_id is None:
                    score += 2.5
            if score > 0:
                first_order.append((score, art))

        first_order.sort(key=lambda item: (-item[0], item[1]["updated_at"]), reverse=False)
        selected = []
        concepts = set()
        primary_cap = max_articles if is_recall else min(5, max_articles)
        for _, art in first_order[:primary_cap]:
            selected.append({**art, "order": 1})
            seen.add(art["article_id"])
            concepts.update(c.casefold() for c in art["related_concepts"])

        # 2nd-order 1-hop relatedConcepts expansion
        if concepts and len(selected) < max_articles:
            second = []
            for art in accessible:
                if art["article_id"] in seen:
                    continue
                hay = {
                    art["title"].casefold(),
                    *(w.casefold() for w in art["trigger_words"]),
                    *(c.casefold() for c in art["related_concepts"]),
                }
                if any(c in h or h in c for c in concepts for h in hay):
                    second.append(art)
            for art in second[: min(3, max_articles - len(selected))]:
                selected.append({**art, "order": 2})
                seen.add(art["article_id"])

        # Always-on core grounding: ensure Robby keeps recent core context even on short turns without keywords
        if len(selected) < 3:
            for art in accessible:
                if art["article_id"] in seen:
                    continue
                is_core = (
                    (active_speaker_id and art["speaker_id"] == active_speaker_id)
                    or art["speaker_id"] is None
                    or active_speaker_id is None
                )
                if not is_core:
                    continue
                selected.append({**art, "order": 0})
                seen.add(art["article_id"])
                if len(selected) >= 3:
                    break

        if selected:
            with self.lock, self._connect() as conn:
                for art in selected:
                    conn.execute(
                        "UPDATE memory_articles SET hit_count = hit_count + 1 WHERE namespace = ? AND article_id = ?",
                        (namespace, art["article_id"]),
                    )
        return selected

    # --- Deletion, Manual Guest Assignment & UI Inspection ---

    def known_speaker_names(self, namespace: str) -> list[str]:
        """Return all enrolled speaker display names (plus active Tier-1 guest hints) for addressee routing."""
        with self.lock:
            self._prune_guests(namespace)
            names = [s["display_name"] for s in self._load_speakers(namespace) if s.get("display_name")]
            for g in self._guests.get(namespace, {}).values():
                hint = (g.get("name_hint") or "").strip()
                if hint and hint not in names:
                    names.append(hint)
            return names

    def assign_guest_manual(
        self,
        namespace: str,
        guest_id: str,
        display_name: str,
        *,
        speaker_model=None,
    ) -> dict:
        """Manually confirm/assign a RAM guest cluster via Web UI (create new Tier-3 speaker OR merge into existing)."""
        clean_name = " ".join((display_name or "").split())[:40]
        if not clean_name:
            return {"applied": False, "status": "empty_name"}
        with self.lock:
            bucket = self._guests.get(namespace, {})
            guest = bucket.get(guest_id)
            if guest is None or not guest.get("samples"):
                return {"applied": False, "status": "guest_not_found"}
            speakers = self._load_speakers(namespace)
            existing = next((s for s in speakers if s["display_name"].casefold() == clean_name.casefold()), None)
            best_sample = max(guest["samples"], key=lambda item: float(item.get("dur_s", 0.0)))
            best_vec = _l2_norm(np.asarray(best_sample["embedding"], dtype=np.float32))
            if existing is not None:
                # Merge guest sample into existing speaker (up to K_MAX) & promote to Tier 3
                protos = existing["prototypes"]
                max_sim = max((float(np.dot(best_vec, _l2_norm(np.asarray(p["embedding"], dtype=np.float32)))) for p in protos), default=0.0)
                if max_sim < NON_REDUNDANCY_COS:
                    new_proto = {
                        "proto_id": f"ui_{secrets.token_hex(4)}",
                        "pinned": len(protos) < PINNED_SLOTS,
                        "session_date": _today_str(),
                        "dur_s": round(float(best_sample.get("dur_s", 2.0)), 2),
                        "quality_z": round(float(best_sample.get("quality_z", 0.0)), 3),
                        "noise_z": round(float(best_sample.get("noise_z", 0.0)), 3),
                        "reliability": round(float(best_sample.get("reliability", 0.75)), 3),
                        "embedding": best_vec.tolist(),
                    }
                    if len(protos) < K_MAX:
                        protos.append(new_proto)
                    else:
                        unpinned = [idx for idx, p in enumerate(protos) if not p.get("pinned")]
                        if unpinned:
                            protos[unpinned[0]] = new_proto
                    existing["centroid"] = self._compute_centroid(protos)
                existing["epistemic_tier"] = 3
                existing["last_seen_at"] = _now_iso()
                self._save_speaker(namespace, existing)
                bucket.pop(guest_id, None)
                self._log_event(
                    namespace,
                    "MANUAL_ASSIGNED",
                    f"{guest_id} über Weboberfläche zu '{existing['display_name']}' zugeordnet ({len(existing['prototypes'])}/{K_MAX} Prototypen).",
                    speaker_id=existing["speaker_id"],
                    display_name=existing["display_name"],
                    tier=3,
                )
                return {"applied": True, "status": "merged_existing", "speaker_id": existing["speaker_id"], "display_name": existing["display_name"]}

            # Create new Tier-3 speaker directly from UI confirmation
            slug = re.sub(r"[^a-z0-9]+", "_", clean_name.casefold()).strip("_") or "speaker"
            speaker_id = f"spk_{slug}_{secrets.token_hex(2)}"
            now = _now_iso()
            protos = []
            for idx, s in enumerate(guest["samples"][:PINNED_SLOTS]):
                protos.append({
                    "proto_id": f"ui_{secrets.token_hex(4)}",
                    "pinned": True,
                    "session_date": _today_str(),
                    "dur_s": round(float(s.get("dur_s", 2.0)), 2),
                    "quality_z": round(float(s.get("quality_z", 0.0)), 3),
                    "noise_z": round(float(s.get("noise_z", 0.0)), 3),
                    "reliability": round(float(s.get("reliability", 0.75)), 3),
                    "embedding": _l2_norm(np.asarray(s["embedding"], dtype=np.float32)).tolist(),
                })
            aug_protos = []
            wav = best_sample.get("waveform")
            if wav is not None and speaker_model is not None and len(wav) >= 16000:
                aug_protos = generate_augmented_embeddings(speaker_model, wav)
            spk = {
                "speaker_id": speaker_id,
                "display_name": clean_name,
                "epistemic_tier": 3,
                "gender": guest.get("gender", "unknown"),
                "voice_summary": guest.get("voice_caption", ""),
                "prototypes": protos,
                "centroid": self._compute_centroid(protos),
                "augmented_prototypes": aug_protos,
                "turn_count": max(1, int(guest.get("turns", 1))),
                "created_at": now,
                "last_seen_at": now,
            }
            self._save_speaker(namespace, spk)
            bucket.pop(guest_id, None)
            self._log_event(
                namespace,
                "MANUAL_ASSIGNED",
                f"{guest_id} über Weboberfläche als '{clean_name}' (Tier 3) bestätigt & gespeichert"
                + (f" (+{len(aug_protos)} Atmos-Augmentierungen)." if aug_protos else "."),
                speaker_id=speaker_id,
                display_name=clean_name,
                tier=3,
            )
            return {"applied": True, "status": "created_tier3", "speaker_id": speaker_id, "display_name": clean_name}

    def delete_speaker(self, namespace: str, speaker_id: str, *, reason: str = "Über Weboberfläche gelöscht") -> bool:
        with self.lock:
            # Also allow deleting an ephemeral guest
            guest = self._guests.get(namespace, {}).pop(speaker_id, None)
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT display_name FROM speakers WHERE namespace = ? AND speaker_id = ?",
                    (namespace, speaker_id),
                ).fetchone()
                conn.execute("DELETE FROM speakers WHERE namespace = ? AND speaker_id = ?", (namespace, speaker_id))
                conn.execute("DELETE FROM memory_articles WHERE namespace = ? AND speaker_id = ?", (namespace, speaker_id))
            if row or guest:
                name = row["display_name"] if row else speaker_id
                self._log_event(namespace, "SPEAKER_DELETED", f"Stimmprofil '{name}' gelöscht ({reason}).", speaker_id=speaker_id, display_name=name)
                return True
            return False

    def delete_article(self, namespace: str, article_id: str) -> bool:
        with self.lock, self._connect() as conn:
            row = conn.execute(
                "SELECT title FROM memory_articles WHERE namespace = ? AND article_id = ?",
                (namespace, article_id),
            ).fetchone()
            if not row:
                return False
            conn.execute("DELETE FROM memory_articles WHERE namespace = ? AND article_id = ?", (namespace, article_id))
        self._log_event(namespace, "MEMORY_DELETED", f"Wiki-Notiz „{row['title']}“ gelöscht.")
        return True

    def clear_namespace(self, namespace: str):
        with self.lock:
            self._guests.pop(namespace, None)
            self._guest_seq.pop(namespace, None)
            with self._connect() as conn:
                conn.execute("DELETE FROM speakers WHERE namespace = ?", (namespace,))
                conn.execute("DELETE FROM memory_articles WHERE namespace = ?", (namespace,))
                conn.execute("DELETE FROM enrollment_events WHERE namespace = ?", (namespace,))
            self._log_event(namespace, "ALL_CLEARED", "Alle gespeicherten Sprecherprofile und Gedächtnis-Notizen wurden gelöscht.")

    def snapshot(self, namespace: str) -> dict:
        """UI-safe snapshot (never exposes raw embedding vectors to browsers)."""
        with self.lock:
            self._prune_guests(namespace)
            speakers = self._load_speakers(namespace)
            guests = list(self._guests.get(namespace, {}).values())
            with self._connect() as conn:
                art_rows = conn.execute(
                    "SELECT * FROM memory_articles WHERE namespace = ? ORDER BY updated_at DESC LIMIT 60",
                    (namespace,),
                ).fetchall()
                ev_rows = conn.execute(
                    "SELECT * FROM enrollment_events WHERE namespace = ? ORDER BY id DESC LIMIT 30",
                    (namespace,),
                ).fetchall()

        speaker_cards = []
        for s in speakers:
            pinned_count = sum(1 for p in s["prototypes"] if p.get("pinned"))
            speaker_cards.append({
                "speaker_id": s["speaker_id"],
                "display_name": s["display_name"],
                "epistemic_tier": s["epistemic_tier"],
                "gender": s["gender"],
                "voice_summary": s["voice_summary"],
                "prototypes_count": len(s["prototypes"]),
                "augmented_count": len(s.get("augmented_prototypes") or []),
                "k_max": K_MAX,
                "pinned_count": pinned_count,
                "turn_count": s["turn_count"],
                "created_at": s["created_at"],
                "last_seen_at": s["last_seen_at"],
            })

        guest_cards = [
            {
                "guest_id": g["guest_id"],
                "epistemic_tier": g["epistemic_tier"],
                "name_hint": g.get("name_hint"),
                "collision_with": g.get("collision_with"),
                "gender": g.get("gender", "unknown"),
                "voice_caption": g.get("voice_caption", ""),
                "turns": g["turns"],
                "samples_count": len(g["samples"]),
                "last_seen_at": g["last_seen_at"],
            }
            for g in sorted(guests, key=lambda item: -item["last_seen_ts"])
        ]

        articles = [
            {
                "article_id": r["article_id"],
                "speaker_id": r["speaker_id"],
                "speaker_name": r["speaker_name"],
                "title": r["title"],
                "summary": r["summary"],
                "trigger_words": json.loads(r["trigger_words_json"]),
                "related_concepts": json.loads(r["related_concepts_json"]),
                "hit_count": int(r["hit_count"]),
                "updated_at": r["updated_at"],
            }
            for r in art_rows
        ]

        events = [
            {
                "id": int(r["id"]),
                "created_at": r["created_at"],
                "action": r["action"],
                "speaker_id": r["speaker_id"],
                "display_name": r["display_name"],
                "tier": r["tier"],
                "reason": r["reason"],
                "quote": r["quote"],
                "confidence": r["confidence"],
            }
            for r in ev_rows
        ]

        return {
            "namespace": namespace,
            "k_max": K_MAX,
            "speakers": speaker_cards,
            "guests": guest_cards,
            "articles": articles,
            "events": events,
        }


def format_speaker_tag(identity: dict | None) -> str:
    """Build the compact 1-line read-only [SPEAKER: ...] prompt tag (Proposal Section 3.1)."""
    if not identity:
        return ""
    acoustic = identity.get("acoustic") or {}
    status = identity.get("status", "UNKNOWN")
    dur = acoustic.get("duration_s", 0.0)
    ac_label = acoustic.get("acoustic_label", "clean")
    gender = acoustic.get("gender", "unknown")
    mood = acoustic.get("mood", "neutral")
    caption = acoustic.get("voice_caption", "")

    if status == "ACCEPTED":
        parts = [
            f"id={identity['display_name']}",
            "status=ACCEPTED",
            f"tier={identity.get('epistemic_tier', 2)}",
            f"conf={identity.get('confidence', 0.0):.2f}",
            f"acoustic={ac_label},{dur:.1f}s",
            f"voice={gender}",
            f"mood={mood}",
        ]
        if caption:
            parts.append(f"caption={caption}")
        return "[SPEAKER: " + " | ".join(parts) + "]"

    if status == "UNCERTAIN":
        cand = identity.get("top_candidate") or "none"
        cand_g = identity.get("top_candidate_gender") or "unknown"
        parts = [
            f"id={identity.get('cluster_id', 'GUEST')}",
            "status=UNCERTAIN",
            f"top_candidate={cand}({identity.get('confidence', 0.0):.2f},gender={cand_g})",
            f"acoustic={ac_label},{dur:.1f}s",
            f"voice={gender}",
            f"mood={mood}",
        ]
        if identity.get("name_hint"):
            parts.append(f"name_hint={identity['name_hint']}(tier1_hypothesis)")
        if identity.get("collision_with"):
            parts.append(f"collision_with={identity['collision_with']}(acoustic_mismatch_ask_politely)")
        parts.append("policy=do_not_assume_name_may_ask_casually")
        return "[SPEAKER: " + " | ".join(parts) + "]"

    # UNKNOWN
    parts = [
        f"id={identity.get('cluster_id', 'GUEST')}",
        "status=UNKNOWN",
        f"turns_in_session={identity.get('turns_in_session', 1)}",
        f"acoustic={ac_label},{dur:.1f}s",
        f"voice={gender}",
        f"mood={mood}",
    ]
    if identity.get("name_hint"):
        parts.append(f"name_hint={identity['name_hint']}(tier1_hypothesis)")
    if identity.get("collision_with"):
        parts.append(f"collision_with={identity['collision_with']}(acoustic_mismatch_ask_politely)")
    if identity.get("gender_matches"):
        parts.append("known_same_gender=" + ",".join(identity["gender_matches"]))
    return "[SPEAKER: " + " | ".join(parts) + "]"


def format_memory_context(articles: list[dict]) -> str:
    """Format retrieved BUD-E wiki-style memory articles for compact system prompt injection."""
    if not articles:
        return ""
    lines = [
        "Langzeitgedächtnis (nutze diese Fakten natürlich und souverän im Gespräch, ohne jemals 'Datenbank' oder Roh-Metadaten zu erwähnen):"
    ]
    for art in articles:
        spk = art.get("speaker_name")
        if spk and _GUEST_ID_RE.search(spk):
            spk = None
        who = f" ({spk})" if spk else ""
        summary = _sanitize_guest_refs(art.get("summary", ""), speaker_name=spk)
        lines.append(f"- {art['title']}{who}: {summary}")
    return "\n".join(lines)
