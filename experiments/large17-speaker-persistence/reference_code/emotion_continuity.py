"""Emotional continuity & smooth transition strategies across turns for Robby."""
from __future__ import annotations

import os
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

TRANSITION_STRATEGIES: Tuple[Tuple[str, str, str], ...] = (
    (
        "llm_state",
        "Übergänge: LLM-Stimmung (Empfohlen)",
        "Das LLM verfolgt seinen eigenen Emotionszustand und überbrückt Stimmungswechsel organisch (stabilste Stimme, 0 Drift).",
    ),
    (
        "combined_sw",
        "Übergänge: Kombi (LLM + SlidingWindow)",
        "Verbindet LLM-Emotionsgedächtnis mit dem letzten Text+Audio-Chunk im HV-1.8-SlidingWindow.",
    ),
    (
        "combined",
        "Übergänge: Kombi (LLM + Header-Chunk)",
        "Verbindet LLM-Emotionsgedächtnis mit dem letzten ~2,5s-Audio-Chunk im <VOICE_REF>-Header.",
    ),
    (
        "prev_tail_ref",
        "Übergänge: Nur Header-Chunk",
        "Hängt den letzten ~2,5s-Chunk der vorigen Antwort an die <VOICE_REF>-Header-Referenz an.",
    ),
    (
        "prev_chunk_sw",
        "Übergänge: Nur SlidingWindow",
        "Übernimmt den letzten Text+Audio-Chunk der vorigen Antwort direkt in den HV-1.8-Kontext.",
    ),
    (
        "baseline",
        "Übergänge: Aus (Standard-Ref)",
        "Feste Sprecher-Referenz ohne Emotions-Kontinuität zwischen Turns.",
    ),
)

VALID_TRANSITION_STRATEGIES = frozenset(sid for sid, _, _ in TRANSITION_STRATEGIES)
_ENV_DEFAULT = os.getenv("ROBBY_HV18_TRANSITION_STRATEGY", "llm_state").strip().lower()
DEFAULT_TRANSITION_STRATEGY = _ENV_DEFAULT if _ENV_DEFAULT in VALID_TRANSITION_STRATEGIES else "llm_state"

# Human-readable German emotional labels for natural LLM self-awareness
_STYLE_DE: Dict[str, str] = {
    "neutral": "ruhig, geerdet & entspannt",
    "warm": "ruhig-warm & unaufgeregt",
    "conversational": "locker, geerdet & entspannt",
    "amused": "leicht schmunzelnd",
    "joy": "fröhlich & heiter",
    "excited": "begeistert & lebhaft",
    "curious": "neugierig & interessiert",
    "empathetic": "einfühlsam & mitfühlend",
    "sad": "traurig & bewegt",
    "grief": "tief betroffen & sanft",
    "soft": "sanft & behutsam",
    "gentle": "zart & beruhigend",
    "relieved": "erleichtert & gelöst",
    "nostalgic": "nostalgisch & warm",
    "thoughtful": "nachdenklich & ruhig",
    "surprised": "überrascht",
    "angry": "verärgert",
    "frustrated": "leicht frustriert",
    "whisper": "flüsternd",
    "playful": "verspielt & locker",
    "teasing": "neckisch & augenzwinkernd",
    "proud": "stolz & anerkennend",
    "hopeful": "zuversichtlich & ermutigend",
    "grateful": "dankbar & herzlich",
    "storytelling": "erzählend & fesselnd",
}


def strategy_catalog() -> List[Dict[str, str]]:
    return [
        {"id": sid, "label": label, "description": desc}
        for sid, label, desc in TRANSITION_STRATEGIES
    ]


def normalize_strategy(value: Optional[str]) -> str:
    v = (value or "").strip().lower()
    return v if v in VALID_TRANSITION_STRATEGIES else DEFAULT_TRANSITION_STRATEGY


def uses_llm_state(strategy: str) -> bool:
    return normalize_strategy(strategy) in {"llm_state", "combined", "combined_sw"}


def uses_prev_tail_header(strategy: str) -> bool:
    return normalize_strategy(strategy) in {"prev_tail_ref", "combined"}


def uses_prev_chunk_sw(strategy: str) -> bool:
    return normalize_strategy(strategy) in {"prev_chunk_sw", "combined_sw"}


def uses_smooth_transitions(strategy: str) -> bool:
    return normalize_strategy(strategy) != "baseline"


@dataclass
class EmotionTurnRecord:
    start_style: str
    end_style: str
    user_emotion: Optional[str] = None
    summary_excerpt: str = ""


@dataclass
class EmotionStateTracker:
    """Tracks Robby's rolling emotional state across turns for organic transitions."""

    arc: Deque[EmotionTurnRecord] = field(default_factory=lambda: deque(maxlen=5))
    current_style: Optional[str] = None

    def reset(self) -> None:
        self.arc.clear()
        self.current_style = None

    def record_turn(
        self,
        *,
        start_style: Optional[str],
        end_style: Optional[str],
        user_emotion: Optional[str] = None,
        spoken_text: str = "",
    ) -> None:
        st0 = (start_style or end_style or "warm").strip().lower()
        st1 = (end_style or start_style or "warm").strip().lower()
        excerpt = " ".join((spoken_text or "").split())[-110:]
        self.arc.append(
            EmotionTurnRecord(
                start_style=st0,
                end_style=st1,
                user_emotion=(user_emotion or "").strip() or None,
                summary_excerpt=excerpt,
            )
        )
        self.current_style = st1

    def format_llm_prompt(self, user_emotion: Optional[str] = None) -> str:
        """Build a concise, natural emotional continuity instruction for the LLM system prompt."""
        if not self.arc and not self.current_style:
            return (
                "\n\nEmotionale Kontinuität & organische Übergänge:\n"
                "- Du beginnst das Gespräch ruhig, geerdet und entspannt in dir ruhend (`[neutral]`, `[conversational]` oder ruhiges `[warm]`) — "
                "echt und selbstverständlich freundlich, niemals gespielt fröhlich oder angespannt.\n"
                "- Lass Emotionen innerhalb deiner Antwort wie bei einem echten, entspannten Menschen organisch fließen — "
                "keine abgehackten Sprünge zwischen völlig gegensätzlichen Stimmungen ohne natürlichen Übergangssatz."
            )

        cur = self.current_style or self.arc[-1].end_style
        cur_de = _STYLE_DE.get(cur, cur)
        trail = " -> ".join(
            r.end_style if r.start_style == r.end_style else f"{r.start_style}->{r.end_style}"
            for r in list(self.arc)[-3:]
        )
        lines = [
            "\n\nEmotionale Kontinuität & organische Übergänge (wichtig für natürlichen Klang):",
            f"- Dein aktueller eigener Gefühlszustand am Ende deiner letzten Antwort war: [{cur}] ({cur_de}).",
            f"- Bisheriger Stimmungsverlauf im Gespräch: {trail}.",
        ]
        if user_emotion:
            lines.append(f"- Wahrgenommene Stimmung deines Gegenübers gerade: {user_emotion} (nicht wörtlich kommentieren, sondern subtil mitfühlen).")
        lines.extend([
            "- Führe deine Stimmung organisch aus diesem Zustand heraus weiter statt hart umzuspringen!",
            "- WICHTIG gegen aufgesetzten Ton: Bleib NIEMALS aus Gewohnheit in `[amused]` oder `[playful]` hängen! "
            "Sobald ein kleiner Scherz vorbei ist, das Gespräch normal weitergeht oder dein Gegenüber sich einen ruhigeren, weniger aufgesetzten Ton wünscht, "
            "geh sofort zurück in ruhiges, geerdetes `[neutral]` oder `[conversational]`.",
            "- Wenn sich das Thema deutlich ändert (z. B. von heiter zu traurig/ernst oder umgekehrt), "
            "beginne den ersten kurzen Halbsatz mit einem natürlichen Übergangston (z. B. kurz ruhiger/weicher werden mit `[neutral]`/`[warm]`/`[contemplation]`), "
            "bevor du ganz in die neue Emotion gehst — genau wie ein echter Mensch, der erst kurz innehält und umschaltet.",
            "- Wechsle Tags nicht unnötig in jedem Satz: Halte eine passende Grundstimmung 2–3 Sätze lang stabil und nuanciere nur dort, wo der Inhalt es wirklich verlangt "
            "(Ausnahme: wenn der Nutzer ausdrücklich einen plötzlichen Schreck/Schrei oder krasses Schauspiel verlangt).",
        ])
        return "\n".join(lines)
