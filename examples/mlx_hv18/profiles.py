"""Acting directions and optional contrastive guidance for HV 1.8 v4."""

import re
from dataclasses import dataclass, replace

from engine import validate

STYLES = {
    "neutral": "plain, easy everyday speech",
    "conversational": "speak naturally to a friend nearby",
    "warm": "soft warmth, smile gently as you speak",
    "casual": "relaxed and unguarded",
    "informal": "chatty, light, offhand phrasing",
    "formal": "careful enunciation and measured restraint",
    "authoritative": "steady command with a decisive ending",
    "storytelling": "draw the listener in with a vivid shifting rhythm",
    "news": "clear broadcast diction with even emphasis",
    "playful": "bounce lightly between the words",
    "teasing": "a mischievous smile on the stressed syllables",
    "relieved": "release a held breath and let the tension go",
    "dramatic": "build tension, then land the last words",
    "whisper": "a close breathy whisper, barely voiced",
    "asmr": "very soft near-microphone whispers and airy consonants",
    "mumble": "speak under your breath, lips barely opening",
    "slurred": "loosely connected syllables, blurred consonants",
    "intoxicated": "unsteady pacing with a drifting pitch",
    "exhausted": "heavy eyelids, the words cost effort",
    "amused": "barely suppressing laughter, smiling brightly",
    "crying": "speak through tears with a trembling broken voice",
    "distress": "a strained plea with ragged breathing",
    "fear": "a shaking voice, startled and afraid to breathe",
    "angry": "a hard edge of anger, biting emphasis",
    "rant": "heated indignation spilling out in a rush",
    "pain": "strained and wincing, breath catches",
    "helplessness": "pleading softly as hope fades",
    "ecstasy": "overwhelmed by joy, almost breathless",
    "elation": "delighted, rising into a bright ringing voice",
    "disgust": "recoil, wrinkle your nose, spit out the words",
    "cartoon": "oversized expression with elastic pitch",
    "surprised": "sudden astonishment with a steep pitch lift",
    "sad": "subdued, the voice falls away at the end",
    "shout": "call out at full volume to someone far away",
    "sarcastic": "dry irony with a pointed stress",
    "anxious": "uneasy breath and irregular hesitations",
    "excited": "eager, bright, unable to wait",
    "confident": "clear, assured, no hesitation",
    "tender": "speak gently with affection",
    "curious": "inquiring, leaning in to listen",
}
PACES = {
    "normal": "",
    "very_fast": "breathless rapid-fire delivery",
    "fast": "brisk, crisp pace",
    "slow": "slow deliberate speech",
    "very_slow": "stretch each phrase very slowly",
}
EFFECTS = {
    s: s.replace("_", " ")
    for s in [
        "ahem",
        "chuckle",
        "deep_breath",
        "exasperated_sigh",
        "exhausted_groan",
        "gasp",
        "giggle",
        "groan",
        "grunt",
        "heavy_breathing",
        "hum",
        "laugh",
        "panting",
        "relief_sigh",
        "scream",
        "shriek",
        "sigh",
        "sniffle",
        "sob",
        "soft_hum",
        "yawn",
    ]
}
CALM = {"neutral", "conversational", "warm", "casual", "informal"}
PEAK = {
    "crying",
    "distress",
    "fear",
    "angry",
    "rant",
    "pain",
    "helplessness",
    "ecstasy",
    "elation",
    "disgust",
    "cartoon",
    "amused",
    "surprised",
    "sad",
}
PEAK_FX = {"sob", "sniffle", "giggle", "laugh", "gasp"}
TAGS = re.compile(r"\[([a-z_]+)\]")


@dataclass(frozen=True)
class Profile:
    style: str = "neutral"
    pace: str = "normal"
    effect: str = ""
    bucket: str = "calm"

    def __post_init__(self):
        if (
            self.style not in STYLES
            or self.pace not in PACES
            or (self.effect and self.effect not in EFFECTS)
        ):
            raise ValueError(f"Unknown style, pace or effect in {self}")

    def tier(self, effects):
        if self.style == "shout" or {"scream", "shriek"}.intersection(effects):
            return 3
        if self.style in PEAK or PEAK_FX.intersection(effects):
            return 2
        return int(self.style not in CALM or self.pace != "normal")


# Opposing text and profile parameters from LAION-AI/Humaneness-Voice
# 07605a7840a6c7dd5b92d3c2353f2ffc9d6868ac (CC BY 4.0). See README.
QUIET = (
    "calm, quiet, soft, whispered, gentle, polite, flat, steady, unemotional monotone studio reading voice",
    "calm, quiet, soft, polite flat monotone reading",
)
NEGATIVE = {
    "scream": QUIET,
    "anger": QUIET,
    "cry": (
        "calm, cheerful, composed, steady, dry, confident, flat unemotional studio news reading voice",
        "calm, composed, steady dry neutral reading",
    ),
    "whisper": (
        "loud, booming, projected, resonant full-voiced normal speaking voice, shouting, firm broadcast narration",
        "loud, resonant, full-voiced broadcast speaking",
    ),
    "fear": (
        "calm, quiet, relaxed, bored, flat, steady, unemotional monotone studio reading voice",
        "calm, relaxed, flat monotone reading",
    ),
    "laugh": (
        "serious, stern, flat, deadpan, solemn, sad, monotone unamused studio reading voice",
        "serious, deadpan, flat monotone reading",
    ),
    "relief": (
        "loud, shouting, angry, rushed, stiff, robotic, breathless panicked screaming",
        "loud, tense, rushed stiff reading",
    ),
}


def contrast(profile, effects):
    """Resolve all tags on a phrase in priority order. Effects last one phrase."""
    style = profile.style
    fx = set(effects)
    if style == "shout" or fx & {"scream", "shriek"}:
        return "scream", 2.9, 100
    if style in {"whisper", "asmr"}:
        return "whisper", 2.5, 100
    if style in {"crying", "distress", "pain", "helplessness"} or fx & {
        "sob",
        "sniffle",
    }:
        return "cry", 2.6, 100
    if style in {"fear", "surprised"} or "gasp" in fx:
        return "fear", 2.6, 100
    if style in {"angry", "rant"}:
        return "anger", 2.6, 100
    if (
        style in {"ecstasy", "elation"}
        or fx & {"giggle", "laugh"}
        or (style == "amused" and "chuckle" in fx)
    ):
        return "laugh", 2.7, 100
    if style == "relieved" and fx & {
        "deep_breath",
        "relief_sigh",
        "sigh",
        "panting",
        "heavy_breathing",
    }:
        return "relief", 2.5, 100
    if style in PEAK:
        return "mod", 2.4, 63
    if style not in CALM or profile.pace != "normal":
        return "mod", 2.2, None if style in {"formal", "authoritative"} else 63
    return "calm", None, None


def abrupt(previous, current):
    # Anger and screams share a loud regime. Laughter and relief alone do not reset.
    high = {
        "scream": "loud",
        "anger": "loud",
        "fear": "fear",
        "cry": "cry",
        "whisper": "whisper",
    }
    return high.get(previous) != high.get(current)


def direct(base, event, previous, number, *, contrastive=False):
    validate(event.text)
    validate(event.cue)
    profile = Profile(
        event.style or previous.style, event.pace or previous.pace, event.effect or ""
    )
    effects = [profile.effect] if profile.effect else []

    def render(match):
        nonlocal profile
        tag = match.group(1)
        if tag in EFFECTS:
            effects.append(tag)
            return " (" + EFFECTS[tag] + ") "
        if tag in STYLES or tag in PACES:
            if TAGS.sub("", event.text[: match.start()]).strip():
                raise ValueError("Place style and pace tags at phrase start")
            profile = replace(
                profile, **({"style": tag} if tag in STYLES else {"pace": tag})
            )
            return " "
        raise ValueError(f"Unknown performance tag {tag}")

    body = " ".join(TAGS.sub(render, event.text).split())
    clean = " ".join(TAGS.sub(" ", event.text).split())
    if not clean:
        raise ValueError("Provide spoken words with a performance tag")
    tier = profile.tier(effects)
    strength, temp, cap = [
        (base.cfg, base.temperature, None),
        (2.2, 0.78, 63),
        (2.5, 0.8, 63),
        (2.6, 0.82, 40),
    ][tier]
    if tier == 1 and profile.style in ("formal", "authoritative"):
        cap = None
    if contrastive:
        bucket, minimum, cap = contrast(profile, effects)
        profile = replace(profile, bucket=bucket)
        strength = base.cfg if minimum is None else minimum
        temp = base.temperature if minimum is None else 0.78
    phrasing = STYLES[profile.style]
    pace = PACES[profile.pace]
    refresh = (number // (base.window or 2)) % 2
    general = base.instruction.strip()
    if tier:
        general = " ".join(
            filter(
                None,
                [
                    general,
                    ("Stay in character. " if refresh else "")
                    + phrasing.capitalize()
                    + ".",
                    pace,
                ],
            )
        )
    cue = event.cue.strip()
    if cue.startswith("(") and cue.endswith(")"):
        cue = cue[1:-1]
    # Short descriptive tags avoid speaking a direction as part of the line.
    short = {
        "shout": "shouting loudly",
        "fear": "frightened, trembling",
        "elation": "elated, smiling",
        "relieved": "relieved, breathy exhale",
        "whisper": "soft intimate whisper",
        "amused": "amused, smiling",
        "crying": "tearful, sobbing",
        "rant": "furious, ranting",
        "asmr": "breathy whisper",
        "mumble": "mumbling",
        "ecstasy": "ecstatic",
    }
    parts = [
        short.get(profile.style, profile.style),
        profile.pace.replace("_", " ") if pace else "",
        cue,
    ]

    prefixes = ["(" + ", ".join(filter(None, parts)) + ")"]
    if profile.effect:
        prefixes.append("(" + EFFECTS[profile.effect] + ")")
    if profile.pace in ("slow", "very_slow"):
        seconds = max(
            0.8,
            min(
                base.limit / 12.5,
                len(clean) / (8 if profile.pace == "very_slow" else 10.5),
            ),
        )
        prefixes.append(f"[{seconds:.2f} seconds duration]")
    settings = replace(
        base,
        instruction=general,
        cfg=max(strength, base.cfg),
        temperature=max(temp, base.temperature),
    )
    return profile, settings, cap, clean, " ".join(prefixes + [body]), tier
