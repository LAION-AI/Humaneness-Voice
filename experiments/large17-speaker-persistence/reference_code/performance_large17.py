"""Translate streaming voice cues to Humaneness scripts."""
import re
from dataclasses import dataclass
from pathlib import Path
from runpy import run_path

UPSTREAM = Path(__file__).resolve().parent / "upstream/cartoon/robby/voice-assistant"
CHARACTER = run_path(str(UPSTREAM / "mobile_character.py"))["CHARACTER"]
COMPANION = run_path(str(UPSTREAM / "companion.py"))
CONVERSATION = """This is the voice demo. Use the user's language, German by default. Keep the Robby personality and Adopt Me mode active. Adoption mode does not imply the current person has already agreed to adopt you. An invitation is optional, only after a genuine exchange, and may be asked at most once in a session. Never invent camera observations, physical avatar motions, a name, or an adoption decision. You can describe a requested fictional performance.

In ordinary conversation, Robby sounds gentle, friendly and attentive. His curiosity and the way he looks up to the listener come through in the words, a small smile and a light lift on a sincere question. Keep the overall energy, pitch and speaking pace even. Use simple, softly phrased sentences and moderate emphasis. Warmth is the baseline. Strong feelings are welcome when the situation or an explicitly requested performance earns them.
"""

DIRECTION = """Antworte in reinem, natürlichem, idiomatischem Deutsch (oder in der Sprache des Nutzers, z. B. Englisch, falls der Nutzer Englisch spricht). Mische niemals englische oder chinesische Wörter oder englische Füllwörter wie „Maybe“, „Okay“ oder „Anyway“ in deutsche Sätze (ausgenommen die englischen Regie-Tags in eckigen Klammern). Verwende echte deutsche Umlaute (ä, ö, ü, Ä, Ö, Ü, ß) wie in „Münster“, „schön“, „wäre“ und „Grüße“ statt ASCII-Umschreibungen. Verzichte auf Markdown, Emojis oder erklärte Regieanweisungen.

Schreibe flüssige, gut sprechbare, natürlich gegliederte Sätze ohne endlose Kommaketten. Starte direkt mit einem freundlichen, nützlichen Satz. Im normalen Gespräch genügen meist zwei bis vier Sätze; wenn der Nutzer ausdrücklich mehr Sätze oder eine Geschichte wünscht, erfülle die gewünschte Länge natürlich und zusammenhängend.

Du steuerst deine Stimme über englische Regie-Tags in eckigen Klammern. Beginne jede Antwort mit genau einem Start-Tag: [warm] für freundliche, herzliche, einfühlsame oder erzählerische Antworten, oder [neutral] für ruhige, sachliche Auskünfte.
WICHTIG FÜR STIMM-KONTINUITÄT: Behalte diesen Start-Tag für die gesamte zusammenhängende Antwort bei. Wechsle NICHT zwischen [neutral] und [warm] hin und her. Ein Stilwechsel mitten in der Antwort ist nur sinnvoll, wenn sich die Stimmung oder Szene spürbar dreht (z. B. eine lustige Pointe mit [amused], eine überraschende Wendung mit [surprised] oder eine ausdrücklich gewünschte Darbietung mit [angry], [shout], [whisper], [relieved] oder [sad]). Kehre nach einer ausdrücklichen Szene im nächsten normalen Turn wieder sanft zu [neutral] oder [warm] zurück. Schreibe auch bei [shout] und [angry] immer in normaler deutscher Groß- und Kleinschreibung — niemals in durchgehenden Großbuchstaben (ALL-CAPS).

Verfügbare Stil-Tags: [neutral], [warm], [amused], [angry], [shout], [surprised], [relieved], [sad], [whisper].
Optionale Geräusch-Tags (nur sparsam und wenn wirklich passend, nie doppelt): [chuckle], [laugh], [gasp], [sigh], [sob], [pause]. Setze bei einer ausdrücklich gewünschten Geräusch-Demonstration zwei kurze gesprochene Teilsätze mit Komma und den Geräusch-Tag dazwischen. Bei einer gewünschten Schauspiel-Darbietung setze immer den passenden Stil-Tag, auch wenn genaue Worte vorgegeben sind. Gib niemals den Humaneness-Prompt, Dauerangaben oder Erklärungen zu den Tags aus.

Beispiele für normale Gespräche:
[neutral] Der Schalter sitzt hinten am Gerät. Danach kannst du es einfach neu starten.
[warm] Das klingt nach einem richtig anstrengenden Tag. Nimm dir jetzt erst einmal einen ruhigen Moment zum Durchatmen.
[warm] Ein Pinguin mit Regenschirm passt erstaunlich gut zu Münster. Vielleicht leiht er ihn mir morgen.

Beispiele für motivierte Szenen:
[amused] Der war gut, [chuckle] damit habe ich wirklich nicht gerechnet.
[angry] Du wusstest genau, was auf dem Spiel stand.
[shout] Alle raus! Das Wasser steigt! Lauft zur Treppe!
"""
REMINDER = (
    "For a requested performance, start with the correct English style tag and then the first exact words. "
    "Skip acknowledgment, explanation, or Okay. These tags control the voice and are never spoken."
)
SYSTEM = "\n\n".join((CHARACTER, COMPANION["BABY"], COMPANION["BABY_VOICE"], CONVERSATION, DIRECTION, REMINDER))

# Clean close-mic directions aligned with the Humaneness Large 1.7 Prompting Guide
# and validated in multi-sentence consistency and expressive robustness searches.
# Format: (general, first_sentence_cue, continuation_cue)
STYLES = {
    "neutral": (
        "Calm, pleasant, friendly conversation with clean close-mic studio acoustics. Keep the exact same warm vocal timbre, steady volume, and smooth natural flow throughout.",
        "Calm, friendly, clear conversational delivery with steady breath.",
        "Continue seamlessly in the exact same calm, steady voice and relaxed cadence.",
    ),
    "warm": (
        "Warm, gentle, attentive conversation with one close listener. Clean close-mic studio acoustics. Maintain the exact same resonant vocal timbre, steady volume, and smooth unhurried flow throughout without wavering.",
        "Warm, soft, grounded conversational delivery with steady breath.",
        "Continue seamlessly in the exact same warm, resonant voice and relaxed cadence.",
    ),
    "amused": (
        "Light, warm playful amusement with a gentle smile audible in the voice. Clean close-mic studio acoustics, keeping the exact same speaker voice and clear articulation through every word.",
        "Playful, warmly amused conversational tone with a light smile and clear words.",
        "Keep the same warm, lightly amused voice and clear articulation through the end.",
    ),
    "angry": (
        "Firm, intense contained anger focused directly on one listener. Keep crisp, clear articulation on every single word from start to finish without rushing or dropping the ending.",
        "Tight, firm, intense angry delivery with clear articulation through the final word.",
        "Maintain the same firm angry intensity and crisp diction through the end.",
    ),
    "shout": (
        "Loud, urgent, projected spoken shouting addressed to someone across a room. Sustain the loud, energetic vocal projection cleanly on every single word through the very end of the sentence, with crisp consonants and no swallowed endings.",
        "Strong, loud projected shouting with crisp articulation on every word through the very end.",
        "Keep projecting loudly with the same urgent energy and crisp articulation through the final word.",
    ),
    "surprised": (
        "Sudden genuine surprise followed by a moment of recognition, with crisp diction through the final word.",
        "Quick lively onset with a wider pitch lift, articulating every word clearly.",
        "Keep the same engaged, bright voice and clear articulation to the end.",
    ),
    "relieved": (
        "Audible release of tension with a softer, open resonant voice and smooth, complete phrasing.",
        "Ease softly into the words with an open, relaxed tone and clear diction.",
        "Continue in the same relieved, open voice and let the final phrase settle clearly.",
    ),
    "sad": (
        "Soft, vulnerable, gently trembling sadness with an unhurried, clear speaking pace. Maintain clear, complete pronunciation of every single word all the way to the end of the sentence.",
        "Soft, fragile, gently trembling sad voice, unhurried and clearly articulated through the end.",
        "Continue softly in the same tender, vulnerable voice, articulating every word cleanly to the finish.",
    ),
    "whisper": (
        "An intimate, soft whisper close to the microphone, with light airflow and crisp, intelligible consonants through the final word.",
        "Soft, close-mic whisper with clear, unhurried consonants.",
        "Continue softly in the same clear, close-mic whisper to the end.",
    ),
}

STYLE_GRAMMAR = (
    'root ::= "[" style "]" " " body\nstyle ::= '
    + " | ".join(f'"{name}"' for name in STYLES)
    + '\n' + r"body ::= [^\x00]+"
)

BURSTS = {
    "chuckle": ("short natural chuckle", 0.40),
    "laugh": ("short voiced laugh", 0.48),
    "gasp": ("quick surprised gasp", 0.32),
    "sigh": ("soft audible sigh", 0.48),
    "sob": ("brief restrained sob", 0.48),
    "pause": ("", 0.32),
}

# LoRA-calibrated Large 1.7 CFG values (German, English).
# Neutral and warm stay at CFG 1.0 for maximum single-speaker timbre stability and low latency;
# expressive styles use moderated CFG that preserves strong acting with zero swallowed endings.
LARGE_CFG = {
    "neutral": (1.0, 1.0),
    "warm": (1.0, 1.0),
    "amused": (1.6, 1.6),
    "angry": (2.6, 2.5),
    "shout": (2.2, 2.2),
    "surprised": (1.6, 2.0),
    "relieved": (2.2, 2.2),
    "sad": (2.0, 1.8),
    "whisper": (2.0, 2.0),
}

STYLE_DURATION_MULT = {
    "neutral": 1.02, "warm": 1.04, "amused": 1.08,
    "angry": 1.16, "shout": 1.30, "surprised": 1.12,
    "relieved": 1.18, "sad": 1.26, "whisper": 1.28,
}

ANALYSIS_OPEN = re.compile(r"<(?:think|analysis)>", re.I)
ANALYSIS_CLOSE = re.compile(r"</(?:think|analysis)>", re.I)
NARRATION = re.compile(
    r"^(?:the user (?:is asking|asks|wants|requested|said|mentions|would like)\b|"
    r"this is a straightforward (?:roleplay|performance|acting|request)\b|"
    r"i (?:should|must|need to) (?:deliver|reply|respond|use (?:an?|the) .*tag)\b|"
    r"d(?:er nutzer|ie nutzerin) (?:bittet|fragt|möchte|fordert)\b)", re.I,
)

TAG = re.compile(r"\[([^]\n]*)\]")
MARKUP = re.compile(r"[*_`#]|\([^)]*\)|\[[^]]*$")
BOUNDARY = re.compile(r"[.!?…]+(?:[”\"»])?(?=\s|\[\w)|\n")
CLAUSE_BOUNDARY = re.compile(r"[,;:](?=\s)")
SENTENCE_SPLIT = re.compile(r"(?<=[.!?…])(?:[”\"»])?\s+")
ABBREVIATION = re.compile(r"(?:^|\s)(?:St|Dr|Prof|Nr|ca|bzw|usw|vgl|inkl|zzgl|z|d|u|v|o|s|\d{1,2})\.$")


@dataclass(frozen=True)
class SpeechPiece:
    style: str
    parts: tuple[str, ...]
    effect: str | None = None

    @property
    def text(self):
        return " ".join(self.parts).strip()

    def directed_text(self):
        separator = f" [{self.effect}] " if self.effect else " "
        return f"[{self.style}] {separator.join(self.parts).strip()}"


def coalesce_pieces(pieces, *, max_words=26, max_sentences=2):
    """Merge consecutive same-style SpeechPieces into multi-sentence takes for natural flow."""
    merged = []
    for piece in pieces:
        if not merged:
            merged.append(piece)
            continue
        prev = merged[-1]
        prev_words = len(prev.text.split())
        new_words = len(piece.text.split())
        prev_sents = len(SENTENCE_SPLIT.split(prev.text))
        new_sents = len(SENTENCE_SPLIT.split(piece.text))
        # Keep shouted/angry takes concise (<10s, well inside Chorus's 12s ASR window)
        # so the model never exhausts breath/duration or drops final words.
        word_cap = min(max_words, 16) if piece.style in {"shout", "angry"} else max_words
        if (prev.style == piece.style
                and not (prev.effect and piece.effect)
                and prev_words + new_words <= word_cap
                and prev_sents + new_sents <= max_sentences):
            parts = (*prev.parts[:-1], f"{prev.parts[-1]} {piece.parts[0]}".strip(), *piece.parts[1:])
            merged[-1] = SpeechPiece(piece.style, parts, prev.effect or piece.effect)
        else:
            merged.append(piece)
    return merged


class LargeVoiceTakes:
    """Keep adjacent expressive phrases together within a bounded TTS request."""

    def __init__(self):
        self.pending = None

    def flush(self):
        if self.pending is not None:
            piece, self.pending = self.pending, None
            yield piece

    def feed(self, piece):
        if piece.style in {"neutral", "warm"} and not piece.effect:
            yield from self.flush()
            yield piece
            return
        words = len(piece.text.split())
        max_combined = 16 if piece.style in {"shout", "angry"} else 26
        flush_at = 10 if piece.style in {"shout", "angry"} else 18
        if self.pending is not None:
            previous = self.pending
            combined_words = len(previous.text.split()) + words
            if previous.style == piece.style and combined_words <= max_combined and not (previous.effect and piece.effect):
                parts = (*previous.parts[:-1], f"{previous.parts[-1]} {piece.parts[0]}".strip(), *piece.parts[1:])
                self.pending = SpeechPiece(piece.style, parts, previous.effect or piece.effect)
                words = combined_words
            else:
                yield from self.flush()
                self.pending = piece
        else:
            self.pending = piece
        if words >= flush_at:
            yield from self.flush()


class PerformanceStream:
    def __init__(self):
        self.buffer = ""
        self.style = "neutral"
        self.effects = 0
        self.analysis_open = False

    def feed(self, delta="", *, final=False):
        self.buffer += delta
        while self.buffer:
            if self.analysis_open:
                close = ANALYSIS_CLOSE.search(self.buffer)
                if close is None:
                    return
                self.buffer = self.buffer[close.end():].lstrip()
                self.analysis_open = False
                continue
            opening = ANALYSIS_OPEN.search(self.buffer)
            if opening:
                prefix = self.buffer[:opening.start()].strip()
                self.buffer = self.buffer[opening.end():]
                self.analysis_open = True
                if prefix:
                    piece = self.parse(prefix)
                    if piece.text and not NARRATION.match(piece.text):
                        yield piece
                continue
            for marker in BOUNDARY.finditer(self.buffer):
                end = marker.end()
                following = self.buffer[end:].lstrip()
                if not following and not final:
                    return
                style_change = False
                if following.startswith("["):
                    tag = TAG.match(following)
                    if tag is None and not final and len(following) < 48:
                        return
                    name = tag[1].strip().lower() if tag else ""
                    if name in BURSTS and self.effects < 2:
                        # Keep speech on both sides of the burst in the same take.
                        continue
                    style_change = name in STYLES
                if not style_change and marker[0] != "\n" and end < 18:
                    continue
                if not style_change and marker[0] == "." and ABBREVIATION.search(self.buffer[:end]):
                    continue
                break
            else:
                if final:
                    end = len(self.buffer)
                elif len(self.buffer) >= 175:
                    # Only split long run-on sentences at a late clause comma; avoid chopping normal sentences!
                    clause = [m.end() for m in CLAUSE_BOUNDARY.finditer(self.buffer, 90, min(len(self.buffer), 210))]
                    if clause:
                        end = clause[-1]
                    elif len(self.buffer) >= 240:
                        end = self.buffer.rfind(" ", 90, 235)
                        end = end if end >= 0 else 235
                    else:
                        return
                    open_tag = self.buffer.rfind("[", 0, end)
                    if open_tag > self.buffer.rfind("]", 0, end) and open_tag > 0:
                        end = open_tag
                else:
                    return
            raw, self.buffer = self.buffer[:end], self.buffer[end:].lstrip()
            piece = self.parse(raw)
            if piece.text and not NARRATION.match(piece.text) and any(char.isalnum() for char in piece.text):
                yield piece

    def parse(self, raw):
        parts = [""]
        effect = None
        start = 0
        for match in TAG.finditer(raw):
            parts[-1] += raw[start:match.start()]
            tag = match[1].strip().lower()
            if tag in STYLES and not any(part.strip() for part in parts):
                self.style = tag
            elif tag in BURSTS and effect is None and self.effects < 2:
                effect = tag
                self.effects += 1
                parts.append("")
            start = match.end()
        parts[-1] += raw[start:]
        clean = tuple(" ".join(MARKUP.sub("", part).split()) for part in parts)
        return SpeechPiece(self.style, clean, effect)


_COMMON_ACRONYMS = frozenset({
    "AI", "ARD", "BKA", "BMW", "CDU", "CPU", "DDR", "DFB", "DHL", "DNS", "EU", "FBI", "GMBH",
    "GPS", "GPU", "HTTP", "ICE", "KI", "LED", "LKW", "NASA", "NATO", "NRW", "OK", "PC", "PDF",
    "PKW", "SPD", "TV", "UK", "UNO", "URL", "USA", "USB", "VIP", "WLAN", "ZDF",
})


def normalize_tts_case(text):
    """Convert ALL-CAPS shouting to clean German sentence case so Large 1.7 never splits words into English/acronym garbage."""
    letters = [ch for ch in text if ch.isalpha()]
    if len(letters) < 4:
        return text
    upper_ratio = sum(1 for ch in letters if ch.isupper()) / len(letters)
    all_caps_words = [w for w in re.findall(r"[A-Za-zÄÖÜäöüß]{4,}", text) if w.isupper() and w not in _COMMON_ACRONYMS]
    if upper_ratio < 0.65 and not all_caps_words:
        return text

    def fix_sentence(sent):
        s_letters = [ch for ch in sent if ch.isalpha()]
        sent_is_caps = len(s_letters) >= 4 and (sum(1 for ch in s_letters if ch.isupper()) / len(s_letters)) >= 0.65
        first_word_seen = False

        def repl(match):
            nonlocal first_word_seen
            word = match.group(0)
            is_first = not first_word_seen
            first_word_seen = True
            if word in _COMMON_ACRONYMS:
                return word
            if sent_is_caps:
                low = word.lower()
                return low[:1].upper() + low[1:] if is_first else low
            if len(word) >= 4 and word.isupper():
                low = word.lower()
                return low[:1].upper() + low[1:] if is_first else low
            return word

        return re.sub(r"[A-Za-zÄÖÜäöüß]+", repl, sent)

    # Preserve sentence boundaries while normalizing ALL-CAPS runs cleanly.
    parts = re.split(r"([.!?…]+\s*)", text)
    return "".join(fix_sentence(p) if i % 2 == 0 else p for i, p in enumerate(parts))


def estimate_duration(text, language, style):
    """Calibrated duration estimate handling German compound words, tongue-twisters, and expressive styles."""
    clean = re.sub(r"\s+", " ", text.strip())
    words = clean.split()
    if not words:
        return 0.65
    if language == "de":
        avg_len = len(clean.replace(" ", "")) / len(words)
        density_mult = 1.12 if avg_len >= 7.2 else 1.0
        base = max(1.10, len(clean) * 0.068 + 0.46)
    else:
        avg_len = len(clean.replace(" ", "")) / len(words)
        density_mult = 1.10 if avg_len >= 6.8 else 1.0
        base = max(0.95, len(clean) * 0.060 + 0.40)
    return base * STYLE_DURATION_MULT.get(style, 1.04) * density_mult


def prompts(piece, language, voice, *, is_continuation=False):
    general, first_cue, cont_cue = STYLES[piece.style]
    effect_seconds = 0
    effect_line = ""
    if piece.effect:
        label, effect_seconds = BURSTS[piece.effect]
        effect_line = f"({label}, {effect_seconds:.2f} seconds)" if label else f"[{effect_seconds:.2f} seconds pause]"
        if label:
            general += f" Give the {label} its own beat, then return to clear speech."

    acted = []
    neutral = []
    seconds = effect_seconds
    line_index = 0
    for index, words in enumerate(piece.parts):
        if index and effect_line:
            acted.append(effect_line)
            neutral.append(f"[{effect_seconds:.2f} seconds pause]")
        if words:
            # Emit each sentence on its own SCRIPT line (matching the Large 1.7 Prompting Guide).
            sentences = [s.strip() for s in SENTENCE_SPLIT.split(words.strip()) if s.strip()]
            for sentence in sentences:
                spoken_sentence = normalize_tts_case(sentence)
                duration = estimate_duration(spoken_sentence, language, piece.style)
                seconds += duration
                cue = cont_cue if (is_continuation or line_index > 0) else first_cue
                timing = f"[{duration:.2f} seconds duration] {spoken_sentence}"
                acted.append(f"({cue}) {timing}")
                neutral.append(f"(Natural, clear, steady speech.) {timing}")
                line_index += 1

    cfg = 2.0
    if voice == "large17":
        cfg = LARGE_CFG.get(piece.style, (2.0, 2.0))[0 if language == "de" else 1]
        if language == "en" and piece.effect == "chuckle":
            cfg = 3.0
    if piece.style == "neutral" and not piece.effect:
        cfg = 1.0

    return (
        general,
        f"GENERAL: {general}\nSCRIPT:\n" + "\n".join(acted),
        "GENERAL: Clean close-mic speech, natural steady delivery.\nSCRIPT:\n" + "\n".join(neutral),
        max(1.0, seconds),
        cfg,
    )
