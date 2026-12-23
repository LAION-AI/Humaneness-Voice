# Sliding Window, Chorus Search & Best Practices für Humaneness Large 1.7

> **Hinweis zum aktuellen Produktivstand (2026-12-08):** Die untenstehenden historischen Abschnitte dokumentieren die Erstentwicklung vom 6. Dezember. Der **aktuell laufende Produktivstand** mit `GP-DPO-6k`, `tts_script_window: 4` (max. 275 Frames), 12-Frame-Codec-Priming, Multi-Anchor-Chorus (`speaker_wer`), ALL-CAPS-/Shout-Schutz, Valley-Tail-Cap und 4-Stimmen-Auswahl steht im Abschnitt **[Aktueller Produktivstand & Best Practices (2026-12-08)](#aktueller-produktivstand--best-practices-2026-12-08)** am Ende dieses Dokuments.

Die Sprach-API verwendet die Fortsetzung für Large 1.7 unabhängig von Chorus Search. Auf diesem Host laufen vier Chorus-Suchstreams mit `speaker_wer` und dem nativen Rank-32-Adapter aus [`laion/Humaneness-Voice-Large-1.7-GP-DPO-6k`](https://huggingface.co/laion/Humaneness-Voice-Large-1.7-GP-DPO-6k) als Standard. Sie behält pro laufender Antwort bis zu vier gepaarte SCRIPT-Abschnitte (`CONTINUATION_TAKES = 4`) und begrenzt Prefix + neuen Take gemeinsam auf höchstens `275` Codec-Frames (`TOTAL_ASSISTANT_MAX_FRAMES = 275`, 1 Frame = 80 ms).

## Aufbau beim Generieren

1. `PerformanceStream` trennt den Text und Regie-Tags. `LargeVoiceTakes` bündelt weiterhin passende expressive Abschnitte. Der erste Abschnitt kann sofort anlaufen. Es gibt keinen Wartepuffer für spätere Sätze.
2. `Voice.prepare` baut den aktuellen konditionalen Prompt und die neutrale CFG-Variante. Beide enthalten denselben gesprochenen Text. `VoiceContext` hält die beiden vorherigen SCRIPT-Blöcke für jede Variante sowie die dazugehörigen erzeugten Audio-Codes.
3. `ContextualLarge17.pack` übernimmt den aktuellen GENERAL-Block. Es verknüpft zuerst die historischen und danach den aktuellen SCRIPT-Block. Das Textfeld enthält dieselbe Wortfolge. Das angegebene Frame-Ziel umfasst die tatsächlichen Prefix-Frames plus die Dauer des neuen Abschnitts. Die feste Thorsten-Referenz bleibt im User-Referenzfeld.
4. Direkt nach dem offenen Assistant-Audiostart fügt der Packer die alten Codebücher als Assistant-Audiozeilen ein. Er hängt keinen Abschlussmarker an. Da sich der frühere Textprompt ändert, wird der Transformer-KV-Cache neu aufgebaut. Das feste Fenster begrenzt die Länge dieses Prefills. Der alte Code- und Text-Prefix ist in beiden CFG-Zweigen synchron.
5. Der direkte Streaming-Decoder generiert ab dieser Position neue Codes. Im optionalen Chorus-Modus gelten dieselbe Startposition und der neue Abschnitt als alleiniger Text für die Wortprüfung. Der Codec dekodiert pro Aufruf nur neue Codes und hält dabei seinen Streamingzustand zwischen deren Blöcken. Frühere Codes landen weder im PCM-Stream noch im ASR-Prüfaudio.
6. Ein bestätigter Take speichert seinen ursprünglichen SCRIPT-Block und seine eigenen Codes für den nächsten Aufruf. Bei überlanger Historie fällt der älteste vollständige Block mitsamt Codes weg. Bei einer teilweise bestätigten Chorus-Ausgabe übernimmt der direkte Decoder nur den offenen Textrest. Falls der direkte Decoder mit Prefix sofort und ohne PCM stoppt, versucht er den aktuellen Abschnitt mit der kurzen Referenz erneut. Die History beginnt danach neu mit dem zu dieser Ausgabe passenden Block. Als Ausweichkonditionierung gibt es weiterhin die kurze Voice-Referenz aus dem zuletzt synthetisierten Audio. Bei Stopp endet die Suche, und die nächste Antwort startet mit leerem Fenster.

Die gepinnte native Prozessorfunktion für den Fortsetzungsmodus setzt das Referenzfeld auf `None`. Deshalb verwendet Robby die bestehende sichere Generierungspackung mit Thorsten-Referenz und fügt die nativen Assistant-Slot-Zeilen selbst an. Die historischen Zeilen verändern nur die Konditionierung. Das Budget für die neue Ausgabe bleibt auf den aktuellen Abschnitt begrenzt.

## Schnittstelle und Nachweis

`GET /health` und das erste WebSocket-Ereignis `ready` melden `tts_script_window: 2`. `done` meldet die maximalen `tts_prefix_frames` und `tts_prefix_takes` sowie die Anzahl bestätigter `tts_continued_takes`. Das bestehende `tts_context_frames` umfasst sowohl die Assistenz-Prefix-Frames als auch eine eingesetzte Kurzreferenz. Die Änderung liegt in `voice_context.py`, `speech.py` und `app.py`.

Ein öffentlicher Test mit aktiviertem Chorus und vier deutschen Sätzen erzeugte drei bestätigte Fortsetzungen, ein Fenster von zwei früheren Abschnitten mit maximal 66 Prefix-Frames und keinen Decoder-Rückfall. Nemotron erkannte in der ausgegebenen PCM-Datei die vier Sätze je einmal und in Reihenfolge. Die erste PCM-Ausgabe kam im Test 739 ms nach Annahme der Anfrage. Ein weiterer Streamingtest mit einem Wechsel zu Wut und anschließend zu Amüsement mit `chuckle` nutzte zwei bestätigte Fortsetzungen ohne Rückfall. Zusätzlich wurden das Entfernen des ältesten SCRIPT- und Code-Paars, die getrennte CFG-Promptmontage und das Frame-Limit mit festen Testvektoren geprüft.

Mit deaktiviertem Chorus wurden zwei öffentliche WebSocket-Sitzungen gleichzeitig verbunden. Beide meldeten Large 1.7 mit der Rank-32-LoRA aus Epoche 1 und ein Fenster von zwei Abschnitten. Sie erzeugten vier beziehungsweise fünf Fortsetzungen und null Chorus-Blöcke. Nemotron bestätigte in jeder PCM-Aufnahme genau den Text der zugehörigen Sitzung ohne wiederholte Fensterabschnitte.

## Vorherige Änderung am Chorus-Reward

Der Standard-Reward multipliziert die auf 0 bis 1 begrenzte Thorsten-Ähnlichkeit mit `1 − clip(Prefix-WER, 0, 1)`. Verifizierter Wortfortschritt und die Behandlung vorzeitiger Satzenden folgen weiter der geordneten Chorus-Sortierung. Die PCM-Daten für Parakeet werden nach dem Resampling auf den erlaubten Bereich begrenzt.

Im gepaarten Vergleich mit sechs deutschen und englischen Texten und jeweils identischen Seeds stieg der WeSpeaker-Cosinus von 0,243 auf 0,288. Nemotron maß in beiden Modi 0 Wortfehler bei 76 Referenzwörtern. Die Bewertungszeit pro Suchblock sank von 142 auf 108 ms. Der Median bis zum ersten TTS-PCM sank von 324 auf 288 ms und die Renderdauer im Median von 2,13 auf 1,87 Sekunden. Das sind Messwerte für die sechs Testtexte vor der Einführung des Sliding Windows. Hörproben und Rohmessungen liegen unter `/mnt/block-storage/humaneness/thorsten-study/chorus-speaker-wer/`. Das Messskript steht unter `voice_study/compare_chorus.py`.

## Prüfung auf verschluckte Enden

Im direkten Pfad war ein gültiger Audio-Stop der Modellgenerierung bisher ausreichend, um den ganzen SCRIPT-Abschnitt samt Codes ins Fenster zu übernehmen. So konnte ein vorzeitig beendeter Take als vollständig gespeicherter Kontext für die nächste Fortsetzung gelten. Im Journal fehlte dafür vorher ein getrennter Befund. Ein öffentlicher Test während der Diagnose zeigte mit Nemotron das abgeschnittene letzte Wort „Roll“ anstelle von „Roller“.

Der direkte Large-1.7-Pfad nutzt `tts_completion.py`. Er streamt den Anfang und hält ein kleines Audioende zurück. Parakeet Ultra prüft am Ende des Abschnitts den tatsächlichen Wortlaut mit Zeitstempeln. Bei einem sicher passenden Anfang und fehlendem Satzrest wird bis an die bestätigte Stelle ausgegeben. Ein abgeschnittenes letztes Wort kann ersetzt werden, wenn sein Anfang noch im Puffer liegt. Der erste Reparaturversuch setzt den vollständigen SCRIPT-Prompt und die vorhandenen, tatsächlich ausgegebenen Audio-Codes als Assistant-Prefix ein. Der zweite Versuch kann den verbleibenden Text explizit mit kurzer Audio-Referenz synthetisieren. Die normalisierte Thorsten-Referenz bleibt bei allen Versuchen im User-Referenzfeld. Bei aktiver Chorus-Suche gilt diese Einzelprüfung auch für einen Rückfall auf den direkten Decoder. Chorus bewertet die vier Kandidaten mit `speaker_wer` und gibt die bestätigte Fortsetzung aus.

Nach erfolgreicher Reparatur werden nur die Codes der tatsächlich ausgespielten Abschnitte mit dem vollständigen SCRIPT ins Fenster übernommen. Bei unklarer Erkennung spielt der Server den vorhandenen Ton aus, meldet den Take als unbestätigt und verwirft dessen SCRIPT-Paar aus der Fortsetzungshistorie. Die kürzere Stimmreferenz aus vorhandenem Audio kann weiter verwendet werden. Die Prüfung kann bereits ausgespielte Wörter nicht rückwirkend korrigieren. Der lokale ASR-Aufruf verwendet einen Lese-Timeout von 0,9 Sekunden.

`tts_end_verification` in `/health` und `ready` meldet die Aktivierung. `done` enthält `tts_verified_takes`, `tts_unverified_takes`, `tts_repair_attempts`, `tts_verification_ms` und `llm_finish_reason`. Der Grund `length` kommt vom LLM und unterscheidet dessen Tokenlimit von einem Abbruch der Sprachausgabe. `ROBBY_TTS_COMPLETION=0` schaltet die Prüfung beim nächsten Serverstart aus. Regressionsprüfung mit `.venv/bin/python -m unittest voice_study.test_tts_completion`.

Im öffentlichen Nachtest mit zwei gleichzeitigen Sitzungen wurden je fünf Takes bestätigt. Nemotron erkannte in beiden ausgegebenen PCM-Dateien die vollständigen Abschnitte einschließlich „Roller“. Pro Antwort beanspruchten die fünf lokalen ASR-Prüfungen zusammen 93 beziehungsweise 106 ms. Die erzwungene Kürzung in der Regression prüft das Anhängen der fehlenden Wörter und der zugehörigen Codes, ohne den bereits ausgegebenen Teil zu wiederholen.

## Stimmkontinuität an Übergängen

Der Codec wird bei jedem TTS-Aufruf wie bisher zurückgesetzt. `codec_continuity.py` wärmt seine Streaming-States vor der ersten neuen Decodierung mit bis zu acht Codec-Frames aus dem gerade ausgespielten Abschnitt vor. Das Vorwärmaudio wird verworfen. Bei Chorus bekommen alle vier Kandidaten denselben Codec-Prefix und die bisherige Gewinner-Vererbung bleibt erhalten. Der Assistant-Prefix des Transformers arbeitet zusätzlich und unverändert.

Der Chorus-Reward behält seine Wortreihenfolge und WER-Grenze. Am Anfang eines Abschnitts setzt sich die Stimmkomponente bei gleichem Stil aus 75 Prozent Thorsten-Referenz und 25 Prozent Vergleich zum PCM-Ende des vorherigen Abschnitts zusammen. Beim Stilwechsel sind es 90 und 10 Prozent. Der Vergleich wirkt nur auf die ersten 2,5 Sekunden eines Takes. Der neue Vergleich verwendet dieselben Kandidaten-Embeddings wie der bestehende Sprechervergleich.

Über Gesprächs-Turns speichert die jeweilige Sitzung nur bis zu zwei Sekunden Audiocodes und bis zu 1,6 Sekunden des ausgegebenen PCM als Stimmanker. Das nächste SCRIPT-Fenster startet mit dem neuen Turn. Die feste normalisierte Thorsten-Referenz bleibt erster Bestandteil der Referenz. Aufgenommen wird nur der Anker aus einem abgeschlossenen Turn. Bei einem Abbruch oder einer Trennung während laufender Wiedergabe wird dieser Anker verworfen. Lebensdauer und Isolation folgen der bestehenden Sitzung.

`ROBBY_CODEC_PRIME`, `ROBBY_CHORUS_CONTINUITY` und `ROBBY_TURN_VOICE_ANCHOR` steuern die drei Änderungen unabhängig. `done.tts_codec_primed_takes`, `tts_chorus_join_takes` und `tts_turn_anchor_frames` melden die tatsächliche Nutzung. `voice_study/check_joins.py` misst den öffentlichen PCM-Stream mit denselben zwei neutralen Vier-Satz-Prompts. Es nutzt Parakeet-Zeitstempel und WeSpeaker-Vergleiche innerhalb der Sätze, an Satzgrenzen und beim Turn-Wechsel.

### Nachmessung

Der Host verwendet alle drei Optionen. Der Vergleich vom 6. Dezember 2026 nutzt dieselben zwei neutralen Vier-Satz-Turns. Die Werte sind WeSpeaker-Cosinuswerte am öffentlichen Ausgabestream.

| Modus | Median an sechs Satzgrenzen | Niedrigste der sechs Satzgrenzen | Gemessener Turn-Wechsel |
| --- | ---: | ---: | ---: |
| Vor der Änderung | 0,461 | 0,352 | 0,339 |
| Codec-Vorwärmen | 0,586 | 0,212 | 0,440 |
| Codec-Vorwärmen, Übergangs-Reward und Turn-Anker | 0,577 | 0,439 | 0,542 |

Der Live-Test des vollständigen Modus bestätigte je drei Codec-Vorwärmungen, sieben gewertete Übergänge und 25 Sitzungs-Ankerframes im zweiten Turn. Parakeet zählte bei beiden Antworten null Wortfehler. Beide Antworten liefen ohne Chorus-Rückfall. Die Stichprobe enthält einen Turn-Wechsel und sechs Satzgrenzen je Modus. Der Median verbesserte sich, und der komplette Modus verringerte in diesem Vergleich den Ausreißer des reinen Codec-Vorwärmens. Messdaten und Test-WAVs liegen in `/mnt/block-storage/humaneness/thorsten-study/voice-joins/`.

---

## Aktueller Produktivstand & Best Practices (2026-12-08)

Alle folgenden Parameter sind direkt aus dem laufenden Code (`speech.py`, `chorus.py`, `performance.py`, `voice_context.py`, `codec_continuity.py`, `app.py`) und durch Live- und Benchmark-Messungen verifiziert.

### 1. Modell, Referenz-Audio & 4-Stimmen-Katalog
- **Modell:** `laion/Humaneness-Voice-Large-1.7` (`80973b899d203ecce852298e71ed7a3ecf11ac8d`) + nativer Rank-32-Adapter `/mnt/block-storage/humaneness/gp-dpo-6k/gp-dpo-6k-cont-r32-ep1.safetensors` (`alpha=32`, `scale=1.0`, bit-exakt identisch zu [`laion/Humaneness-Voice-Large-1.7-GP-DPO-6k`](https://huggingface.co/laion/Humaneness-Voice-Large-1.7-GP-DPO-6k)). Voice Conversion bleibt dauerhaft deaktiviert.
- **Referenz-Audio-Regel:** **8–13 s** sauberes, trockenes Mono-Audio (`63–187` Frames bei `12,5 Hz`), normalisiert auf **`-17 LUFS / -1 dBTP`**. Zu kurze Referenzen (`~5 s`) verschlechtern die Cross-Turn-Stabilität deutlich. Niemals eine zweite Audio-Sequenz an eine vorhandene Basis-Referenz ankleben (`VoiceContext.for_piece(..., has_base_ref=True)` liefert bewusst `None`, weil Dual-Referenz-Splicing die Stimmfarbe zerreißt!).
- **Vorwärmen & Sprecherwechsel:** Alle 4 Presets (`thorsten`, `lukas`, `clara`, `elena`) werden beim Start in `engine.reference()` und `chorus.quality.reference_embedding()` gecached (`0 ms` Kaltstart). Bei `{"type": "tts_speaker", "speaker": ...}` leert `app.py` sofort `tts_anchor`, `tts_session_anchor`, `last_voice_style` und `anchor_turn`, damit keinerlei Stimmfarbe zwischen Sprechern blutet.

### 2. Temperaturen, Stop-Head & CFG (`chorus.py`, `performance.py`)
| Parameter | Ruhig (`neutral`, `warm`) | Expressiv (`amused`, `angry`, `shout`, `whisper`, `sad`, `relieved`) | Begründung |
| --- | --- | --- | --- |
| **Audio-Temperatur** | **`0.66`** (`CHORUS_CALM_TEMPERATURE`) | **`0.70–0.72`** (`CHORUS_TEMPERATURE`) | Begrenzt Timbre-Drift; `>= 0.85` erhöht Ausreißer deutlich. |
| **Stop-Head (`text_temperature`)** | **`0.25`** (`STOP_TEMPERATURE`) | **`0.25`** | Verhindert stochastische vorzeitige Mid-Sentence-EOS-Abbrüche. |
| **CFG (`LARGE_CFG`)** | **`1.0`** (aus) | `amused` 1.6, `surprised` 1.6/2.0, `sad` 2.0/1.8, `whisper` 2.0, `relieved` 2.2, `shout` 2.2, `angry` 2.6/2.5 | `CFG 1.0` liefert die stabilste Stimmfarbe & geringste Latenz im Gespräch; bei `CFG > 1` behält der `unconditional`-Prompt denselben Speaker-Identity-Satz. |
| **Dauer-Multiplikator (`STYLE_DURATION_MULT`)** | `1.02–1.04` | `1.08–1.30` (`shout` 1.30, `whisper` 1.28, `sad` 1.26) | Verhindert abgeschnittene Endwörter bei langsamem oder geschrienem Vortrag. |

### 3. Prompting, ALL-CAPS-Schutz & Shout-Begrenzung (`performance.py`)
- **Offizielle 1.7-Prompting-Quellen:** [Prompting Guide](https://huggingface.co/laion/Humaneness-Voice-Large-1.7/blob/main/PROMPTING.md), [Interaktives 1.7 Prompting Manual (455 Kombinationen)](https://laion-humaneness-voice-large-1-7-prompting-manual.static.hf.space/), [Agent Guide](https://huggingface.co/laion/Humaneness-Voice-Large-1.7/blob/main/manual/AGENT_GUIDE.md), [`recipes.jsonl`](https://huggingface.co/laion/Humaneness-Voice-Large-1.7/blob/main/manual/recipes.jsonl) und [`INFERENCE_OPTIMIZATIONS.md`](https://huggingface.co/laion/Humaneness-Voice-Large-1.7/blob/main/INFERENCE_OPTIMIZATIONS.md).
- **Identity-Anker:** Immer `Use the same speaker as the reference audio. Preserve that speaker's voice identity.` am Anfang von `GENERAL:` und `unconditional` setzen.
- **Kein ALL-CAPS:** `normalize_tts_case()` wandelt durchgehende Großbuchstaben (`STOPPT SOFORT!`) vor der Synthese in saubere Groß-/Kleinschreibung um (bekannte Akronyme wie `ICE`/`NRW` bleiben erhalten), weil ALL-CAPS den Large-1.7-Tokenizer in Buchstabensalat zerlegt.
- **Take-Längen-Kappe:** `LargeVoiceTakes` und `coalesce_pieces()` begrenzen `[shout]`/`[angry]`-Takes auf max. **16 Wörter** (`flush_at=10`), normale Sätze werden opportunistisch ab Take 2 bis max. 26 Wörter / 2 Sätze gebündelt (Take 1 startet sofort für minimale TTFA).
- **Deutsche Abkürzungen:** `ABBREVIATION`-Regex verhindert falsche Satzschnitte bei `St.`, `Dr.`, `Prof.`, `Nr.`, `ca.`, `z. B.` usw.

### 4. Chorus Block Search (`N = 4`), Multi-Anchor-Reward & Tail-Trim (`chorus.py`)
- **Suchgeometrie:** 4 parallele Streams in 10-Frame-Blöcken (`0,8 s`), Streaming-ASR über Parakeet Ultra (`/batch/parakeet_ultra`, deutsches Komposita-Merging + phonetisch tolerantes `_rescue_fuzzy_matches`, das abgeschnittene Präfixe wie `Roll`/`Roller` strikt ablehnt).
- **Multi-Anchor-Gewichtung (`SpeakerQuality.score`):**
  - **Gleicher Stil:** `0.25` Referenz + `0.40` vorheriger Take + `0.20` Turn-First-Anker + `0.15` Session-Anker.
  - **Stilwechsel:** `0.45` Referenz + `0.15` vorheriger Take + `0.20` Turn-First-Anker + `0.20` Session-Anker.
  - Zusätzlich sanfte Kontinuitätsstrafen für Lautheitssprünge (RMS dB), Spektral-Schwerpunkt, Median-F0 (bei `neutral`/`warm`) und Intra-Take-Drift (>4 s) sowie leichte Echtzeit-Pegelangleichung (`±2,5 dB` in `Voice._level_callback`).
- **Ranking (`ChorusScorer.selection_key`):** Primär nach **Voice-/Continuity-Reward** (nicht nach roher Sprechgeschwindigkeit); vorzeitige unvollständige EOS-Zweige werden niemals lebenden Zweigen vorgezogen.
- **Quiet-Valley-Tail-Cap (`_valley_tail_cap`):** Hält natürliche Ausklänge/Endkonsonanten bis `0,55 s` nach dem letzten Wort, kappt aber nach einem echten Stille-Tal (`>= 60 ms` ruhig nach `+0,10 s`) jede nachträgliche Extra-Silbe sauber mit 25-ms-Fade-out.

### 5. Assistant-Prefix-Budget & Codec-Priming (`voice_context.py`, `codec_continuity.py`)
- **Sliding Window:** `CONTINUATION_TAKES = 4`, `TOTAL_ASSISTANT_MAX_FRAMES = 275` (`next_frames + prefix <= 275`; älteste Blöcke werden sauber abgeworfen). `replace_script_durations()` skaliert die historischen `[X.XX seconds duration]`-Marker exakt auf die tatsächlich gesprochenen Sekunden.
- **Codec-Priming:** `PRIME_FRAMES = 12` (`0,96 s`) aus dem Ende des vorherigen Takes wärmen den Streaming-Codec für alle 4 Chorus-Streams synchron vor.

### 6. Live-Verifikation (2026-12-08, GP-DPO-6k, ohne VC)
- **`check_joins.py`:** `same_sentence` Median **`0.702`** (Min `0.639`), `sentence_join` Median **`0.721`** (Min `0.568`), `cross_turn` **`0.601`**, `0` Fallbacks, `0` unverifizierte Takes, TTFA **`689–907 ms`**.
- **4-Stimmen-Live-Test in einer Sitzung (`0` Fallbacks, TTFA `664–918 ms`):** `thorsten` **`0.714`** (Intra `0.758`), `lukas` **`0.789`** (`0.753`), `clara` **`0.791`** (`0.860`), `elena` **`0.772`** (`0.796`).
- **Unit-Tests:** 16/16 grün (`voice_study/test_voice_continuity.py`, `voice_study/test_tts_completion.py`).
