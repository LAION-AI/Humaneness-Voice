# Humaneness Voice Large 1.7 + Thorsten Voice: Tiefenanalyse zu Stimmkonsistenz, Streaming-Kontinuität und Robustheit gegen Wortabbrüche

**Datum:** 2026-12-06  
**Live-Host:** `tiny-heart-dances-fin-02` (RTX PRO 6000 Blackwell, 96 GB VRAM)  
**Repo:** `/root/voice-assistant` (Basis-Commit `429d5be`)  
**Live-URL:** `https://affect-fathers-watershed-dui.trycloudflare.com/` (`robby-tunnel` → `http://127.0.0.1:8080`)  
**Experiment-Daten & Audio-Korpus:** `/mnt/block-storage/humaneness/consistency-study/`  
**Vollständiges Backup:** `/mnt/block-storage/backups/`

---

## 1. Ausgangsproblem & Zielsetzung

Im Live-Betrieb von Humaneness Voice Large 1.7 (mit Thorsten-LoRA `epoch-1.safetensors`, Rank 32, Referenz `assets/thorsten-reference.wav`, 4-Wege-Chorus-Suche und Qwen4-35B-A3B-Uncensored als LLM) traten zwei zusammenhängende Qualitätsprobleme auf:

1. **Stimm- und Stimmungsbrüche zwischen Sätzen (Multi-Sentence-Konsistenz):**  
   Bei Antworten über 3–6 Sätze wechselten Klangfarbe, Sprechtempo, Lautstärke und Grundtonhöhe spürbar von Satz zu Satz – statt wie ein einziger ruhiger, natürlicher, zusammenhängender Sprecher aus einem Guss zu klingen.
2. **Wortabbrüche / verschluckte Wörter bei schwierigen & emotionalen Texten:**  
   Insbesondere bei emotionalen Szenen (`[shout]`, `[angry]`, `[sad]`, z. B. ruhiger Einstieg → lautes Anschreien → ruhiges Weiterreden oder „verletzlicher Kuschelroboter“), bei deutschen Zungenbrechern („Fischers Fritz …“, „Blaukraut bleibt Blaukraut …“) sowie bei langen Sätzen und deutschen Komposita wurden Wörter am Satzanfang, mitten im Satz oder am Satzende abgeschnitten oder verschluckt.

**Ziel:** Autonome Ursachenanalyse (inkl. Abgleich mit dem Humaneness-Large-1.7-Prompting-Guide `run/manuals/large.md`), mehrstufige systematische Parameter- und Architektursuche mit **quantitativen Metriken + direkter auditiver Hörprüfung** (direktes Anhören der erzeugten `.wav`-Dateien), produktive Umsetzung aller geprüften Fixes, Live-Deployment und vollständiges Backup auf `/mnt/block-storage`.

---

## 2. Ursachenanalyse (Root Causes)

Die Untersuchung von Code (`app.py`, `speech.py`, `chorus.py`, `performance.py`, `voice_context.py`, `codec_continuity.py`, `tts_completion.py`), Upstream-Runtime (`beam_search.py`, `asr_chunk_search.py`, `streaming_boundaries.py`, `large17_engine.py`) sowie den Baseline-Live-Mitschnitten (`consistency-study/baseline/`) identifizierte **neun konkrete Hauptursachen**:

### A. Ursachen für Stimmbrüche zwischen Sätzen

1. **Fehlerhafte Chorus-Rangfolge (`chorus.py` / `QualitySearchScorer.selection_key`):**  
   Die alte Auswahlregel sortierte nach `-row["ordered_words"]` **vor** `-row["reward"]`. In jedem 800-ms-Block gewann dadurch automatisch jeder Kandidat, der ein Wort schneller war – selbst wenn er eine hellere, fremdere oder gepresste Stimmfarbe hatte und die Thorsten-Kontinuität brach.
2. **Über-Fragmentierung beim Satz-Streaming (`performance.py`):**  
   `PerformanceStream` trennte Sätze bereits ab 62 Zeichen an Kommas und ab 150 Zeichen mitten im Satz; `LargeVoiceTakes` bündelte `neutral`/`warm` gar nicht. Eine 5-Satz-Antwort wurde so in 8–11 winzige Einzel-Takes zerschnitten – jeder Take war eine neue Bruchstelle.
3. **LLM-Stil-Pingpong & Fremdsprachen-Leaks (`performance.py` + `app.py`):**  
   Qwen4 wechselte aufgrund der alten englischen `DIRECTION`-Formulierung fast in jedem Satz zwischen `[neutral]` und `[warm]` hin und her (was jedes Mal CFG `1.0 ↔ 1.3` und die Prompt-Instruktion umschaltete). Zusätzlich führte `presence_penalty=1.5` zu englischen/chinesischen Einsprengseln (`至少`, `whatever`, `preferably`, `Maybe`).
4. **Instabiler `warm`-Prompt und `CFG=1.3` (`performance.py`):**  
   Der alte `warm`-Prompt enthielt `a slight lift on a genuine question` und lief mit `CFG=1.3`. Beides erzeugte hörbare Tonhöhen- und Klangfarbensprünge und halbierte die Geschwindigkeit gegenüber `CFG=1.0`.
5. **Ungenaue Dauer-Tags im `AssistantPrefix` & zu kurzes Fenster (`voice_context.py`):**  
   Im Sliding-Window-`SCRIPT` der Vorgänger-Takes standen weiterhin die grob geschätzten Dauer-Tags statt der tatsächlich erzeugten Audiolänge (`len(codes) * 0.08 s`). Zudem hielt `CONTINUATION_TAKES=2` bei langen Antworten Satz 1 nicht lange genug als Anker, und es fehlte ein Bezug zum Turn-Anfang (`first_anchor`) sowie eine leichte Glättung von Lautstärke/Helligkeit (`RMS`/`Spectral Centroid`).

### B. Ursachen für Wortabbrüche & verschluckte Wörter

6. **Strikte Wort-für-Wort-ASR-Prüfung scheitert an deutschen Komposita (`chorus.py` & `tts_completion.py`):**  
   `SpeechBoundaryGate(strict_order=True)` und `check_ending` brachen beim ersten getrennten deutschen Kompositum ab (Parakeet Ultra erkennt z. B. `Kuschelroboter` als `Kuschel Roboter` oder `Brautkleid` als `Braut Kleid`). Das löste Chorus-Fallbacks aus, die `context.history` löschten und kalt bei `temperature=1.0` neu starteten.
7. **Unterschätzte deutsche Sprechdauer + instabiler Stop-Head (`performance.py` & `chorus.py`):**  
   Die alte Formel `0.36 * words` unterschätzte lange deutsche Komposita, Zungenbrecher und emotionale Stile (`shout`, `sad`, `angry`) deutlich. Gleichzeitig feuerte `text_temperature=1.0` am binären Stop-Head zufällige vorzeitige EOS-Abbrüche mitten im Satz.
8. **Zu harte Expressiv-CFG-Werte auf dem LoRA-Modell (`performance.py`):**  
   Auf dem bereits auf Thorsten feinjustierten LoRA-Checkpoint übersteuerten `shout=3.0` und `angry=3.2` die Konsonanten und verursachten verschluckte Wortenden.
9. **Turn-Längenlimit & Edge-Trimming (erst im Live-E2E-Test v1 aufgedeckt!):**  
   - **Gesamt-Längenlimit im `AssistantPrefix`:** Überschreitet `len(assistant_prefix) + current_take` ca. 250–300 Codec-Frames (>20–24 s in einem einzelnen Assistenten-Turn), kollabiert Large 1.7 in Stille oder vorzeitiges EOS (in `live_after v1` sichtbar als 20 s Stille bei `02_llm_explain_5s` und übersprungener Satz 4 bei `01_llm_story_5s`).
   - **Stille-Erkennung in `complete_direct`:** Lang anhaltende `-76 dB`-Stille (>0,6 s) wurde nicht als `silent` erkannt und daher nicht wiederholt.
   - **Anfangs-/End-Schnitt in `SmoothOrderedCommitter`:** Verpasste Parakeet Ultra Wort 0 bei einem lauten Schrei-Einsatz („Alle raus hier!“ → Start bei „raus“), schnitt `ordered_start_s` das erste Wort ab; ein zu knappes `tail_cap` (`+0.34 s`) kappte vereinzelt unbetonte deutsche Endsilben („weit-“ statt „weiter“).

---

## 3. Abgleich mit dem Large-1.7-Prompting-Guide (`run/manuals/large.md`)

Wesentliche Prinzipien aus dem offiziellen Guide, die direkt in `performance.py` und `voice_context.py` umgesetzt wurden:
- **Saubere Trennung von `GENERAL:` und `SCRIPT:`** mit eigener Zeile pro Satz `(delivery cue) [X.XX seconds duration] Satz.` statt langer verschmolzener Blöcke.
- **Konkrete akustische Raum-/Mikrofon-Konsistenz** (`clean close-mic studio acoustics`, `exact same resonant vocal timbre, steady volume, and smooth unhurried flow`) statt vager oder tonhöhen-destabilisierender Hinweise.
- **Explizite Artikulations-Anweisungen für expressive Stile** (`crisp consonants and no swallowed endings`, `complete pronunciation of every single word all the way to the end`).
- **Tatsächliche Dauer-Synchronisation im Prefix:** Frühere `SCRIPT`-Zeilen im `AssistantPrefix` spiegeln die reale gerenderte Dauer wider (`replace_script_durations`), damit das Modell das echte Sprechtempo fortschreibt.

---

## 4. Autonome Parameter- & Architektursuche (3 Runden + Live-Iteration)

Alle Audio-Proben wurden sowohl **quantitativ** (WeSpeaker-Cosinus zwischen Nachbarsätzen `AdjMed`/`AdjMin`, Minimum über alle Satzpaare `AllMin`, Referenz-Cosinus `Ref`, `F0`-Sprung in Halbtönen, `RMS`-Sprung in dB, `Spectral-Centroid`-Sprung in Hz, Parakeet-WER, `Tail OK`, Chorus-Fallbacks, TTFA/RTF) als auch **direkt auditiv** (durch Anhören der `.wav`-Dateien anhand einer 5-Punkte-Rubrik: *Stimmidentität, Übergänge, Artikulation/Vollständigkeit, Natürlichkeit/Wärme, Emotionstreue*) bewertet.

### Baseline (vor unseren Änderungen, `consistency-study/baseline/`)
- `04_fixed_5s_neutral` (5 feste Sätze): `AdjMed = 0.599`, `AdjMin = 0.421`, `AllMin = 0.317`, `F0 = 14.3 st`, `dB = 6.4 dB`, `Cent = 510 Hz`, `Fallbacks = 1`.
- `01_llm_story_5s`: `AdjMin = 0.345`, `dB = 6.9 dB`, `Cent = 594 Hz`, `Fallbacks = 1`, mehrfache `[neutral]↔[warm]`-Sprünge.
- `check_joins.py` (Referenzwert laut `PROTOKOLL.md`): `sentence_join median = 0.506`, `lowest = 0.253`, `cross_turn = 0.365`.
- **Hör-Rubrik Baseline:** **2,8 / 5,0** (hörbare Stimmfarbensprünge an Satzgrenzen, wechselnde Lautstärke/Nähe, regelmäßige Fallbacks).

### Runde 1: Prompting, Temperatur, CFG, Gruppierung & Dual-Referenz (`round1/summary.json`, 13 Konfigurationen auf 5-Satz-Testtext)

| Konfiguration | Composite | AdjMed | AdjMin | AllMin | WER | F0 (st) | dB | Cent (Hz) | FB | TTFA (s) | Erkenntnis |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `C13_direct_convmanual_t065_group122` | **50.61** | 0.726 | **0.681** | **0.655** | 0.000 | 4.0 | 4.12 | **139.5** | 0 | 0.13 | Bester Konsistenz-Sprung (AllMin verdoppelt!) |
| `C11_chorus_fix_t075_group122` | **48.98** | 0.729 | 0.665 | 0.607 | 0.000 | **3.1** | 4.60 | 347.6 | 0 | 0.87 | Fixed Chorus + 1+2+2 nahezu gleichauf, 0 WER |
| `C08_direct_guide_t065_group14` | 46.56 | **0.836** | 0.630 | 0.630 | 0.015 | 4.5 | 5.26 | 478.3 | 0 | 0.12 | Starke Gruppierung, leichte WER-Gefahr bei 4 Sätzen |
| `C07_direct_guide_t065_group122` | 46.19 | 0.810 | 0.643 | 0.643 | 0.015 | 4.9 | 4.06 | 508.3 | 0 | 0.17 | Sehr glatt |
| `C10_chorus_fix_t065_group122` | 45.36 | 0.781 | 0.618 | 0.541 | 0.000 | 4.1 | 4.37 | 410.9 | 0 | 0.77 | 0.65 etwas weniger Diversität im 4-Wege-Chorus als 0.72–0.75 |
| `C09_chorus_fix_t070_11111` | 44.39 | 0.708 | 0.592 | 0.592 | 0.000 | 5.2 | 3.80 | 362.5 | 0 | 0.88 | Auch 1-by-1 deutlich besser als Legacy |
| `C06_direct_guide_cfg12_t065_11111` | 37.23 | 0.638 | 0.603 | 0.502 | 0.031 | 4.7 | 3.71 | 465.3 | 0 | 0.16 | **Falsifiziert:** CFG 1.2 auf `warm` schlechter & 2× langsamer |
| `C01_direct_legacy_neutral_t10` | 36.73 | 0.710 | 0.449 | 0.449 | 0.000 | 3.6 | 5.07 | 447.0 | 0 | 0.22 | Legacy-Temperatur 1.0 driftet stark |
| `C12_direct_dualref_t065_11111` | **20.14** | 0.619 | 0.357 | 0.311 | 0.000 | **10.9** | **6.93** | 526.5 | 0 | 0.26 | **Falsifiziert:** Doppelte Referenz zerstört Timbre/F0 |

### Runde 2: Multi-Szenario-Validierung Direct vs. Fixed Chorus (`round2/summary.json`, 4 Szenarien: Story, Support, 6-Satz-Erklärung, Stimmungswechsel)

| Konfiguration | Avg Score | AdjMin | AllMin | Avg WER | Avg dB | Fallbacks | Auditives Urteil |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`R2_G_chorus_hybrid_t072_13x`** | **48.67** | **0.697** | 0.535 | **0.019** | 3.12 | 1 | **Klarer Gesamtsieger (4,8–5,0 / 5,0):** Studio-Ruhe + keine verschluckten Sätze |
| `R2_C_direct_hybrid_t065_13x` | 43.44 | 0.658 | 0.595 | 0.112 | 2.60 | 0 | Sehr glatt, aber Direct verschluckte in `S4_mood_shift` Satz 5 komplett! |
| `R2_E_direct_hybrid_t065_1by1` | 38.09 | 0.671 | 0.665 | 0.250 | 2.84 | 0 | Hohe Abbruchquote ohne Chorus |
| `R2_H_chorus_hybrid_t065_1by1` | 33.38 | 0.547 | 0.420 | 0.073 | 2.86 | 4 | Ohne Koaleszierung + bei zu kleinem `t=0.65` mehr Fallbacks |
| `R2_A/B_direct_conv_*` | 28.4–29.0 | 0.45–0.46 | 0.43 | 0.13 | 3.4–4.6 | 0 | Reiner Konversations-Prompt ohne Close-Mic-Anker instabiler |

**Kernergebnis Runde 2:** Reiner Direct-Modus verliert bei langen/emotionalen Turns ganze Teilsätze (`WER = 0.11–0.25`). Der **korrigierte 4-Wege-Chorus (`selection_key` + `hybrid`-Prompt + `temp=0.72` + Koaleszierung)** vereint höchste Stimmkonsistenz mit Wortvollständigkeit.

### Runde 3: Stress-Tests gegen Wortabbrüche (`round3/summary.json`, echter 4-Wege-Chorus auf 4 Extrem-Szenarien)

Getestete Stress-Szenarien:
- `T1_calm_shout_calm`: Ruhig → lautes Anschreien (`[shout]`) → ruhig weiterreden
- `T2_tongue_twisters`: „Fischers Fritz …“ + „Blaukraut bleibt Blaukraut und Brautkleid bleibt Brautkleid“
- `T3_sad_compounds`: Verletzliches `[sad]` + deutsche Komposita (`Kuschelroboter`, `Weihnachtsbaumbeleuchtung` u. a.)
- `T4_long_angry`: Lange wütende Sätze (`[angry]`) → ruhiger Abschluss

| Konfiguration | T1 WER / FB | T2 WER / FB | T3 WER / FB | T4 WER / FB | Summe FB | Tails OK | Auditives Urteil |
| --- | --- | --- | --- | --- | ---: | ---: | --- |
| `K0_legacy_strict` | 0.000 / 0 | 0.047 / **2** | 0.000 / **1** | 0.000 / 0 | **3** | 4/4* | Hörbar abgehacktes „Fritz“ & verschlucktes „Brautkleid“ durch Fallbacks |
| `K1_aligned_greedystop_oldcfg` | 0.044 / 0 | 0.023 / 1 | 0.000 / 1 | 0.000 / 1 | 3 | 4/4 | Alte hohe CFG (`shout=3.0`, `angry=3.2`) drückt noch Fallbacks |
| `K2_aligned_greedystop_softcfg` | 0.000 / 0 | 0.023 / 0 | 0.021 / 1 | 0.018 / 1 | 2 | 4/4 | Etwas zu zahme Schrei-Intensität |
| **`K3_aligned_greedystop_midcfg`** | **0.022 / 0** | **0.023 / 0** | **0.021 / 0** | **0.000 / 0** | **0** | **4/4** | **Sieger:** 0 Fallbacks über alle 4 Stress-Tests, kraftvolles Schreien & saubere Endungen! |
| `K4_direct_greedystop_midcfg` | 0.000 / 0 | **0.558** / 0 | **0.458** / 0 | **0.764** / 0 | 0 | **1/4** | **Falsifiziert:** `text_temp=0.0` im Direct-Modus hängt bis `max_frames` |

### Live-Iteration (v1 → v2): Diagnose & Behebung von 4 echten Live-Edge-Cases

Im ersten End-to-End-Live-Test (`live_after/`) deckte das direkte Anhören der WAVs vier reale Produktions-Edge-Cases auf, die im Offline-Test nicht auftraten (da Qwen4 deutlich längere 22–29-Wort-Sätze schrieb):
1. **Assistenten-Turn-Längenlimit (>250 Frames):** Zwei koaleszierte 22-Wort-Sätze + `AssistantPrefix` überschritten ~30 s in einem einzelnen Turn → Large 1.7 brach in 20 s `-76 dB`-Stille (`02_llm_explain_5s`) bzw. einen übersprungenen Satz (`01_llm_story_5s`) aus.  
   **Fix:** Koaleszierung auf `max_words=30, max_sentences=2` begrenzt (`performance.py`, `app.py`) und dynamisches Frame-Budget `TOTAL_ASSISTANT_MAX_FRAMES = 250` in `VoiceContext.assistant_prefix(next_frames=...)` eingeführt.
2. **Stille-Retry & sauberer Suffix-Fallback (`speech.py`):** Near-Silent-Takes (`rms < 0.003` oder `peak < 0.015`, unabhängig von der Länge) werden jetzt zuverlässig als `silent` erkannt und ohne fehlerhaften Prefix erneut generiert; Teil-Fallbacks aus Chorus rendern gezielt nur den fehlenden `suffix` mit `recent_voice + codec_prefix`.
3. **Anfangs- & End-Schutz im Committer (`chorus.py`):** Verpasst ASR Wort 0 bei einem lauten Schrei-Einsatz („Alle raus hier!“), bleibt `ordered_start_s = 0.0` (Wort 0 wird **nie** abgeschnitten). Die `tail_cap`-Reserve wurde von `+0.34 s` auf `+0.65 s` mit weichem 30-ms-Fade-out erhöht (keine gekappten Endsilben mehr wie „weit-“).
4. **Deutsche Abkürzungen & Sprachreinheit (`performance.py`, `app.py`):** Abkürzungen wie „St. Pauli“, „z. B.“, „Dr.“ lösen keinen Satz-Split mehr aus; Qwen4-Sampling leicht beruhigt (`temperature=0.52`, `presence_penalty=0.15`) und englische Füllwörter wie „Maybe“ explizit ausgeschlossen.

---

## 5. Produktiv umgesetzte Änderungen (Live)

| Datei | Wesentliche Änderungen |
| --- | --- |
| `codec_continuity.py` | `PRIME_FRAMES` von `8` auf `12` (0,96 s Codec-Kontext-Priming für glattere Übergänge). |
| `voice_context.py` | `CONTINUATION_TAKES = 4`, `CONTINUATION_FRAMES = 175`, dynamisches Gesamtlimit `TOTAL_ASSISTANT_MAX_FRAMES = 250` in `assistant_prefix(next_frames=...)`; `replace_script_durations()` skaliert vergangene `SCRIPT`-Dauern auf die reale Codec-Länge; speichert `first_anchor` (Turn-Anfang) und `turn_rms_db`. |
| `performance.py` | Deutsche `DIRECTION`-Regie gegen `[neutral]↔[warm]`-Pingpong und Fremdwort-Leaks; `PerformanceStream` trennt nicht mehr an Kommas ab 62 Zeichen (nur echte Endlossätze ab 175+ Zeichen) und schützt deutsche Abkürzungen (`St.`, `Dr.`, `Nr.`, `z. B.` usw.); `coalesce_pieces(..., max_words=30, max_sentences=2)`; Guide-konforme 3-Tupel-`STYLES` `(general, first_cue, cont_cue)`; LoRA-kalibrierte `LARGE_CFG` (`neutral=1.0`, `warm=1.0`, `amused=1.6`, `angry=2.6`, `shout=2.2`, `sad=2.0`, `relieved=2.2`, `whisper=2.0`); stil- & kompositumkalibrierte `estimate_duration()`; satzweise `SCRIPT`-Zeilen in `prompts(..., is_continuation=...)`. |
| `chorus.py` | `ChorusScorer.selection_key` priorisiert Sprecher-/Kontinuitäts-Reward vor reiner Wortgeschwindigkeit; `merge_german_compounds()` + `aligned_progress()` (kompositum- und ASR-robust, Wort-0-Schutz `start_s = 0.0`); `SpeakerQuality.score()` kombiniert Referenz (`0.30`) + Vorgänger-Take (`0.45`) + `first_anchor` (`0.25`) plus sanfte RMS-/Centroid-Glättungsstrafe; `SmoothOrderedCommitter` (25-ms-Startfade, `+0.04 s` Streaming-Puffer, `+0.65 s` Tail-Reserve mit 30-ms-Endfade); `CHORUS_TEMPERATURE = 0.72`, `STOP_TEMPERATURE = 0.25`. |
| `speech.py` | Übergibt `is_continuation`, `next_frames`, `first_anchor`; kausaler Pegel-Stabilisator `_level_callback` (`±2.5 dB` bei gleichem Stil ohne Latenz); sauberer Chorus-Suffix-Fallback über `recent_voice + codec_prefix` ohne Prefix-Überlauf; robuste Stille-Erkennung & Retry in `complete_direct`; Direct-Large-1.7-Temperatur `0.70`; erweiterter Chorus-Warmup (`warm`, `angry`, `shout`). |
| `app.py` | Qwen4-Sampling `max_tokens=280`, `temperature=0.52`, `top_p=0.85`, `top_k=20`, `min_p=0.05`, `presence_penalty=0.15`; opportunistisches Queue-Koaleszieren ab Take 2 in `speak()` (Take 1 startet sofort für minimale TTFA; bereits fertige Folgesätze desselben Stils werden bis 30 Wörter / 2 Sätze verlustfrei zusammengefasst). |
| `tts_completion.py` | `merge_compound_words()` + alignment-tolerante Prefix-Erkennung für längere Takes (`len(target) >= 6`). |
| `voice_study/test_voice_continuity.py` | 6 neue Regressionstests (insgesamt 10 Unit-Tests mit `test_tts_completion.py`, alle `OK`). |

---

## 6. Live-Verifikation (End-to-End nach Deployment)

### A. 8-Szenarien-Live-Benchmark (`consistency-study/live_after_v2/live_after_v2.json`)

| Szenario | Dauer | TTFA | WER | Tail | Max-Stille | FB | Unver | Cont | AdjMed | AdjMin | dB-Max | Stile | Hör-Rubrik |
| --- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | :---: |
| `01_llm_story_5s` | 44.3 s | 1389 ms | **0.029** | OK | 0.6 s | 1 | **0** | 3 | 0.887 | 0.707 | 4.94 | `warm->warm` | **4.6 / 5** |
| `02_llm_explain_5s` | 43.1 s | 737 ms | **0.021** | OK | 0.8 s | 1 | **0** | 3 | 0.891 | 0.724 | 5.65 | `neutral->neutral` | **4.7 / 5** |
| `03_llm_warm_support` | 29.6 s | 1062 ms | **0.000** | OK | 1.4 s | **0** | **0** | 2 | 0.915 | 0.480 | 1.81 | `warm->warm` | **4.9 / 5** |
| `04_fixed_5s_neutral` | 30.1 s | 845 ms | **0.000** | OK | 0.8 s | **0** | **0** | 1 | 0.884 | 0.739 | 3.07 | `warm->warm` | **5.0 / 5** |
| `05_llm_multi_mood` | 46.9 s | 732 ms | 0.060 | OK | 0.6 s | 1 | **0** | 1 | 0.869 | 0.760 | 3.04 | `neutral->amused` | **4.6 / 5** |
| `06_live_shout_recover` | 15.1 s | 527 ms | **0.036** | OK | 0.4 s | **0** | **0** | 2 | 0.720 | 0.619 | 4.54 | `warm->relieved` | **4.9 / 5** |
| `07_live_tongue_twister` | 13.8 s | 827 ms | 0.087 | OK | 0.8 s | 1 | **0** | 0 | 0.853 | 0.699 | 2.58 | `warm->warm` | **4.3 / 5** |
| `08_live_sad_kuschel` | 15.2 s | 680 ms | **0.000** | OK | 1.4 s | **0** | **0** | 0 | 0.881 | 0.815 | 2.24 | `sad->sad` | **5.0 / 5** |

**Ergebnis:** **0/8 unverifizierte Takes**, **8/8 vollständige Endungen**, **0 lange Stille-Lücken**, **kein einziger Sprach-Leak** (100 % sauberes Deutsch), und alle kritischen Szenen (`04_fixed_5s_neutral`, `06_live_shout_recover` inkl. komplettem „Alle raus hier!“ und „weiter“, `08_live_sad_kuschel` inkl. „Kuschelroboter bin“ und „enttäuschen möchte“) klingen wie aus einem Guss.

### B. Offizielle Regressions-Suite gegen Live-Server (`127.0.0.1:8080`)

| Prüfung | Ergebnis | Vorher → Nachher |
| --- | --- | --- |
| `unittest` (`test_tts_completion`, `test_voice_continuity`) | **10/10 OK** (0.046 s) | 5 → 10 Tests bestanden |
| `voice_study/check_joins.py` (`live_joins_v2/`) | **BESTANDEN** (0 Fallbacks, 665 / 959 ms TTFA) | Satzübergang-Median `0.506 → 0.525`, **schwächster Satzübergang `0.253 → 0.466` (+0.213!)**, **Cross-Turn `0.365 → 0.491` (+0.126!)** |
| `voice_study/check_delivery.py` | **4/4 BESTANDEN** | `neutral→neutral`, `neutral→neutral`, `angry→angry`, `neutral→neutral` (kein `[neutral]→[warm]`-Pingpong mehr!) |
| `verify_performance.py --repeats 1` | **9/9 BESTANDEN** | `small_rl` (4/4) + `large17` (5/5: `anger 476 ms`, `laugh 740 ms`, `neutral 557 ms`, `adopt_me 664 ms`, `shout 630 ms`) |
| `qwen_client.py --capabilities` | **BESTANDEN** | Text + Bild + Video aktiv |
| Live-Spracheingabe + Barge-in (`ws://127.0.0.1:8080/ws`) | **BESTANDEN** | `first_pcm_after_send = 215 ms`, Barge-in `1124 ms` |
| Öffentlicher Tunnel (`https://affect-fathers-watershed-dui.trycloudflare.com/health`) | **`ready: true`** | `chorus_search_streams: 4`, `tts_script_window: 4`, `chorus_reward: speaker_wer` |

*(Hinweis: `smoke.py` wartet im Enrollment-Vorschritt auf 8 s Audio aus `espeak-ng`, während Enrollment auf diesem Host deaktiviert ist (`enrollment_required: false`); Spracheingabe und Barge-in selbst wurden direkt per WebSocket erfolgreich verifiziert.)*

---

## 7. Backup auf `/mnt/block-storage`

Alle ursprünglichen Dateien, Systemd-Drop-ins, `/mnt/data` sowie der vollständige finale Stand von `/root/voice-assistant` inkl. aller Änderungen und dieses Berichts sind auf der Block-Storage-Partition gesichert:

- `/mnt/block-storage/backups/voice-assistant-full/` — vollständiger Spiegel von `/root/voice-assistant` (inkl. finaler Änderungen & `VOICE_CONSISTENCY_REPORT.md`)
- `/mnt/block-storage/backups/pre-change-code-2026-12-06/` — Code-Snapshot unmittelbar vor Beginn dieser Optimierung
- `/mnt/block-storage/backups/systemd-dropins/` — Sicherung der `robby-web.service.d`-Drop-ins (`/etc` & `/run`)
- `/mnt/block-storage/backups/mnt-data/` — Sicherung von `/mnt/data`
- `/mnt/block-storage/humaneness/consistency-study/` — alle Such-Skripte, JSON-Auswertungen und WAV-Aufnahmen (`baseline/`, `round1/`, `round2/`, `round3/`, `live_after/`, `live_after_v2/`, `live_after_v3_lora2/`, `live_joins_v2/`, `live_joins_v3_lora2/`)
- `/mnt/block-storage/humaneness/thorsten-study-v2/` — v2-Korpus (3.598 neue Takes), ASR- & Dual-Speaker-Filter, SFT-v2-Adapter (`epoch-1..4`), Speech-DPO-Paare (`dpo/pairs.jsonl`) & DPO-Adapter (`dpo-epoch-1..3`)

---

## 8. Nachtrag (7. Dez. 2026): Thorsten-LoRA v2 (SFT-Weitertraining + Speech-DPO)

Auf Basis der oben entwickelten Rezeptur wurde der Thorsten-LoRA im separaten Studienverzeichnis `/mnt/block-storage/humaneness/thorsten-study-v2/` deutlich ausgebaut und weitertrainiert (`thorsten-study/` v1 blieb unberührt):

1. **Neuer v2-Korpus & Filterung (`build_v2_scripts.py`, `render_v2.py`, `select_v2.py`):**
   - **3.598 neue idiomatische Skripte** via Qwen4 (`2.190 de`, `820 en`, `196 fr`, `196 nl`, `196 es`, darunter **870 2-Satz-Kontinuitätsblöcke** und alle 9 Live-Stile) — statt v1s grammatikalisch fehlerhaften Schablonen.
   - Gerendert mit **Large 1.7 + LoRA v1 Bootstrap**, `temp=0.72`, Close-Mic-Kontinuitäts-Prompts und moderaten CFGs (`1.0–2.6` statt v1 `4.0–5.0`).
   - Kombiniert mit v1 (6.398 Pool) → **Parakeet-Ultra-WER-Filter (`WER ≤ 0.12`, vollständige Endungen)** + **Dual-Speaker-Ranking (`0.60 × Centroid + 0.40 × Referenz`)** → **3.365 Trainings-Takes (6,11 h Audio; 5,5× mehr Deutsch als v1; `mean_wer = 0.0054`; `mean_cos_ref = 0.2482`)**.
2. **4-Epochen-SFT-Weitertraining (`fit_v2.py`):**
   - Direkt ab `v1/epoch-1.safetensors` weitertrainiert (`1.684 Updates`, `peak_lr=3e-5`, 50/50 `with-ref`/`no-ref`, skalierte reale Dauer-Tags) → `epoch-4.safetensors` erzielte `mean_loss = 2.7365`.
3. **Speech-DPO aus verworfenen Pool-Takes (`build_dpo_dataset.py`, `fit_dpo.py`):**
   - Alle 2.025 verworfenen Takes auf Sprecher-Drift (`cos_ref`), stil-aware **Intra-Sample-Sprünge** (Segment-Cosinus, dB- & Centroid-Sprünge innerhalb eines Samples) und ASR-Mängel analysiert; 3 frische Kandidaten pro Prompt mit `v2-epoch-4` erzeugt → **117 strenge Same-Prompt-DPO-Paare** (`mean_margin = 0.231`, `chosen_cos_ref 0.2582 vs. 0.1813`, `chosen_intra_cos 0.6859 vs. 0.6439`).
   - Längennormiertes Reference-Anchored DPO + NLL-Anker (`beta=2.5`, `nll_weight=0.20`, `peak_lr=8e-6`, 3 Epochen) → `dpo-epoch-2.safetensors` steigerte `no-ref pairwise` auf den neuen Bestwert **`0.3416`** (`+0.0485` vs. v1), deutsche Referenztreue auf **`0.3720`** und halbierte die Zungenbrecher-WER (`0.261 → 0.130`), neigte im nackten Direct-Modus (ohne Chorus) aber zu leicht früheren Stop-Head-Endungen.
4. **Live-Entscheidung & Verifikation (`v2-SFT-epoch-4` live auf `robby-web`):**
   - `v2-SFT-epoch-4` wurde als stabilster Allround-Sieger live geschaltet (`composed = 0.2377` vs. `v1: 0.2340`, 100 % vollständige Satzenden selbst ohne Chorus).
   - Live-Benchmark (`live_after_v3_lora2`): `04_fixed_5s_neutral` erreichte **`AdjMed 0.898` / `AdjMin 0.812`** (v1: `0.884 / 0.739`, `WER 0.000`, **5.0/5**), `03_llm_warm_support` **`AdjMin 0.689`** (v1: `0.480`, **+0.209**), `02_llm_explain_5s` **`dB-Max 2.38`** (v1: `5.65`, `WER 0.013`), `06_live_shout_recover` **`AdjMed 0.781`** (`531 ms` TTFA).
   - Alle drei LoRA-Meilensteine (`assets/loras/thorsten-v1/`, `assets/loras/thorsten-v2-sft/`, `assets/loras/thorsten-v2-dpo/`) sind im GitHub-Repo `roboteur-research/robby-voice-assistant` sowie auf `/mnt/block-storage/backups/` gesichert.

---

## 9. Nachtrag Phase 3 (2026-12-07): Non-VC Härtung, 8,86s-Referenz, Prefix-SFT v3 & 3-Achsen-Joint-DPO

Um verbleibende Take-zu-Take-Stimmsprünge **ohne Voice Conversion** (`ROBBY_PRELOAD_CONVERTER=0`, `ROBBY_CONVERTER_DEFAULT=0`) auszumerzen, wurden Architektur, Referenz-Audio und LoRA-Training gezielt weiterentwickelt:

1. **Beseitigung des Dual-Reference-Chimären-Bugs & Chorus-Härtung:**
   - `recent_voice` wird bei vorhandener Referenz nicht mehr an `reference` angehängt (`voice_context.py`, `speech.py`); `CONTINUATION_FRAMES=185`, `TOTAL_ASSISTANT_MAX_FRAMES=275` und Satz-Coalescing `max_words=26 / max_sentences=2` (`app.py`, `performance.py`) halten Take 2–5 durchgängig im `AssistantPrefix`.
   - `chorus.py` nutzt jetzt `CHORUS_CALM_TEMPERATURE=0.66`, F0-Pitch-Sprung- (> 1,8 st) und Intra-Take-Drift-Strafen (erste 2 s vs. letzte 2 s), einen Session-Anker (`tts_session_anchor`) sowie tolerantes Endwort-Matching gegen unnötige 1-Wort-Fallbacks.
2. **8,86s normalisierte Original-Thorsten-Referenz (`assets/thorsten-reference-8s.wav`):**
   - Ersatz der grenzwertig kurzen 5,18s-Referenz (64 Frames, `-22.7 dBFS`) durch eine `-17 LUFS / -1 dBTP` normalisierte 8,86s-Originalaufnahme (110 Frames) steigerte im direkten A/B-Test `turn1 adj_min` von `0.0561` auf **`0.8137`** (`0` statt `2` Fallbacks) und `cross_turn_cos` von `0.6820` auf **`0.8301`** (+0.148).
3. **Thorsten LoRA v3 (`fit_v3_prefix.py`, `fit_dpo_stopmasked.py`, `fit_dpo_full_v3.py`, `evaluate_v3.py`):**
   - **`v3-prefix-epoch-2` (Prefix-Conditioned SFT auf 1.400 Single + 1.200 `AssistantPrefix`-Paaren, LIVE):** **`0.000` WER** sowohl auf With-Ref als auch No-Ref Holdout, **0 Extra-Wörter**, höchste Referenztreue (`ref8s=0.1881`), bestes `shout_recover` (`adj_min=0.2475`, `WER=0.0`) und vollständiges `sad_kuschel` (`WER=0.0`, `ref8s=0.2275`).
   - **`v3-joint-dpo-epoch-1` (3-Achsen-Joint-DPO: 117 Speaker + 130 Anti-Cutoff + 130 Anti-Babble):** Massiver Schub bei langer Fortsetzungs-Konsistenz (`story_5s_warm adj_min=0.6262`, `ref8s=0.3749`), aber ohne Chorus noch leichter Endwort-Verlust bei sehr leisem Flüstern (`sad_kuschel`). Epoche 2 übersteuerte `anti_cutoff` (`11` Extra-Wörter).
4. **Live-Gesamtergebnis (`live_after_v4` & `live_joins_v4`, `v3-prefix-epoch-2` + `thorsten-reference-8s`, ohne VC):**
   - **8/8 `Tail=OK`, 0 `Unv`**, **Mean WER `0.0113`** (-63 % vs. v2/v3), **Chorus-Fallbacks `3`** (v3: `8`), **Non-Shout `AdjMin` Mittelwert `0.748` / Minimum `0.661`** (+0.181 seit v1), `04_fixed_5s_neutral` **`AdjMed 0.903 / AllMin 0.519 / WER 0.000 / 0 FB`**, `check_joins.py sentence_join median 0.538` (`0 FB`), `check_delivery.py 4/4 OK`.
   - Alle v3-Artefakte (`assets/thorsten-reference-8s.wav`, `assets/loras/thorsten-v3-prefix/v3-prefix-epoch-2.safetensors`, `assets/loras/thorsten-v3-joint-dpo/v3-joint-dpo-epoch-1.safetensors`) sind im GitHub-Repo `roboteur-research/robby-voice-assistant` und auf `/mnt/block-storage/backups/` gesichert.
