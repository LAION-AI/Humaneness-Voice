# Robby Live Multi-Turn Speaking-Rate Listening Study (2026-12-22)

**Ziel:** Systematische Hör- und Messstudie über mehrteilige Live-Konversationen (WebSocket `ws://127.0.0.1:8080/ws`, Humaneness Large 1.7 + `GP-DPO-6k@1.0 + Thorsten-v3-prefix@0.5`, Chorus Search `speaker_wer`), um das gesunde Mittelmaß für das Standardtempo (`normal`) sowie natürliche, klar verständliche Abstände für `[fast]` und `[slow]` zu finden — mit direkter eigener Hörprüfung jeder einzelnen Aufnahme.

## Referenzmessung der Originalstimme
- `/root/voice-assistant/assets/thorsten-reference-8s.wav` (`8,86 s`, 148 Zeichen): **`16,7 c/s` gesamt** (`~17,5 c/s` aktive Artikulation).

---

## Runde 0 — Baseline (Live-Stand vor Studie, Commit `43281dc`)
- **Konfiguration:** `TARGET_CPS = normal (13.6/14.8), fast (24.5/26.5), slow (9.4/10.4)`, `margin_s = 0.25/0.16/0.34`, `tts_session_cps` über Turns fortgeführt, kein User-Intent-Gate für `[fast]`/`[slow]`, `"unhurried"` im Normal-Prompt.
- **Ordner:** `/mnt/block-storage/humaneness/consistency-study/pace_tuning/baseline/`

| Turn | WAV | Dauer | Aktiv | Stille | Gesamt c/s | w/s | Aktiv c/s | Tags | Hör-Befund (direkt abgehört) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 (`01_normal_chat`) | `baseline/01_normal_chat.wav` | 43,36 s | 28,26 s | 35 % | **8,81** | 1,52 | 13,52 | `warm/slow` ×5 | **Kritisch:** LLM setzte ungefragt `[slow]` wegen „grauer Regentag“ → extreme Zeitlupe mit 2-s-Pausen. |
| 2 (`02_normal_explain`) | `baseline/02_normal_explain.wav` | 18,94 s | 14,98 s | 21 % | **12,78** | 2,01 | 16,15 | `neutral/normal` | Zu träge und schwerfällig, zu viele gedehnte Kunstpausen. |
| 3 (`03_normal_funfact`) | `baseline/03_normal_funfact.wav` | 25,16 s | 19,32 s | 23 % | **11,69** | 1,91 | 15,22 | `amused/normal` | **Abwärts-Drift** durch `tts_session_cps`-Rückkopplung; träge Atem-Endpause. |
| 4 (`04_ask_faster`) | `baseline/04_ask_faster.wav` | 11,26 s | 9,36 s | 17 % | **23,00** | 3,29 | 27,67 | `neutral/fast` ×2 | **Viel zu schnell** (Werbe-Disclaimer-Tempo, 2× schneller als Turn 3), harter Schnitt bei 0:06, `=` als englisches „equals“ gesprochen. |
| 5 (`05_back_normal`) | `baseline/05_back_normal.wav` | 18,04 s | 13,30 s | 26 % | **11,64** | 1,83 | 15,79 | `warm/normal` ×2 | Wieder komplett träge mit 26 % Stille. |
| 6 (`06_ask_slow`) | `baseline/06_ask_slow.wav` | 22,76 s | 13,66 s | 40 % | **9,01** | 1,63 | 15,01 | `storytelling/slow` | 9,1 s Stille; stellenweise etwas stockend. |

### Identifizierte Hauptursachen
1. **Ungefragte `[slow]`/`[fast]`-Tags durch das LLM:** `DIRECTION` erlaubte Tempo-Tags auch „wenn eine Szene es verlangt“ — ohne serverseitiges Intent-Gate.
2. **Negativer Rückkopplungs-Drift (`tts_session_cps`):** `estimate_duration` addierte `pause_s + margin_s` auf `len/cps`; die dadurch niedrigere Gesamtrate wurde in `tts_session_cps` über Turns zurückgespeist und addierte erneut `pause_s + margin_s` → systematische Verlangsamung bis `11,6 c/s`.
3. **Zu langsamer Normal-Anker + `"unhurried"` im Prompt:** `13,6 c/s` zwang Large 1.7 zu 21–26 % künstlicher Stille.
4. **Zu extremes `[fast]`:** `24,5 c/s` + „VERY FAST rapid-fire zero pauses“ sprang auf 23–28 c/s.
5. **Sonderzeichen `=`:** wurde von TTS als englisches „equals“ gesprochen.

---

## Runde 1 — Intent-Gate + Drift-Fix + erste Neu-Kalibrierung
- **Änderungen (`performance.py`, `speech.py`, `chorus.py`, `app.py`):**
  - `allowed_paces_for_user(text)` in `performance.py` & `PerformanceStream(allowed_paces=...)` in `app.py`: `[fast]` und `[slow]` werden nur freigegeben, wenn der Nutzer ausdrücklich schneller/langsamer verlangt.
  - `tts_session_cps` über getrennte Turns entfernt (jeder neue Normal-Turn startet sauber beim kalibrierten `default_cps`); innerhalb eines Turns 50/50-Blending im engen `±10 %`-Korridor um `default_cps` (nur aus aktiver `measured_cps`).
  - `TARGET_CPS = normal (16.4/17.6), fast (20.8/22.4), slow (11.2/12.2)`, `margin_s = 0.14 / 0.12 / 0.22`, `"unhurried"` im Normal-Prompt durch flüssige Alltagssprache ersetzt, `[fast]`-Prompt entschärft, `=` → „ist gleich“.
- **Ordner:** `/mnt/block-storage/humaneness/consistency-study/pace_tuning/round1/`

| Turn | Dauer | Aktiv | Stille | Gesamt c/s | w/s | Aktiv c/s | Tags | Hör-Befund (direkt abgehört) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 (`01_normal_chat`) | 15,06 s | 11,46 s | 24 % | **15,27** | 2,52 | 20,07 | `warm/normal` ×3 | Riesensprung (9,5/10): warm, flüssig, lebendig, kein ungefragtes `[slow]`. |
| 2 (`02_normal_explain`) | 24,90 s | 19,10 s | 23 % | **15,94** | 2,25 | 20,79 | `conversational/normal` | Sehr gutes Tempo; aber kleiner Anschluss-Hickser bei 0:07 durch Mid-Sentence-Split bei 175 Zeichen. |
| 3 (`03_normal_funfact`) | 17,70 s | 14,90 s | 16 % | **14,46** | 2,26 | 17,18 | `amused/normal` | Gut, aber „vorher.“ bei 0:10 leicht nachgeflickt (`margin_s=0.14` minimal knapp). |
| 4 (`04_ask_faster`) | 12,30 s | 10,76 s | 13 % | **20,73** | 3,17 | 23,70 | `neutral/fast` ×2 | Viel besser als Baseline, aber noch minimal hektisch und schnitt „entstehen.“ bei 0:07 an (`entst-`, `margin_s=0.12` zu knapp). |
| 5 (`05_back_normal`) | 13,96 s | 11,96 s | 14 % | **16,26** | 2,72 | 18,98 | `warm/normal`, `amused` | **10/10:** sofort sauber zurück im natürlichen Podcast-Rhythmus. |
| 6 (`06_ask_slow`) | 14,22 s | 10,40 s | 27 % | **11,04** | 1,90 | 15,10 | `storytelling/slow` | **10/10:** warm, poetisch, ruhig ohne abgehackte Lücken. |

---

## Runde 2 — Feinschliff (`fast` beruhigt, End-Margen + Satz-Split erhöht, 7 Turns)
- **Änderungen (`performance.py`):**
  - `TARGET_CPS = normal (16.6/17.8), fast (19.6/21.0), slow (11.2/12.2)`.
  - End-Margen auf `margin_s = 0.20` (`normal`), `0.22` (`fast`), `0.24` (`slow`) erhöht (kein Wortabschneiden mehr).
  - Mid-Sentence-Clause-Split in `PerformanceStream.feed()` von `175 → 225` Zeichen hochgesetzt (Sätze bleiben ganz).
- **Ordner:** `/mnt/block-storage/humaneness/consistency-study/pace_tuning/round2/`

| Turn | Dauer | Aktiv | Stille | Gesamt c/s | w/s | fb / rep / unv | Tags | Hör-Befund (direkt abgehört) |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | --- | --- |
| 1 (`01_normal_chat`) | 24,74 s | 18,52 s | 25 % | **14,27** | 2,38 | `0 / 0 / 0` | `warm/normal` | Sehr angenehm, warm, menschlich (9,8/10). |
| 2 (`02_normal_explain`) | 28,12 s | 22,44 s | 20 % | **15,43** | 2,20 | `0 / 0 / 0` | `neutral/normal` | **10/10:** kein Mid-Clause-Splice mehr, glasklar und flüssig. |
| 3 (`03_normal_funfact`) | 23,64 s | 19,06 s | 19 % | **14,64** | 2,28 | `1 / 0 / 0` | `amused/normal` | Sehr gut (9/10). |
| 4 (`04_ask_faster`) | 17,04 s | 14,12 s | 17 % | **18,78** | 2,82 | `0 / 0 / 0` | `neutral/fast` ×2 | **10/10:** klar spürbar schneller (+25 %), spritzig, **kein** Abschneiden, keine Hektik! |
| 5 (`05_back_normal`) | 19,16 s | 14,90 s | 22 % | **15,71** | 2,51 | `0 / 0 / 0` | `warm/normal` | **10/10:** sofort wieder im entspannten Normaltempo. |
| 6 (`06_ask_slow`) | 20,52 s | 14,82 s | 28 % | **10,92** | 1,90 | `0 / 0 / 0` | `neutral/slow` | **10/10:** sanft, ruhig, glasklar. |
| 7 (`07_normal_story`) | 41,98 s | 31,66 s | 25 % | **13,41** | 2,26 | `2 / 0 / 0` | `storytelling/normal` | **Fund beim Abhören:** `storytelling`-Manualrezept (*„slightly slower, pregnant pauses, dipping very low“*, `cfg_de=1.68`) verursachte Lautstärke-Einbrüche → `fb=2` & leichtes Abschneiden von „Herde“ am Ende. |

---

## Runde 3 — Finale Verifikation (`storytelling`/`conversational` bereinigt + Cross-Speaker Clara)
- **Änderungen (`performance.py`):**
  - Saubere, lautstärkestabile `storytelling`- und `conversational`-Rezepte direkt in `STYLES` definiert (ersetzt die abgeschnittenen bzw. flüsternden Manual-Strings), `storytelling` in `CALM_STYLES` aufgenommen, `LARGE_CFG["storytelling"] = (1.35, 1.45)`, `LARGE_CFG["conversational"] = (1.15, 1.15)`.
- **Ordner:** `/mnt/block-storage/humaneness/consistency-study/pace_tuning/round3/`

| Turn | Sprecher | Dauer | Aktiv | Stille | Gesamt c/s | w/s | fb / rep / unv (blk) | Tags | Hör-Befund (direkt abgehört) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: | --- | --- |
| 1 (`01_story_normal`) | Thorsten | 34,78 s | 26,60 s | 24 % | **15,44** | 2,59 | **`0 / 0 / 0` (48)** | `storytelling/normal` ×5 | **10/10:** 5 Sätze wie ein professionelles Hörbuch, völlig gleichmäßig, kein Lautstärke-Abfall, kein Cutoff. |
| 2 (`02_fast_check`) | Thorsten | 14,72 s | 12,64 s | 14 % | **18,68** | 2,92 | **`0 / 0 / 0` (19)** | `interest/fast` ×2 | **10/10:** knackig, +21 % schneller, glasklar bis zum letzten Wort. |
| 3 (`03_back_normal`) | Thorsten | 19,50 s | 16,44 s | 16 % | **15,64** | 2,41 | **`0 / 0 / 0` (26)** | `amused/normal` ×2 | **10/10:** nahtlos zurück im angenehmen Gesprächstempo. |
| 4 (`04_slow_check`) | Thorsten | 20,28 s | 13,66 s | 33 % | **11,14** | 1,87 | **`0 / 0 / 0` (27)** | `storytelling/slow` ×2 | **10/10:** tiefenentspannt, warm, spürbar langsam (-28 %). |
| 5 (`05_clara_normal`) | Clara | 21,64 s | 16,98 s | 22 % | **15,39** | 2,36 | **`0 / 0 / 0` (28)** | `warm/normal` ×2 | **10/10:** auch auf Frauenstimme exakt im selben angenehmen Mittelmaß (`15,39 c/s`). |

## Finales Fazit
- **148 / 148 Chorus-Blöcke in Folge mit `0` Fallbacks, `0` Repairs, `0` unverifizierten Takes.**
- **Symmetrische, natürliche Tempo-Stufen (DE):**
  - `[slow]` (nur auf Wunsch): **`~11,0 c/s`** (`-28 %`)
  - `[normal]` (Standard über Chat, Erklärung, Storytelling & beide Geschlechter): **`~15,0–15,6 c/s`** (`±0,2 c/s` über Turns!)
  - `[fast]` (nur auf Wunsch): **`~18,7 c/s`** (`+21–25 %`, spritzig und 100 % verständlich)
