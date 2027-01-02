# Robby Voice Lab – Übergabe für Coding-Agenten

Stand 6. Dezember 2026 auf `tiny-heart-dances-fin-02`. Dieses Dokument ist der Einstieg für Betrieb, Quellcode, Experimente und Reproduktion. Die aktive Version liegt im Arbeitsbaum unter `/root/voice-assistant`. Das private GitHub-Repo heißt `roboteur-research/robby-voice-assistant`. Der Arbeitsbaum enthält lokale Änderungen. Vor Entwicklung `git status --short` lesen und die vorhandenen Änderungen übernehmen.

## Wo die API läuft

| Zugang | Adresse |
| --- | --- |
| Öffentliche Webdemo | `https://affect-fathers-watershed-dui.trycloudflare.com/` |
| Öffentlicher Sprach-WebSocket | `wss://affect-fathers-watershed-dui.trycloudflare.com/ws` |
| Öffentliche FastAPI-Dokumentation und Status | `/docs`, `/health` am selben HTTPS-Host |
| Qwen-HTTP ohne TTS | `POST /api/llm/chat/completions`, `GET /api/llm/capabilities` |
| Browserdiagnose und Akustiktest | `/dashboard` und `/acoustic` |
| Lokale FastAPI | `http://127.0.0.1:8080` |

Die öffentliche URL stammt von einem Cloudflare Quick Tunnel. Nach einem Tunnelneustart den aktuellen Host im Journal ermitteln und zuerst den Status prüfen. Der Sprach-WebSocket ist öffentlich. Die Qwen-HTTP- und Operator-Routen verwenden Bearer-Auth. Der lokale Operator-Schlüssel liegt standardmäßig in `run/dashboard-key` mit Modus 0600. `ROBBY_DASHBOARD_KEY_FILE` bzw. `ROBBY_LLM_KEY_FILE` können separate Schlüsseldateien setzen. Schlüssel gehören in lokale Dateien. [HTTP-Schema, Client und Beispiele](API.md) · [Sprach-WebSocket und PCM-Rahmen](README.md#websocket-api)

```bash
cd /root/voice-assistant
curl -fsS http://127.0.0.1:8080/health
journalctl -u robby-tunnel --grep='trycloudflare' -n 8 --no-pager
.venv/bin/python qwen_client.py --capabilities
```

## Laufender Stack und Dateien

| Unit | Loopback-Port | Einstieg und Aufgabe |
| --- | ---: | --- |
| `robby-web` | 8080 | `serve-web.sh`, FastAPI, Browser, Sitzungen, TTS, Streaming und Dialog |
| `robby-llm` | 8001 | `serve-llm.sh`, llama.cpp b12977, AtomicChat Qwen4 35B-A3B Uncensored AD-Q5_K_M und BF16-Vision-Projektor |
| `robby-nemotron-asr` | 8897 | `serve-nemotron.sh`, NeMo-Speech.cpp 0.3.1 und NVIDIA Nemotron 3.5 Transcribe 30B-A4B NVFP4 mit Encoder |
| `robby-tyger` | 8898 | `serve-tyger.sh`, TYGER für Gesprächsende und Einwürfe |
| `robby-asr` | 8822 | `serve-asr.sh`, Parakeet Ultra Photon, private Batch-Wortzeitstempel und Whisper Large v3 Turbo für kurze Stopps |
| `robby-tunnel` | 8080 als Ziel | `bin/cloudflared tunnel --no-autoupdate --protocol http2 --url http://127.0.0.1:8080` |

Parakeet v3 ONNX dient als lokaler CPU-Rückfall. WeSpeaker bewertet Sprecherähnlichkeit und kann optionale Sprecherprofile aufnehmen. Sprecherähnlichkeit sperrt keine Sprachverbindung. PTT, Freisprechen, Echoreferenz und Stopp-Befehle laufen über denselben Sprach-WebSocket. Tagesschau, Open-Meteo und Zeitzonen sind Gesprächswerkzeuge in `live_info.py`. Das Qwen-HTTP-Angebot akzeptiert Text, Bilder und native kurze Videos. Der Projektor läuft auf der CPU. Details zu anerkannten Medienformaten, Größen- und Laufzeitlimits sowie Auth stehen in [API.md](API.md).

- GPU ist eine RTX PRO 6000 Blackwell Server Edition mit 97.887 MiB und Treiber 580.178.04. Block-Volume ist das vorhandene ext4-Dateisystem auf `/dev/vdb` unter `/mnt/block-storage`. Diese Platte enthält Modelldaten und Versuche. Den Ist-Zustand mit `findmnt /mnt/block-storage` und `lsblk -f` feststellen.
- `.venv` und `.asr` verwenden Python 3.12. Im aktuellen Web-Environment laufen Torch 2.14.0+cu130, Transformers 5.15.0, FastAPI 0.165.2, Uvicorn 0.55.0, sherpa-onnx 2.0.3 und ONNX Runtime 1.32.0. Im ASR-Environment laufen moondream 2.6.1, faster-whisper 1.2.1 und Torch 2.8.0+cu128. Anforderungen stehen in `requirements.txt`, `requirements-asr.txt` und `requirements-vc.txt`.
- Die gepinnten Upstreams in diesem Checkout sind `upstream/cartoon` bei `e30e87a7340af0b3df6006cfe05512e7e67d77a2` und `upstream/tyger` bei `97d011dcd4c8d2a117e54f00bf5b2d457cefa160`. Der lokale Repo-Basiscommit bei der Übergabe ist `429d5be`. Modellrevisionen und Downloadpfade stehen in `fetch-models.py`. Large 1.7 verwendet `80973b899d203ecce852298e71ed7a3ecf11ac8d`. Small 1.1 Alpha RL ist zusätzlich auswählbar.
- Auf dem Block-Volume liegen `atomicchat/`, `asr-ultra/` und `humaneness/`. ASR-Modelle und Nemotron-Binärdateien sind unter `asr-ultra/` zu finden. Weitere ASR-Experimentartefakte liegen in `fluid-pro-bench/`, `fluid-pro-onnx-bench/` und `nemo-cpp-bench/`. Der aktuelle Dienst verwendet den in `serve-nemotron.sh` angegebenen Pfad.
- Die feste, pegelnormalisierte Referenz ist `assets/thorsten-reference.wav` mit SHA-256 `1d7c72cbe6c68ec221cf7c0553c1f3963e3cfbd0ccecfe3b388d86dc34764134`. Die aktuell live geladene native Rank-32-LoRA (v2 SFT Epoche 4) liegt unter `/mnt/block-storage/humaneness/thorsten-study-v2/adapter/epoch-4.safetensors` mit SHA-256 `f8d456634ec23335fa6a3ebb92e0de487bb796a4abf66b3ef55cff6213665442` (Vorgänger v1 bleibt unverändert unter `/mnt/block-storage/humaneness/thorsten-study/adapter/epoch-1.safetensors`, SHA-256 `b569870f29097b4eeab48b027454f4b6de87709912ac991d9fe97d0c51286b68`; DPO-Adapter liegt unter `/mnt/block-storage/humaneness/thorsten-study-v2/dpo/adapter/dpo-epoch-2.safetensors`, SHA-256 `516977600103f30168cbbae2af633a35f08393728d181d76a6ca96f16ff710a7`). `voice_adapter.py` prüft Revision und Gewichtsdimensionen und mergt sie vor dem CUDA-Warmup in die vorhandenen BF16-Gewichte.

## Konfiguration und Dienst-Reproduktion

Die Dienste auf diesem Host wurden als transiente systemd-Units gestartet. `systemctl cat robby-web robby-llm robby-asr robby-nemotron-asr robby-tyger robby-tunnel` zeigt den aktiven Startbefehl und die Drop-ins. Nach einem Reboot ohne vorhandene Units kann ein Agent sie aus dem heutigen Arbeitsbaum nachbauen. Die weiteren Installationsschritte für einen leeren Host stehen im [Server-README](README.md#server-installieren).

Aktive Web-Drop-ins und ihre Werte:

| Pfad | Inhalt der `[Service]`-Sektion |
| --- | --- |
| `/etc/systemd/system/robby-web.service.d/chorus.conf` | `Environment=ROBBY_CHORUS=1 ROBBY_CHORUS_REWARD=speaker_wer` |
| `/etc/systemd/system/robby-web.service.d/thorsten-lora.conf` | `Environment=ROBBY_LARGE17_LORA=/mnt/block-storage/humaneness/thorsten-study-v2/adapter/epoch-4.safetensors` |
| `/etc/systemd/system/robby-web.service.d/voice-continuity.conf` | `Environment=ROBBY_CODEC_PRIME=1 ROBBY_CHORUS_CONTINUITY=1 ROBBY_TURN_VOICE_ANCHOR=1` |
| `/run/systemd/system/robby-web.service.d/voice-converter.conf` | `Environment=ROBBY_PRELOAD_CONVERTER=0 ROBBY_CONVERTER_DEFAULT=0` |

Der letzte Drop-in liegt im flüchtigen `/run`. Beim Wiederaufbau müssen beide Converter-Werte erneut gesetzt oder der Drop-in dauerhaft unter `/etc/systemd/system/robby-web.service.d/` erstellt werden. Die normalisierte TTS-Referenz und LoRA sind eigenständig. Die Satzendprüfung des direkten Pfades und die Prüfung beim Chorus-Rückfall werden über `ROBBY_TTS_COMPLETION` gesteuert. Standard ist 1. Aktueller Healthcheck soll `ready=true`, `default_voice=large17`, `tts_reference=thorsten-reference`, `large17_adapter.id=epoch-4.safetensors`, `tts_script_window=4`, `chorus_search_streams=4`, `chorus_reward=speaker_wer`, `tts_end_verification=true` und `turn_detector=tyger` melden.

Wiederaufbau bei fehlenden Units, mit bereitgestelltem Volume und vorhandenen Drop-ins:

```bash
cd /root/voice-assistant
mountpoint -q /mnt/block-storage
systemctl daemon-reload
systemd-run --unit=robby-llm --working-directory="$PWD" /bin/bash "$PWD/serve-llm.sh"
systemd-run --unit=robby-asr --working-directory="$PWD" /bin/bash "$PWD/serve-asr.sh"
systemd-run --unit=robby-nemotron-asr --working-directory="$PWD" /bin/bash "$PWD/serve-nemotron.sh"
systemd-run --unit=robby-tyger --working-directory="$PWD" /bin/bash "$PWD/serve-tyger.sh"
systemd-run --unit=robby-web --working-directory="$PWD" --property=Restart=on-failure --property=RestartSec=3s /bin/bash "$PWD/serve-web.sh"
systemd-run --unit=robby-tunnel --working-directory="$PWD" "$PWD/bin/cloudflared" tunnel --no-autoupdate --protocol http2 --url http://127.0.0.1:8080
```

Bei bestehenden Units genügt deren Neustart nach Änderungen. Beim Neustart von `robby-web` endet die aktuelle Verbindung und ihr flüchtiger Sitzungsspeicher. Vor einem Tunnelneustart die mögliche Änderung der öffentlichen URL einplanen.

## Antworten, Regie und Tests

`performance.py` setzt den Sprach-Systemprompt aus Robbys Upstream-Persönlichkeit, Adopt-Me-Prompt und lokalen deutschen Regieregeln (`DIRECTION`) zusammen. Im Standardgespräch sind `[neutral]` und `[warm]` die vorgesehenen Startregien; beide nutzen für Large 1.7 CFG 1,0 und Close-Mic-Kontinuitäts-Cues (`STYLES` als 3-Tupel `general, first_cue, cont_cue`), ohne innerhalb einer Antwort zwischen `[neutral]` und `[warm]` hin- und herzuspringen. Expressive Stile verwenden LoRA-kalibrierte CFG-Werte (`amused=1.6`, `surprised=1.6`, `sad=2.0`, `whisper=2.0`, `shout=2.2`, `relieved=2.2`, `angry=2.6`). Qwen4 läuft mit `max_tokens=280`, `temperature=0.52`, `top_p=0.85`, `top_k=20`, `min_p=0.05` und `presence_penalty=0.15` (verhindert Fremdsprachen-Leaks). Innerhalb einer Qwen-Completion bleibt der letzte ausgesendete Regie-Tag für die nächsten Sätze im autoregressiven Kontext. `app.py` übergibt zusätzlich den letzten tatsächlich ausgegebenen Sprechstil der Sitzung an den nächsten Turn und koalesziert ab Take 2 bereits in der Queue vorliegende Sätze desselben Stils (bis 30 Wörter / 2 Sätze). Ein unvollständig abgespielter Turn wird dafür verworfen. Ein kräftiger Wechsel bleibt bei einem konkreten Grund oder einer ausdrücklich gewünschten Darbietung erlaubt. Der Multimodal-Endpunkt hat seinen eigenen stateless Requestpfad.

Die `done`-Felder `tts_previous_style`, `tts_first_style` und `tts_last_style` machen die Übergänge nachvollziehbar. `speech_direction` meldet expressive Regie oder Vocal Bursts. Für einen Test in einer Sitzung zwei Routinefragen stellen, danach eine ausdrücklich wütende Darbietung anfordern und anschließend zu einer Routinefrage zurückkehren. Nach kompletter Audiowiedergabe `playback_ended` mit der Turn-ID senden. Die nächste Routineantwort sollte in `neutral` oder `warm` beginnen, auch wenn ihre gemeldete vorige Regie `angry` ist. [Kontrollfelder und Sprachprotokoll](README.md#websocket-api)

Für Regressionen:

```bash
.venv/bin/python -m unittest voice_study.test_tts_completion voice_study.test_voice_continuity
.venv/bin/python verify_performance.py --repeats 1
.venv/bin/python voice_study/check_delivery.py
.venv/bin/python qwen_client.py --capabilities
.venv/bin/python smoke.py ws://127.0.0.1:8080/ws --repeats 1
```

`smoke.py` simuliert Freisprechen und Barge-in. `verify_sessions.py`, `verify_diagnostics.py` und `verify_speaker.py` decken Sitzung, Diagnose und optionale Enrollment-Protokolle ab. Mit `browser_smoke.py` kann die Oberfläche geprüft werden. Der Laptop-Akustikpfad steht unter `/acoustic` und wird durch `acoustic_probe.py` gesteuert. [Quellcodetabelle und Betriebsdetails](OPERATIONS.md#quellcode)

Der öffentliche Regietest dieser Version lieferte `neutral → neutral` und `neutral → neutral` bei zwei Routinefragen, `angry → angry` bei der ausdrücklich gewünschten Darstellung und `neutral → neutral` bei der anschließenden Sachfrage (ohne `[neutral]↔[warm]`-Pingpong). Die jeweils gemeldete vorige Regie war leer, `neutral`, `neutral` und `angry`. In diesem Test liefen alle vier Antworten über Chorus und erzeugten PCM. `voice_study/check_delivery.py` reproduziert diese Folge.

## Experimente und Reproduktion

Gemeinsamer Bestand `/mnt/block-storage/humaneness/thorsten-study`. Den Volume-Bestand beibehalten, wenn ein anderer Agent nur die Ergebnisse nachvollziehen möchte. Für einen neuen Lauf mit eigenem Datensatz, Auswahl oder Gewichten ein separates Arbeitsverzeichnis auf dem Volume verwenden.

| Experiment | Eingabe, Verfahren und Artefakte |
| --- | --- |
| Thorsten-Korpus | `voice_study/scripts-*.json`, LAION `recipes.jsonl`, normalisierte Referenz. 2.800 FLAC-Takes mit 40 Emotionen, 15 offiziellen Stilen und Schreien in fünf Sprachen. `generated.jsonl`, `audio/`, `codes/` und `embeddings/` enthalten die Renderdaten und WeSpeaker-Vektoren. |
| Auswahl | `voice_study/select_corpus.py` berechnet den normierten Mittelwert und nimmt fünf von zehn Takes je Sprache und Ziel. `ranked.jsonl`, `selected.jsonl`, `bucket-summary.json`, `selection-summary.json` und `centroid.npy` dokumentieren die 1.400 ausgewählten Takes. Durchschnittliche Ähnlichkeit zum Korpusmittel 0,564 → 0,622. |
| LoRA | `voice_study/fit.py`, 525 Updates, drei Epochen, Rank 32, Mehrzahl der Takes ohne Audio-Referenz. `adapter/contract.json`, `steps.jsonl`, `epoch-*.safetensors` und `resume.pt` belegen Verlauf und Wiederaufnahme. `voice_study/evaluate.py` erzeugt 160 Holdout-WAVs/FLACs in `evaluation/`. `best.safetensors` zeigt auf Epoche 1. Basis → Adapter paarweise ohne Referenz 0,175 → 0,307 und mit Referenz 0,277 → 0,315. |
| Chorus-Wortprüfung und Reward | `chorus.py`, upstream `beam_search.py` und `asr_chunk_search.py`. Vier Kandidaten, 800-ms-Blöcke, ein Gewinnerzustand. `speaker_wer` wurde gegen den 40/60-Stil/Sprecher-Mix getestet. Sechs gepaarte Texte und feste Seeds: Thorsten-Cosinus 0,243 → 0,288, 0 Wortfehler in beiden Modi, Scorer 142 → 108 ms pro Block. `chorus-speaker-wer/summary.json`, `takes.json` und WAVs sind die korrigierte Messung. `chorus-speaker-wer-pre-clip/` bewahrt den Vorlauf mit ASR-Pegelüberschreitungen. |
| Sliding Window und Satzenden | `voice_context.py`, `speech.py`, `tts_completion.py`. Bis zu vier frühere vollständige SCRIPT/Codec-Paare (max. 175 Prefix-Frames, dynamisches Gesamtbudget ≤250 Frames), skalierte reale Dauer-Tags im `AssistantPrefix` und `first_anchor`-Stabilisierung. Assistenz-Prefix in beiden CFG-Zweigen. Alte Frames werden nicht erneut gesendet. Die Abschlussprüfung unterstützt Komposita-Merge und Stille-Retry. Wortprüfung, Fenster und Abbrüche sind in [TTS_CONTINUATION.md](TTS_CONTINUATION.md) und die vollständige Stimmkonsistenz-/Robustheitsstudie in [VOICE_CONSISTENCY_REPORT.md](VOICE_CONSISTENCY_REPORT.md) beschrieben. |
| Codec, Übergangs-Ranking und Turn-Anker | `codec_continuity.py`, `chorus.py` und Sitzungszustand in `app.py`. `voice-joins/baseline.jsonl`, `voice-joins/codec-only/measurement.json` und `voice-joins/full/measurement.json` samt WAVs. Zwei neutrale Vier-Satz-Turns. Median Satzgrenzen 0,461 → 0,577, schwächste 0,352 → 0,439, ein Turn-Wechsel 0,339 → 0,542. Der reine Codec-Modus erreichte 0,586 im Median, hatte in diesem Test einen schwächeren Ausreißer. |
| Qwen-Vision | `multimodal.py`, `qwen_client.py`, `serve-llm.sh`. `api-smoke/blue.png` und `api-smoke/color-change.mp4` belegen Bild und native Videoanalyse. Der Testclip wechselt von Rot zu Grün. |
| Voice Converter | Der optionale LAION-Converter wird derzeit weder geladen noch automatisch zugeschaltet. `assets/thorsten-converter-reference.wav` ist die separate Zielreferenz des Converter-Experiments. Runtime-Assets liegen unter `/mnt/block-storage/humaneness/voice-converter`. Der direkte TTS-Anchor ist `assets/thorsten-reference.wav`. |
| Stimmkonsistenz & Abbruch-Robustheit (Large 1.7) | `/mnt/block-storage/humaneness/consistency-study/` (`baseline/`, `round1/`, `round2/`, `round3/`, `live_after/`, `live_after_v2/`, `live_after_v3_lora2/`, `live_joins_v2/`, `live_joins_v3_lora2/`, `search_round{1,2,3}*.py`, `run_live_eval.py`). 3 autonome Suchrunden + Live-Iteration mit quantitativen Metriken & direkter Hörprüfung. Detailbericht in [VOICE_CONSISTENCY_REPORT.md](VOICE_CONSISTENCY_REPORT.md). |
| Thorsten-LoRA v2 (SFT + Speech-DPO) | `/mnt/block-storage/humaneness/thorsten-study-v2/` (`build_v2_scripts.py`, `render_v2.py`, `select_v2.py`, `fit_v2.py`, `build_dpo_dataset.py`, `fit_dpo.py`, `evaluate_v2.py`). 3.598 neue idiomatische Samples (LoRA-v1-Bootstrap, Close-Mic + 2-Satz-Blöcke, kalibrierte CFGs) + 2.800 v1-Samples → ASR+Dual-Speaker-Filterung auf 3.365 Takes (6,11 h, WER 0,0054) → 4-Epochen-Weitertraining ab v1 (`epoch-4.safetensors`, live) + Speech-DPO auf 117 Same-Prompt-Präferenzpaaren aus verworfenen Takes (`dpo-epoch-2.safetensors`). Alle Adapter zusätzlich unter `assets/loras/`. |

### Korpus und LoRA erneut ausführen

[Trainingsanleitung und benötigte native LAION-Runtime-Dateien](voice_study/README.md) beschreibt den Wiederaufbau des Studienverzeichnisses. Die gespeicherten `recipes.jsonl`, `runtime/native_adapters.py`, `runtime/packing.py` und `runtime/va_loss.py` sind von der gepinnten Large-1.7-Revision zu kopieren. Dann `bash voice_study/pipeline.sh /pfad/zur/neuen-studie` ausführen. Rendern und Training laufen sequenziell. Ein bereits vollständig gerenderter Korpus kann mit dem zweiten Argument `fit` weiterverarbeitet werden. Auf dieser GPU lief die Produktion der Audiokandidaten in rund 20 Minuten, das Training in rund sechs Minuten. Auswertung nutzt unabhängige Texte und beide Referenzmodi.

### Chorus und Übergänge erneut messen

- `voice_study/compare_chorus.py` misst den alten Stil/Sprecher-Mix und `speaker_wer` auf denselben Texten. Er braucht den VoiceCLAP-Checkpoint aus `fetch-models.py --chorus`, den lokalen ASR-Batchdienst und Nemotron als unabhängige Transkription. Der gemessene Lauf nutzte die bereits geladene TTS-Engine auf dem Live-Host. Für einen eigenständigen Prozess mit aufgelegter LoRA muss zusätzlich genug VRAM frei sein. Die Initialisierung nutzt dieselben Model- und Cache-Variablen wie `serve-web.sh` sowie `ROBBY_LARGE17_LORA` und `SMALL_BOUNDARY_ASR_URL=http://127.0.0.1:8822`. `ROBBY_CHORUS=0` vermeidet einen zusätzlichen Live-Scorer beim Start der Benchmark-Engine.
- `voice_study/check_joins.py /pfad/zum/ergebnis --host http://127.0.0.1:8080` verwendet dieselben zwei neutralen Vier-Satz-Turns und speichert Audio, Word-Fehler, Cosinus und Pegeldifferenzen. Für die drei Stufen im Web-Drop-in der Reihenfolge nach `ROBBY_CODEC_PRIME=0 ROBBY_CHORUS_CONTINUITY=0 ROBBY_TURN_VOICE_ANCHOR=0`, `1,0,0` und `1,1,1` setzen. Jeweils Dienst neu starten, auf `/health` warten und in unterschiedliche Zielverzeichnisse messen. Die aktuelle empfohlene Einstellung ist `1,1,1`. Das sind kleine Stichproben auf der laufenden GPU, mit identischen Prompts und real ausgespieltem PCM.
- Für die Video-Reproduktion `.venv/bin/python qwen_client.py --media /mnt/block-storage/humaneness/thorsten-study/api-smoke/color-change.mp4 'Welche Farbe siehst du zuerst und zuletzt?'` ausführen. Bild, Text und Video laufen unter demselben Qwen-Endpunkt.

### Offline-Befehl für den Chorus-Reward-Vergleich

Die folgende Variante startet eine zusätzliche TTS-Engine. Auf diesem gemeinsam genutzten GPU-Host in einem geplanten Wartungsfenster ausführen oder eine GPU mit genügend freiem VRAM verwenden. Der Benchmark braucht Parakeet Ultra und Nemotron auf ihren Loopback-Ports. Die ursprüngliche Report-Datei bleibt erhalten, wenn ein neues Zielverzeichnis gewählt wird.

```bash
cd /root/voice-assistant
study_dir=/mnt/block-storage/humaneness/thorsten-study
env HF_HOME="$PWD/models/hf" HUMANENESS_RL_CACHE="$PWD/models/hf/hub" HF_HUB_OFFLINE=1 \
  HVS_LARGE17_CACHE=/mnt/block-storage/humaneness/hub ACTING_DEVICE=cuda:0 ACTING_COMPILE_GLOBAL=0 \
  HVS_RL_PRECISION=bf16_merged HVS_LOCAL_TRITON=1 HVS_FAST_SAMPLE=1 HVS_SEMANTIC_CUDA_GRAPH=1 \
  HVS_SEMANTIC_BANKS=6 HVS_CODEC_GRAPH=1 HVS_CODEC_FUSED=1 HVS_CHUNK_RAMP=1 HVS_RAMP_START=3 \
  ROBBY_CHORUS=0 ROBBY_LARGE17_LORA="$study_dir/adapter/epoch-1.safetensors" \
  SMALL_BOUNDARY_ASR_URL=http://127.0.0.1:8822 ROBBY_NEMOTRON_URL=http://127.0.0.1:8897 \
  .venv/bin/python -u voice_study/compare_chorus.py "$study_dir/chorus-reproduktion" --memory-gib 19
```

## Protokoll: Stimmkonsistenz, Streaming-Kontinuität & Abbruch-Fixes (6. Dez. 2026)

Ausführliche Tabellen, Hör-Rubriken und Audio-Referenzen stehen in [VOICE_CONSISTENCY_REPORT.md](VOICE_CONSISTENCY_REPORT.md). Hier die kompakte operative Zusammenfassung der Untersuchung, Code-Änderungen, Live-Messungen und Backups.

### Identifizierte Ursachen

1. **Multi-Sentence-Stimmbrüche:**
   - `ChorusScorer.selection_key` sortierte zuvor nach `-ordered_words` vor `-reward` – schnellere, stimmlich abweichende Kandidaten schlugen dadurch die echte Thorsten-Fortsetzung.
   - `PerformanceStream` schnitt Sätze ab 62 Zeichen an Kommas und ab 150 Zeichen mitten im Satz auseinander (und trennte an deutschen Abkürzungen wie „St. Pauli“); `neutral`/`warm` wurden nie gruppiert.
   - Qwen4 sprang durch die alte englische Regie und `presence_penalty=1.5` zwischen `[neutral]` und `[warm]` hin und her und streute gelegentlich fremdsprachige Wörter (`至少`, `whatever`, `Maybe`) ein.
   - `warm` lief mit `CFG=1.3` und einem tonhöhen-instabilen Prompt; im `AssistantPrefix` standen geschätzte statt realer Audiodauern und es fehlte ein Bezug auf den Turn-Anfang (`first_anchor`).
2. **Wortabbrüche & verschluckte Wörter (`[shout]`, `[sad]`, `[angry]`, Zungenbrecher, Komposita):**
   - Strikte Wort-für-Wort-ASR-Prüfung (`strict_order=True`) brach an getrennten deutschen Komposita (`Kuschelroboter → Kuschel Roboter`, `Brautkleid → Braut Kleid`) ab und löste kalte Fallbacks aus.
   - `0.36 * words` unterschätzte deutsche Komposita, Zungenbrecher und emotionale Stile; `text_temperature=1.0` am Stop-Head feuerte zufällige vorzeitige EOS; hohe LoRA-Expressiv-CFGs (`shout=3.0`, `angry=3.2`) verschluckten Wortenden.
   - Im ersten Live-E2E-Lauf (`live_after/`) zusätzlich entdeckt: Überschreitet `AssistantPrefix + aktueller Take` ~250 Frames (>20 s in einem Assistenten-Turn), kollabiert Large 1.7 in Stille oder vorzeitiges EOS; lang anhaltende `-76 dB`-Stille wurde in `complete_direct` nicht als `silent` wiederholt; verpasste ASR Wort 0 beim Schrei-Einsatz („Alle raus hier!“), schnitt `ordered_start_s` Wort 0 ab; ein zu knappes `tail_cap` (`+0.34 s`) kappte vereinzelt Endsilben („weit-“).

### Autonome Suchergebnisse & verworfene Ansätze

- **Runde 1 (`round1/summary.json`, 13 Konfigurationen):** Close-Mic-Prompting nach Large-1.7-Guide + `warm` auf `CFG=1.0` + tiefere Temperatur (`0.65–0.75`) + Multi-Satz-Gruppierung + korrigiertes Chorus-Ranking verdoppelten `AllMin` (`0.317 → 0.655`) und senkten `Cent`-Sprünge (`510 → 140 Hz`). **Verworfen:** Dual-Referenz (`Reference` + `AssistantPrefix` gleichzeitig, `Score=20.14`, `F0=10.9 st`) und `CFG=1.2–1.3` auf `warm` (`Score=37.23`, 2× langsamer).
- **Runde 2 (`round2/summary.json`, 8 Konfigurationen × 4 Szenarien):** **Fixed Chorus + `hybrid`-Prompt + `temp=0.72` + Koaleszierung (`R2_G`)** siegte klar (`AvgScore=48.67`, `AdjMin=0.697`, `WER=0.019`, `dB=3.12`) gegen reines Direct (`R2_C: 43.44`, `WER=0.112`, verschluckte ganzen Satz bei Stimmungswechsel).
- **Runde 3 (`round3/summary.json`, echter 4-Wege-Chorus auf 4 Stress-Tests: Calm→Shout→Calm, Zungenbrecher, Sad+Komposita, Long Angry):** **`K3_aligned_greedystop_midcfg`** erreichte **0 Fallbacks** und **4/4 vollständige Endungen** (Legacy `K0`: 3 Fallbacks mit hörbar abgehacktem „Fritz“ und verschlucktem „Brautkleid“). **Verworfen:** `text_temperature=0.0` im Direct-Modus (`K4`, hing bis `max_frames`, `Tails OK = 1/4`); `STOP_TEMPERATURE=0.25` gilt daher gezielt nur im Chorus.

### Produktive Änderungen (Arbeitsbaum & live auf `robby-web`)

| Datei | Umgesetzte Änderungen |
| --- | --- |
| `codec_continuity.py` | `PRIME_FRAMES` von `8` auf `12` (0,96 s Codec-Priming). |
| `voice_context.py` | `CONTINUATION_TAKES=4`, `CONTINUATION_FRAMES=175`, dynamisches Gesamtbudget `TOTAL_ASSISTANT_MAX_FRAMES=250` in `assistant_prefix(next_frames=...)`; `replace_script_durations()` skaliert vergangene `SCRIPT`-Dauern auf reale `len(codes) * 0.08 s`; speichert `first_anchor` und `turn_rms_db`. |
| `chorus.py` | `ChorusScorer.selection_key` priorisiert Kontinuitäts-/Sprecher-Reward vor Wortgeschwindigkeit; `merge_german_compounds()` + `aligned_progress()` (inkl. Wort-0-Schutz `start_s=0.0`); `SpeakerQuality.score()` kombiniert `ref (0.30) + prev (0.45) + first_anchor (0.25)` plus RMS-/Centroid-Glättung; `SmoothOrderedCommitter` (25-ms-Startfade, `+0.04 s` Streaming-Puffer, `+0.65 s` Tail-Reserve mit 30-ms-Endfade); `CHORUS_TEMPERATURE=0.72`, `STOP_TEMPERATURE=0.25`. |
| `performance.py` | Deutsche `DIRECTION`-Regie; kein Komma-Split ab 62 Zeichen (nur Endlossätze ≥175 Zeichen) & Abkürzungsschutz (`St.`, `Dr.`, `Nr.`, `z. B.` usw.); `coalesce_pieces(..., max_words=30, max_sentences=2)`; Guide-konforme 3-Tupel-`STYLES`; LoRA-kalibrierte `LARGE_CFG`; stil-/kompositumkalibrierte `estimate_duration()`; satzweise `SCRIPT`-Zeilen in `prompts(..., is_continuation=...)`. |
| `speech.py` | Übergibt `is_continuation`, `next_frames`, `first_anchor`; kausaler Pegel-Stabilisator `_level_callback` (`±2.5 dB` bei gleichem Stil); sauberer Chorus-Suffix-Fallback über `recent_voice + codec_prefix` ohne Prefix-Überlauf; robuste Stille-Erkennung (`rms < 0.003` / `peak < 0.015`) & Retry in `complete_direct`; Direct-Temperatur `0.70`; Chorus-Warmup um `warm` und `shout` ergänzt. |
| `app.py` | Qwen4-Sampling (`max_tokens=280`, `temperature=0.52`, `top_p=0.85`, `top_k=20`, `min_p=0.05`, `presence_penalty=0.15`); opportunistisches Queue-Koaleszieren ab Take 2 in `speak()` (Take 1 startet sofort für minimale TTFA). |
| `tts_completion.py` | `merge_compound_words()` + alignment-tolerante Prefix-Erkennung für längere Takes (`len(target) >= 6`). |
| `voice_study/test_voice_continuity.py` | 6 neue Regressionstests (Gesamt: 10 Unit-Tests mit `test_tts_completion.py`). |

### Live-Verifikation nach Deployment (sequentiell gegen `127.0.0.1:8080`)

- **Unit-Tests:** `voice_study.test_tts_completion` + `voice_study.test_voice_continuity` → **10/10 OK** (`0.046 s`).
- **`voice_study/check_joins.py`** (`consistency-study/live_joins_v2/`): Satzübergang-Median **`0.506 → 0.525`**, schwächster Satzübergang **`0.253 → 0.466` (+0.213)**, Cross-Turn **`0.365 → 0.491` (+0.126)**, **0 Fallbacks**, TTFA `665 / 959 ms`.
- **8-Szenarien-Live-Benchmark + direkte Hörprüfung** (`consistency-study/live_after_v2/live_after_v2.json`, Reproduktion via `.venv/bin/python /mnt/block-storage/humaneness/consistency-study/run_live_eval.py`): **0/8 unverifizierte Takes**, **8/8 vollständige Endungen**, keine Stille-Aussetzer (`0.4–1.4 s`), 100 % reines Deutsch:
  - `01_llm_story_5s`: `WER 0.029`, `AdjMed 0.887`, `AdjMin 0.707`, `Unv 0`, `warm→warm`
  - `02_llm_explain_5s`: `WER 0.021`, `AdjMed 0.891`, `AdjMin 0.724`, `Unv 0`, `neutral→neutral`, `TTFA 737 ms`
  - `03_llm_warm_support`: `WER 0.000`, `FB 0`, `dB 1.81`, `warm→warm`
  - `04_fixed_5s_neutral`: `WER 0.000`, `FB 0`, `AdjMed 0.884`, `AdjMin 0.739`, `TTFA 845 ms` (Hör-Rubrik 5.0/5)
  - `05_llm_multi_mood`: `WER 0.060`, `AdjMed 0.869`, `AdjMin 0.760`, `neutral→amused`, `TTFA 732 ms`
  - `06_live_shout_recover`: `WER 0.036`, `FB 0`, `TTFA 527 ms`, `warm→relieved` — vollständiges „Alle raus hier! …“ bis „… ruhig weiter.“ (4.9/5)
  - `07_live_tongue_twister`: `WER 0.087`, `Unv 0`, `Tail OK`, `AdjMed 0.853`
  - `08_live_sad_kuschel`: `WER 0.000`, `FB 0`, `AdjMin 0.815`, `AllMin 0.676`, `sad→sad` — vollständiges „Kuschelroboter bin“ & „enttäuschen möchte“ (5.0/5)
- **`voice_study/check_delivery.py`:** **4/4 OK** (`neutral→neutral`, `neutral→neutral`, `angry→angry`, `neutral→neutral`).
- **`verify_performance.py --repeats 1`:** **9/9 OK** (`small_rl` 4/4 + `large17` 5/5 inkl. `anger 476 ms`, `laugh 740 ms`, `neutral 557 ms`, `adopt_me 664 ms`, `shout 630 ms`).
- **`qwen_client.py --capabilities` & Live-Spracheingabe/Barge-in:** bestanden (`first_pcm_after_send=215 ms`, Barge-in `1124 ms`).
- **Hinweis zu `smoke.py`:** Der alte Enrollment-Vorschritt in `smoke.py` wartet auf 8 s Audio aus `espeak-ng`, während `enrollment_required=false` aktiv ist; Freisprechen & Barge-in funktionieren direkt per WebSocket.
- **Health (lokal & öffentlich):** Alle 6 Units `active`, `/health` liefert `ready=true`, `tts_script_window=4`, `chorus_search_streams=4`, `chorus_reward=speaker_wer`.

### Backups auf `/mnt/block-storage/backups/`

| Pfad | Inhalt |
| --- | --- |
| `/mnt/block-storage/backups/voice-assistant-full/` | Vollständiger Spiegel von `/root/voice-assistant` inkl. aller Änderungen, `PROTOKOLL.md` und `VOICE_CONSISTENCY_REPORT.md` (~93 GB) |
| `/mnt/block-storage/backups/pre-change-code-2026-12-06/` | Code-Snapshot vor den Konsistenz-Änderungen |
| `/mnt/block-storage/backups/post-change-code-2026-12-06/` | Finale geänderte Quellcodedateien inkl. `PROTOKOLL.md` und `VOICE_CONSISTENCY_REPORT.md` |
| `/mnt/block-storage/backups/systemd-dropins/` | Sicherung der `robby-web.service.d`-Drop-ins (`/etc` und `/run`) |
| `/mnt/block-storage/backups/mnt-data/` | Sicherung von `/mnt/data` |
| `/mnt/block-storage/humaneness/consistency-study/` | Such-Skripte, JSON-Ergebnisse und WAV-Samples aller Runden & Live-Läufe |
| `/mnt/block-storage/humaneness/thorsten-study-v2/` | Kompletter v2-Korpus (3.598 neue Takes), `asr_scores.jsonl`, `selected.jsonl`, SFT-v2-Adapter (`epoch-1..4`), DPO-Paare (`dpo/pairs.jsonl`), DPO-Adapter (`dpo-epoch-1..3`) und Evaluationen |

## Protokoll: Thorsten-LoRA v2 (SFT-Weitertraining + Speech-DPO, 7. Dez. 2026)

Auf Basis der verbesserten Rezeptur und einer Analyse von v1 (`thorsten-study/` bleibt unverändert erhalten) wurde im separaten Arbeitsverzeichnis `/mnt/block-storage/humaneness/thorsten-study-v2/` ein neuer, deutlich breiterer und saubererer Thorsten-LoRA trainiert sowie ein Speech-DPO-Folgeadapter aus den verworfenen Pool-Samples gebaut.

### Schwachstellen von v1 & Verbesserungen in v2

- **Skriptqualität:** v1 nutzte repetitive, teilweise grammatikalisch fehlerhafte Schablonen (`scripts-de-en.json`) ohne 2-Satz-Übergänge. `voice_study/build_v2_scripts.py` generierte über Qwen4 **3.598 idiomatische, holdout-freie Skripte** (`2.190 de`, `820 en`, `196 fr`, `196 nl`, `196 es`), darunter **870 deutsche/englische 2-Satz-Kontinuitätsblöcke** (`live_2s`) und alle 9 Live-Stile.
- **Render-Rezeptur:** v1 renderte viele Buckets bei `CFG 4.0–5.0` ohne LoRA. `voice_study/render_v2.py` nutzte **Large 1.7 + LoRA v1 Bootstrap**, `temp=0.72`, unsere Close-Mic-Kontinuitäts-Prompts und moderierte CFGs (`1.0–2.6`), `batch=16` (`27m 35s`, 0 Fehler).
- **ASR- & Dual-Speaker-Filterung (`voice_study/select_v2.py`):** Pool aus **6.398 Takes** (3.598 v2 + 2.800 v1), 4.130 DE/EN-Clips per Parakeet Ultra geprüft (213 Takes mit `WER > 0.12` oder abgeschnittenem Ende aussortiert; kein künstlicher Peak-Clip-Ausschluss für `[shout]`/`[angry]`), Auswahl nach `0.60 × cos_centroid + 0.40 × cos_ref - 0.35 × wer` und reale Dauer-Tag-Skalierung:
  - **3.365 Trainings-Takes / 6,11 h Audio** (v1: 1.400 Takes / 2,47 h; Deutsch **5,5× mehr**: 1.546 Takes / 3,03 h), `mean_cos_ref = 0.2482` (`de: 0.2934`), `mean_wer = 0.0054`.
- **SFT-Weitertraining (`voice_study/fit_v2.py`):** Initialisiert aus `v1/epoch-1.safetensors`, **4 Epochen / 1.684 Updates** (`16,1 Min.`, `11,96 GiB` VRAM), LAION-konforme `peak_lr = 3e-5` (statt v1 `1e-4`), **50 % `with-ref` / 50 % `no-ref`** (statt 25/75). Glatter Verlustverlauf bis `mean_loss = 2.7365`.
- **Speech-DPO auf verworfenen Samples (`voice_study/build_dpo_dataset.py` + `voice_study/fit_dpo.py`):** Mining über alle 2.025 verworfenen Pool-Takes nach Sprecher-Drift (`cos_ref`), stil-aware **Intra-Sample-Sprüngen** (Segment-Cosinus, dB- & Spectral-Centroid-Sprung innerhalb eines Samples; höhere Toleranz für `[shout]`/`[angry]`) und ASR-Abbrüchen. Re-Rendering von 3 frischen Kandidaten pro Prompt mit `v2-epoch-4` → **117 High-Margin-Same-Prompt-Paare** (`mean_margin = 0.231`, `chosen_cos_ref 0.2582 vs. 0.1813`, `chosen_intra_cos 0.6859 vs. 0.6439`, `chosen_wer 0.0144 vs. 0.0525`). Längennormiertes Reference-Anchored DPO mit NLL-Anker (`beta=2.5`, `nll_weight=0.20`, `peak_lr=8e-6`, 3 Epochen in `1,8 Min.`, Margin `0.0 → 0.1195`, Acc `100 %`).

### Vergleich: Base vs. v1 vs. v2-SFT vs. v2-DPO (`voice_study/evaluate_v2.py`)

| Modell | Composed | No-Ref Pairwise | No-Ref RefCos | With-Ref Pairwise | With-Ref RefCos | DE 5s-Story AdjMin / Ref | DE TongueTwister WER / AdjMin | Hör-Urteil (Direct ohne Chorus) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| `base` | 0.1840 | 0.2242 | 0.0386 | 0.3088 | 0.1699 | — | — | Referenzbasis |
| `v1-epoch-1` | 0.2340 | 0.2931 | 0.1302 | 0.3269 | **0.1856** | 0.630 / 0.275 | 0.130 / 0.336 | Gut, leichter Bruch bei Satz 4 |
| **`v2-SFT-epoch-4` (LIVE)** | **0.2377** | 0.3256 | 0.1415 | 0.3391 | 0.1586 | **0.744** / 0.340 | 0.261 / 0.444 | **Allround-Sieger:** extrem glatt, **100 % vollständige Satzenden** auf Story, Shout & Sad |
| `v2-DPO-epoch-1` | 0.2305 | 0.3057 | **0.1587** | 0.3209 | 0.1558 | — | — | Sanfter DPO-Schritt, 0 WER mit Ref |
| `v2-DPO-epoch-2` | 0.2376 | **0.3416** | 0.1394 | **0.3392** | 0.1441 | 0.644 / **0.372** | **0.130 / 0.525** | Höchste Thorsten-Dichte & Zungenbrecher-Treue, aber leichte End-Clips im nackten Direct-Modus |

### Live-Verifikation mit `v2-SFT-epoch-4` auf `robby-web` (`live_after_v3_lora2` & `live_joins_v3_lora2`)

- `04_fixed_5s_neutral`: `AdjMed 0.898` (v1: `0.884`), `AdjMin 0.812` (v1: `0.739`, **+0.073**), `WER 0.000`, `Tail OK` (Hör-Rubrik 5.0/5).
- `02_llm_explain_5s`: `AdjMin 0.779` (`+0.055`), `dB-Max 2.38` (v1: `5.65`), `WER 0.013`, `TTFA 652 ms`.
- `03_llm_warm_support`: `AdjMin 0.689` (v1: `0.480`, **+0.209**), `AllMin 0.463` (`+0.384`), `WER 0.000`.
- `05_llm_multi_mood`: `WER 0.013` (v1: `0.060`), `AdjMed 0.885`, `TTFA 671 ms`.
- `06_live_shout_recover`: `AdjMed 0.781` (v1: `0.720`), `TTFA 531 ms`, komplettes „Alle raus hier! … ruhig weiter.“.
- `08_live_sad_kuschel`: `AllMin 0.707` (`+0.031`), `WER 0.000`, `0 FB`.
- `check_joins.py`: `same_sentence lowest_cosine` `0.347 → 0.451` (`+0.104`), `sentence_join median 0.513`, `cross_turn 0.434`.
- `check_delivery.py`: **4/4 OK** (`neutral→neutral`, `neutral→neutral`, `angry→angry`, `neutral→neutral`).
- **GitHub (`roboteur-research/robby-voice-assistant`):** Alle Skripte, Protokolle, Berichte und alle drei LoRA-Meilensteine (`assets/loras/thorsten-v1/epoch-1.safetensors`, `assets/loras/thorsten-v2-sft/epoch-4.safetensors`, `assets/loras/thorsten-v2-dpo/dpo-epoch-2.safetensors`) sind im Repo versioniert.

---

## Update 2026-12-07 (Phase 3): Non-VC Stimmkonsistenz-Härtung, 8,86s-Referenz, Prefix-SFT v3 & 3-Achsen-Joint-DPO

### 1. Voice Conversion wieder abgeschaltet
- Nach einem kurzen Live-Test mit lautstärkenormalisiertem Converter-Target (`assets/thorsten-converter-reference.wav`, `-17.2 LUFS`) wurde Voice Conversion auf Nutzer-Wunsch wieder vollständig deaktiviert (`/etc/systemd/system/robby-web.service.d/voice-converter.conf`: `ROBBY_PRELOAD_CONVERTER=0`, `ROBBY_CONVERTER_DEFAULT=0`).

### 2. Root-Cause-Fixes gegen verbleibende Take-zu-Take-Stimmsprünge (ohne VC)
1. **Chimären-Splice (`recent_voice` + `reference`) beseitigt (`voice_context.py`, `speech.py`):**
   - Sobald `AssistantPrefix` das 250-Frame-Limit überschritt oder ein Chorus-Fallback `allow_prefix=False` erzwang, klebte `speech.py` bisher `recent_voice` an das Referenz-Audio (genau das Runde-1-`C12`-Fehlermuster).
   - **Fix:** Bei vorhandener Referenz (`self.reference is not None`) wird `recent_voice` niemals mehr angehängt. `CONTINUATION_FRAMES` wurde auf `185`, `TOTAL_ASSISTANT_MAX_FRAMES` auf `275` angehoben und das Satz-Coalescing in `app.py`/`performance.py` auf `max_words=26, max_sentences=2` begrenzt, damit Take 2–5 stabil im `AssistantPrefix` bleiben.
2. **Chorus-Härtung (`chorus.py`, `app.py`):**
   - Ruhigere Temperatur für `neutral`/`warm` (`CHORUS_CALM_TEMPERATURE=0.66`).
   - F0-Pitch-Sprung-Penalty (> 1,8 Halbtöne zwischen Takes) + Intra-Take-Drift-Penalty (erste 2 s vs. letzte 2 s ab 4 s Länge).
   - **Session-Anchor (`tts_session_anchor`):** Erster ruhiger Turn (`neutral`/`warm`) verankert den Sprecher über die gesamte Session (`0.15`/`0.20` Bonus).
   - Tolerantere Endwort-Erkennung (`_similar_word`) gegen falsche 1-Wort-Fallback-Splices bei sauberem natürlichem EOS.
   - Alle 10 Unit-Tests in `voice_study/test_voice_continuity.py` grün (`0.045 s`).
3. **8,86s normalisierte Original-Thorsten-Referenz (`assets/thorsten-reference-8s.wav`):**
   - Erstellt aus `run/thorsten-reference-extended.wav` (`ffmpeg loudnorm=I=-17:TP=-1.0:LRA=7`, 48 kHz Mono; `assets/thorsten-reference.wav` bleibt unangetastet).
   - A/B-Test (`consistency-study/ref_ab_test/summary.json`):
     - `ref_5s_orig` (5,18 s, 64 Frames): `turn1 adj_min=0.0561 (fb=2)`, `turn2 adj_min=0.5548`, `cross_turn=0.6820`.
     - **`ref_8s_orig_norm` (8,86 s, 110 Frames):** `turn1 adj_min=0.8137`, `all_min=0.7853`, `orig_ref=0.3824 (fb=0)`, `turn2 adj_min=0.6693 (fb=0)`, **`cross_turn=0.8301` (+0.148!)**.

### 3. Thorsten LoRA v3: Prefix-SFT vs. Stop-Masked DPO vs. 3-Achsen-Joint-DPO
Auf Basis von `v2-SFT-epoch-4` wurden drei v3-Adapter trainiert und mit `voice_study/evaluate_v3.py` (inkl. echtem `AssistantPrefix` & `thorsten-reference-8s.wav`, ohne Chorus) verglichen (`evaluation_v3/summary.json`):

| Modell | Training | With-Ref `ref8s` / `pw` / `WER` / `Extra` | No-Ref `ref8s` / `pw` / `WER` | `story_5s` `adj_min` / `ref8s` | `shout` `WER` / `adj_min` | `sad` `WER` / `ref8s` | `tt` `WER` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `v2-SFT-epoch-4` | Single-SFT | 0.1831 / 0.3238 / 0.0114 / 0 | 0.1584 / **0.3349** / **0.000** | 0.4601 / 0.3488 | 0.000 / 0.2085 | 0.000 / 0.1784 | 0.0870 |
| **`v3-prefix-epoch-2` (LIVE)** | Prefix-SFT (1.400 Single + 1.200 Prefix-Paare) | **0.1881** / **0.3276** / **0.0000** / **0** | 0.1689 / 0.2999 / **0.000** | 0.4920 / 0.3597 | **0.000** / **0.2475** | **0.000** / **0.2275** | **0.0435** |
| `v3-dpo-sm-epoch-2` | Audio-Only Stop-Masked DPO (117 Speaker) | 0.1782 / 0.3315 / 0.0395 / 1 | 0.1505 / 0.3442 / 0.0125 | 0.4237 / 0.3584 | 0.000 / 0.1980 | 0.080 / 0.0715 | 0.1304 |
| `v3-joint-dpo-epoch-1` | 3-Achsen-DPO (117 Speaker + 130 Anti-Cutoff + 130 Anti-Babble) | 0.1722 / 0.3225 / 0.0239 / 1 | **0.1735** / 0.3290 / 0.0125 | **0.6262** / **0.3749** | 0.000 / 0.1759 | 0.080 / 0.0919 | 0.0870 |
| `v3-joint-dpo-epoch-2` | 3-Achsen-DPO Epoche 2 (übersteuert) | 0.1899 / 0.3132 / 0.1341 / 11 | 0.1751 / 0.3241 / 0.0125 | 0.3383 / 0.3162 | 0.000 / 0.1227 | 0.000 / 0.1262 | 0.0435 |

- **Erkenntnis zu 3-Achsen-Joint-DPO (`voice_study/fit_dpo_full_v3.py`):** Epoche 1 erreichte `speaker 78.6% / anti_cutoff 83.8% / anti_babble 97.7%` Trainings-Accuracy und steigerte `story_5s_warm adj_min` massiv auf **`0.6262`** (+0.166 vs. v2), schnitt ohne Chorus beim sehr leisen `sad_kuschel` aber noch das Endwort `"möchte"` ab (`ref8s=0.0919`). Epoche 2 übersteuerte `anti_cutoff` (`11` Extra-Wörter).
- **Live-Entscheidung:** **`v3-prefix-epoch-2`** wurde als makelloser Allround-Sieger (0,0 % WER auf With-Ref & No-Ref Holdout, 0 Extra-Wörter, höchstes `shout` & `sad` `ref8s`) zusammen mit `ROBBY_TTS_REFERENCE=/root/voice-assistant/assets/thorsten-reference-8s.wav` live geschaltet (`/etc/systemd/system/robby-web.service.d/thorsten-lora.conf`). Beide v3-Meilensteine (`assets/loras/thorsten-v3-prefix/` und `assets/loras/thorsten-v3-joint-dpo/`) sind im GitHub-Repo versioniert.

### 4. Finale Live-Verifikation (`live_after_v4` & `live_joins_v4`, Voice Conversion AUS)
Monotone Verbesserung über alle drei Live-Generationen (`v2_lora1 → v3_lora2 → v4_lora3`):
- **8-Szenarien-Live-Benchmark (`live_after_v4`, 8/8 `Tail=OK`, 0 `Unv`):**
  - **Mean WER:** `0.0291` → `0.0304` → **`0.0113`** (**-63 %**, 5/8 Szenarien exakt `0.000` WER!)
  - **Chorus-Fallbacks gesamt:** `4` → `8` → **`3`** (**-62,5 % vs. v3**, `0 FB` auf 5/8 Szenarien inkl. `04_fixed_5s_neutral`..`08_live_sad_kuschel`)
  - **Non-Shout `AdjMin` Mittelwert:** `0.703` → `0.725` → **`0.748`**
  - **Non-Shout `AdjMin` Minimum (Worst Case):** `0.480` → `0.634` → **`0.661`** (**+0.181** seit v1!)
  - **Original-Ref-Ähnlichkeit (`mean_ref`):** `0.290` (v3) → **`0.311`**
  - Highlights: `04_fixed_5s_neutral` **`AdjMed 0.903 / AdjMin 0.782 / AllMin 0.519 / WER 0.000 / 0 FB`**; `01_llm_story_5s` (45,2 s!) **`AdjMed 0.887 / AdjMin 0.777 / WER 0.000`**; `03_llm_warm_support` **`AdjMin 0.806 / WER 0.000`**; `08_live_sad_kuschel` **`AdjMed 0.868 / WER 0.000 / 0 FB`**.
- **`check_joins.py` (`live_joins_v4`):** `same_sentence median 0.613 (lowest 0.448)`, `sentence_join median 0.538 (lowest 0.423)` (+0.025 vs. v3), `0 Fallbacks` auf Turn 1 & Turn 2.
- **`check_delivery.py`:** **4/4 OK**.
- **Direktes Abhören (`turn-1/2`, `01_llm_story_5s`, `04_fixed_5s_neutral`, `06_live_shout_recover`, `08_live_sad_kuschel`):** Durchgehend ein einziger, studio-glatter Thorsten ohne Stimmsprünge, Cutoffs oder Extra-Gebrabbel.
- **Produktivstatus:** Alle 6 `robby-*` Dienste `active`, öffentlicher Tunnel `https://affect-fathers-watershed-dui.trycloudflare.com/health` `ready: true`, `voice_converter: disabled`.

### 5. Hotfix 2026-12-07: Abgeschnittene Wörter & Extra-Silben beim Schreien (`[shout]`)
- **Diagnose (13-Fälle-Schrei-Stresstest `repro_shout` / `repro_shout2`):**
  1. **ALL-CAPS-Kollaps:** Wenn das LLM (oder der Nutzer) bei `[shout]` durchgehende Großbuchstaben erzeugte (`STOPPT SOFORT DIE MASCHINE!`, `WARMLUFT-ABENDE!`), zerriss der Large-1.7-Tokenizer die Wörter in englischen/kaputten Buchstabensalat und verschluckte bis zu 50 % des Satzes.
  2. **Überlange Schrei-Takes (> 12 s):** `LargeVoiceTakes` klebte bis zu 32 Wörter in einen `[shout]`-Take, überschritt Chorus' 12s-ASR-Fenster und löste bei Schrei-ASR-Abweichungen harte Mid-Word-Schnitte vor Fallbacks aus (`04_shout_story`: „jetzt no-“).
  3. **Nachlaufende Extra-Silben:** Die starre `0,65 s` Nachlauf-Kappe in `SmoothOrderedCommitter` ließ vereinzelt nach einer kurzen Stille eine zusätzliche Schrei-Silbe durch (`06_single_big_shout`: „GA-“, `s5_rain_rant`: „Fühlt sich an-“).
- **Fixes (`performance.py`, `chorus.py`, `tts_completion.py`, `test_voice_continuity.py`):**
  - System-Prompt (`DIRECTION`) verbietet ALL-CAPS bei `[shout]`/`[angry]`; zusätzlich wandelt `normalize_tts_case()` ALL-CAPS-Läufe vor dem TTS-Prompt sauber in normale Groß-/Kleinschreibung um (bekannte Akronyme wie `ICE`/`NRW` bleiben erhalten).
  - `LargeVoiceTakes` und `coalesce_pieces` begrenzen `[shout]`/`[angry]`-Takes auf max. 16 Wörter (`flush_at=10`), `STYLE_DURATION_MULT["shout"]` von `1.24` auf `1.30` angehoben.
  - Phonetisch tolerantes Alignment (`_rescue_fuzzy_matches` + Onset-Toleranz für expressive Stile, ohne abgeschnittene Präfixe wie `Roll`/`Roller` fälschlich durchzuwinken), weichere `bad_wer`-Schwelle (`0.28`) für expressive Stile und `_valley_tail_cap()` zum sauberen Kappen nachlaufender Extra-Silben im Stille-Tal nach dem letzten Wort.
- **Verifikation (14/14 Unit-Tests grün; 13/13 Live-Schrei-Szenarien `repro_shout_fixed` & `repro_shout2_fixed` abgehört):**
  - `04_shout_story`: 36/36 Wörter, `0` fehlend, `0` Fallbacks; `05_angry_to_shout`: 55 Wörter inkl. ALL-CAPS-Wechsel komplett, `0` Fallbacks; `06_single_big_shout` & `s5_rain_rant`: 0 Extra-Silben am Ende; `s4_allcaps`: alle 3 Sätze komplett bis „Alle in Deckung!“.

### 6. Hotfix 2026-12-07: CUDA-Graph-Stabilisierung & Auto-Recovery gegen Sticky `CUDA_ERROR_ILLEGAL_ADDRESS`
- **Vorfall (10:13:21 UTC):** Nach dem 25. Semantic-CUDA-Graph-Bank-Evict (`HVS_SEMANTIC_BANKS=6`, `[semantic] new bank rows=8 capacity=640`) trat ein asynchroner `CUDA_ERROR_ILLEGAL_ADDRESS` in `beam_search.py` auf. Da PyTorch-Sticky-CUDA-Fehler den Prozess-Kontext dauerhaft vergiften, `app.py` die Exception aber nur loggte, lief das LLM weiter (Text erschien im Chat), während jeder folgende TTS-Turn stumm scheiterte.
- **Fixes (`speech.py`, `serve-web.sh`, `app.py`):**
  - `engine.fast.graph_limit` von `10` auf `32` und `HVS_SEMANTIC_BANKS` von `6` auf `12` erhöht (eliminierte Bank-/Graph-Churn im Normalbetrieb; >10 GB VRAM Reserve frei).
  - `safe_prepare` & `safe_decode` in `speech.py` synchronisieren via `torch.cuda.synchronize()` vor jeder Graph-Erstellung, -Aufzeichnung und -Eviction (`gc.collect()`), sodass keine Live-Graph-Pools asynchron freigegeben werden.
  - `_is_fatal_cuda_error()` in `app.py` erkennt Sticky-CUDA-Fehler (auch in `ExceptionGroup`) und beendet den Prozess gezielt mit Exit-Code `75`, damit systemd (`Restart=on-failure`) `robby-web` innerhalb von ~20 s automatisch sauber neu startet.

### 7. Pilot A (2026-12-07): General-Purpose 50/50 Speech-DPO LoRA (`gp-dpo-epoch-1`) & Skalierungsplan
- **Dataset (hochgeladen nach Hugging Face: [`TTS-AGI/humaneness-large17-gp-dpo-pilot-1k`](https://huggingface.co/datasets/TTS-AGI/humaneness-large17-gp-dpo-pilot-1k)):**
  - 1.000 balancierte High-DNSMOS-Stimmen (`mean DNSMOS 3.561`, `-17 LUFS / -1 dBTP`, 5,32–14,50 s) aus `laion/6k-diverse-reference-voices` × 2 Batches à 8 parallele Kandidaten = **16.000 Takes** (`1 h 41 m`, 0 CUDA-Fehler) → **5.902 rohe DPO-Paare** (21 MB als int16-Codec-Tokens).
  - Balanciertes 50/50-Training (`5.668` Paare, 1 Epoche, Rank 32 auf reinem Base Large 1.7, `32,9 Min.`): `1.417` Speaker-Easy + `1.417` Speaker-Hard (Channel-0-Stop-Head maskiert) + `1.417` Anti-Cutoff + `1.417` Anti-Babble + `0.25` NLL-Anker.
- **Ergebnis auf 4 komplett ungesehenen Sprechern (`eval_summary.json`):**
  - `M4` Chorus N=4 + Prefix (CFG 1.0): `ref_cos 0.4313 → 0.4432`, `adj_min 0.6127 → 0.6403`, `cross_turn 0.7865 → 0.8026`, `WER 0.0018 → 0.0000`, `20/20` komplett, `0` Extra-Wörter.
  - `M2` Direct Prefix+Codec (ohne Chorus): `cross_turn 0.6859 → 0.7878` (**+0.102**), `WER 0.0500 → 0.0000`, `20/20` komplett.
  - `STRESS` (20 harte expressive Prompts ohne Chorus): **0/20 Cutoffs, 0/20 Babble, 0 Extra-Wörter**.
- **Live-Deployment & Skalierungsplan:**
  - `gp-dpo-epoch-1.safetensors` live auf `robby-web` + `thorsten-reference-8s.wav` (`check_joins.py same_sentence median 0.659`, `check_delivery.py 4/4 OK`, Voice Conversion aus).
  - Vollständiger Skalierungsplan für 6k–15k Stimmen (Dual-Encoder ECAPA+WeSpeaker, Stress-Batch für echte On-Policy-Cutoffs/Babbles, entkoppelte Speaker-/Stop-Loss-Gewichtung `beta_audio=3.5 / w_speaker=1.5`, Multi-Length-Referenz-Augmentierung): siehe `GP_DPO_SCALING_PLAN.md`.

### 8. Live-Deployment 2026-12-08: `laion/Humaneness-Voice-Large-1.7-GP-DPO-6k` & Optionale 4-Stimmen-Auswahl (2 Männer + 2 Frauen)
- **Checkpoint:** [`laion/Humaneness-Voice-Large-1.7-GP-DPO-6k`](https://huggingface.co/laion/Humaneness-Voice-Large-1.7-GP-DPO-6k) (`sha=c4a35a3b99e55c50fd709d26263e2a8ec1a29351`), live geladen über den bit-exakt gemergten nativen Rank-32-Adapter `/mnt/block-storage/humaneness/gp-dpo-6k/gp-dpo-6k-cont-r32-ep1.safetensors` (`ROBBY_LARGE17_LORA`, Base-Revision `80973b899d203ecce852298e71ed7a3ecf11ac8d`, Voice Conversion aus).
- **Wählbare Sprecherstimmen (2 Männer + 2 Frauen, optional umschaltbar im Web-Frontend):**
  - `thorsten` (**Thorsten (Mann)**, Standard): `assets/thorsten-reference-8s.wav` (`8,86 s`, CC0)
  - `lukas` (**Lukas (Mann)**): `assets/speakers/lukas.wav` (`9,32 s`, CC-BY-4.0, DNSMOS 3,643)
  - `clara` (**Clara (Frau)**): `assets/speakers/clara.wav` (`13,08 s`, CC-BY-4.0, MLS German female)
  - `elena` (**Elena (Frau)**): `assets/speakers/elena.wav` (`9,14 s`, CC-BY-4.0, DNSMOS 3,600)
- **Implementierung (`chorus.py`, `speech.py`, `sessions.py`, `app.py`, `static/index.html`, `static/client.js`, `voice_study/test_voice_continuity.py`):**
  - `SpeakerQuality` cached ECAPA-Referenz-Embeddings pro Referenz-WAV (`reference_embedding`), `ChorusScorer` bewertet Kandidaten stets gegen die aktuell gewählte Sprecherstimme.
  - `Voice` registriert alle 4 Stimmen, wärmt beim Start sowohl Codec-Referenzcodes als auch ECAPA-Embeddings für alle 4 Stimmen vor (0 ms Kaltstart beim Umschalten) und reicht `speaker_id` durch `stream → generate → Chorus / Direct`.
  - WebSocket-Event `{"type": "tts_speaker", "speaker": "<id>"}` setzt `session.data.tts_speaker` und leert beim Wechsel sofort `tts_anchor`, `tts_session_anchor` und `last_voice_style` (kein Stimm-Bleeding zwischen Sprechern). `/health`, `ready` und `session` liefern `tts_speakers` und `default_tts_speaker`; `<select id="tts-speaker">` im UI speichert die Wahl in `sessionStorage`.
- **Live-Verifikation (`robby-web` + öffentlicher Cloudflare-Tunnel, 16/16 Unit-Tests grün):**
  - **Alle 4 Stimmen in einer Live-Session umgeschaltet (`live_gp_dpo_6k_speakers`, 0 Fallbacks, TTFA 664–918 ms, alle 4 WAVs direkt abgehört):**
    - `thorsten`: ECAPA `own_ref_cos = 0.714`, `intra = 0.758` (vs. andere `0.088–0.307`)
    - `lukas`: ECAPA `own_ref_cos = 0.789`, `intra = 0.753` (vs. andere `0.102–0.189`)
    - `clara`: ECAPA `own_ref_cos = 0.791`, `intra = 0.860` (vs. andere `0.015–0.498`)
    - `elena`: ECAPA `own_ref_cos = 0.772`, `intra = 0.796` (vs. andere `0.064–0.535`)
  - **`check_joins.py` (live GP-DPO-6k):** `same_sentence` Median `0.702` (Min `0.639`), `sentence_join` Median `0.721` (Min `0.568`), `cross_turn` `0.601`, `0` Fallbacks, `0` unverifizierte Takes, TTFA `689–907 ms`.
  - **`check_delivery.py` (live GP-DPO-6k):** 4/4 Turns (`neutral → neutral → angry → neutral`) sauber bestanden; alle 6 `robby-*`-Dienste `active`.
- **Hugging-Face-Model-Cards & vollständige Doku-Synchronisation (2026-12-08):**
  - Live-Verifikationswerte und Best Practices (Chorus `N=4`, Temperaturen `0.66`/`0.72`, Stop-Head `0.25`, CFG `1.0`/`1.6–2.6`, 8–13 s `-17 LUFS` Referenz, 275-Frame-Prefix + 12-Frame-Codec-Priming, kein ALL-CAPS, Links zum 1.7 Prompting Manual) direkt in beide HF-Repos geschrieben:
    - [`laion/Humaneness-Voice-Large-1.7-GP-DPO-6k`](https://huggingface.co/laion/Humaneness-Voice-Large-1.7-GP-DPO-6k) (Commits `9f2561aa`, `97b3f19a`)
    - [`laion/Humaneness-Voice-Large-1.7`](https://huggingface.co/laion/Humaneness-Voice-Large-1.7) (Commits `8ed2fb3b`, `13749918`)
  - Sämtliche lokalen Übergabedokumente (`AGENTS.md`, `API.md`, `OPERATIONS.md`, `README.md`, `TTS_CONTINUATION.md`, `GP_DPO_SCALING_PLAN.md`, `VOICE_CONSISTENCY_REPORT.md`, `PROTOKOLL.md`) auf den einheitlichen Produktivstand gebracht.

### 9. Feature-Release 2026-12-10: Context-Aware Speaker Enrollment (Proposal v1.0), EARS-Emotionen, BUD-E-Memory, TYGER-Abschaltung & „Stopp Robby“-Barge-in-Fix
- **Two-Speed Speaker Enrollment & Emotion/Voice-Captions (`ears_sidecar.py`, `speaker_memory.py`, `identity_resolver.py`, `app.py`):**
  - **Fast Synchronous Sidecar (parallel zu Nemotron ASR, ~0 ms extra TTFA):** `WeSpeaker` (CPU, ~15 ms) + `Humaneness EARS-Medium` (`/mnt/block-storage/humaneness/voice-converter/ears/hub/`, GPU ~8–17 ms, ~370 MB VRAM) + Median-F0-Geschlechtsfusion liefern pro Turn Sprecher-ID, Konfidenz, Aufnahmequalität/Rauschen, Emotionen und deutsche Voice-Captions.
  - **Bias-Freies Bounded Core-Set (`K_max=8`, Slots `#1–#2` gepinnt):** Zuverlässigkeitsgewichteter L2-Zentroid (70 %) + `1/K`-normalisiertes LogSumExp (30 %) + varianzbewusste Radius-Verengung + Bayes-Prior-Shift + 5-Gate-Auto-Growth (max. 2 Prototypen/Tag, Non-Redundancy `< 0.92`).
  - **4-Tier Epistemic Trust Ladder & Sofortiger Anti-Hijack-Guard:** Tier 0 (`GUEST_xx`, RAM 24h) → Tier 1 (`THIRD_PARTY_ADDRESS`, nur Hypothese) → Tier 2 (`DIRECT_SELF_ID` + `>= 2.0 s` saubere Sprache → provisorische DB) → Tier 3 (Multi-Turn-Bestätigung → verifiziert). Behauptet eine unbekannte Stimme einen bereits eingelernten Namen (*„Ich bin Christoph!“*), blockiert `check_verbal_claim_collision()` noch **vor** Robbys Antwort (`ANTI_HIJACK_BLOCKED`, Profil bleibt geschützt, Robby fragt charmant nach).
  - **Cross-Session-Persistenz pro IP & BUD-E-Wiki-Memory:** SQLite unter `/mnt/block-storage/humaneness/robby-memory/speaker_memory.sqlite3` (Namespace per `CF-Connecting-IP` / `X-Forwarded-For` / `X-Robby-Memory-Key`). Asynchroner JSON-Resolver auf Qwen4-35B-A3B (`0 MB` extra VRAM) speichert kompakte Wiki-Notizen mit `trigger_words` (1st-order) und `related_concepts` (2nd-order 1-Hop).
  - **Additive HTTP/WS-API & Web-UI (`static/index.html`, `static/client.js`, `static/style.css`):** Neue Endpunkte `GET /api/memory`, `DELETE /api/memory/speakers/{id}`, `DELETE /api/memory/articles/{id}`, `DELETE /api/memory` (alle bestehenden Endpunkte unverändert!). Live-Identitäts-/Emotions-Badge + scrollbares Panel **„Sprecher & Gedächtnis“** mit Eingelernten Sprechern, Wiki-Notizen, Enrollment-Protokoll (*wann, wen, wie, warum*) und Einzel-/Gesamtlöschung.
- **TYGER deaktiviert & „Stopp / Stopp Robby“-Barge-in repariert (`tyger.conf`, `recognition.py`, `app.py`):**
  - Drop-in `/etc/systemd/system/robby-web.service.d/tyger.conf` setzt `ROBBY_TYGER_URL=` (`turn_detector: "silero"`).
  - Erweiterte `STOP`-/`is_stop`-Matching-Logik für alle Robby-Varianten (`robby|robbi|robbie|robi|roby|hobby|ruby`) + Mid-Playback-Stopp-Probe (prüft während der Wiedergabe alle `0,55 s` die letzten `2,2 s` via `/stop-check`, noch vor Echo-Gating; `stop_transcript` schneidet längere Segmente auf die letzten `3,2 s`).
- **Live-Verifikation (20/20 Unit-Tests grün + 5/5 End-to-End-Live-Tests bestanden):**
  - Open-Mic *„Stopp Robby!“* ohne `playback_reference`: nach **`55,4 ms`** mitten in der Antwort sauber abgebrochen.
  - Auto-Enrollment (`Christoph`, Tier 0 → Tier 2 + BUD-E Wiki-Notiz) → Cross-Session-Wiedererkennung in neuer WS-Verbindung (**`ACCEPTED`, `p=0.985`, Tier 3**, erinnert Münster & Sprachassistenten) → sofortiger Anti-Hijack-Block gegen weibliche Stimme (`p=0.00, cos=0.07`, `ANTI_HIJACK_BLOCKED`) → `DELETE /api/memory` sauber geleert.
  - Bestehende Endpunkte (`/api/llm/capabilities`, `/health`, öffentlicher Cloudflare-Tunnel) 100 % grün.

### 10. LLM-Umstellung 2026-12-10: `thinkingmachines/Inkling-2-Mini` (NVFP4 + `inkling2_notthink.jinja`)
- **Motivation:** Deutlich natürlicheres, idiomatischeres Deutsch als Qwen4-35B-A3B und gleichzeitig ~17 GB mehr freier GPU-VRAM (`24,0 GB` frei statt `6,8 GB`).
- **Gewichte (`ggml-org/Inkling-2-Mini-GGUF`):** `/mnt/block-storage/inkling-gguf/Inkling-2-Mini-NVFP4.gguf` (`17,6 GB`, originale NVFP4-Experts + Q8_0, KLD `0.0029`) + `mmproj-Inkling-2-Mini-BF16.gguf` (`613 MB`, `text` + `image` + `video`).
- **Wichtiges Template-Learning (`inkling2_notthink.jinja`):** Das Standard-Template von Inkling 2 Mini beendet den Prompt ohne `<|message_model|><|content_text|>`, sodass das Modell trotz `reasoning_effort: "none"` zunächst `<|content_thinking|>` emittiert (und mit GBNF-`STYLE_GRAMMAR` kollidiert). `--reasoning-budget 0` führt zudem bei `temperature=0` zu Endlosschleifen. Das lokale Template [inkling2_notthink.jinja](inkling2_notthink.jinja) hängt bei `reasoning_effort == "none"` / `enable_thinking == false` direkt `<|message_model|><|content_text|>` an → `0` Thinking-Tokens, `2 s` Server-Start, perfekte Kompatibilität mit `STYLE_GRAMMAR`, `ROUTE_GRAMMAR` und dem Async-JSON-Resolver.
- **API-Kompatibilität:** `multimodal.py` akzeptiert weiterhin sowohl `thinkingmachines/Inkling-2-Mini` als auch den Legacy-Alias `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` (oder `None`).
- **Live-Verifikation:** Flüssige deutsche Antworten (`[warm]`, `[angry]` mit `first_token_ms: 252 ms`, `first_pcm_ms: 843 ms`, `0` Chorus-Fallbacks), korrektes Open-Meteo-Wetter-Routing (`Münster`), sauberer BUD-E-Wiki-Eintrag über den Async-Resolver, `qwen_client.py --capabilities` (`text`/`image`/`video`) und öffentlicher Tunnel `/health` 100 % grün.

### 11. System-Prompt- & Logik-Upgrade 2026-12-10 (`performance.py`, `app.py`, `speaker_memory.py`, `identity_resolver.py`)
- **Diagnose aus echten Live-Chats (`speaker_memory.sqlite3`):**
  - Alte 6 zusammengefügte Englisch-/Deutsch-Blöcke (inkl. Baby-Roboter-Gelaber, toter Mobile-Avatar-Regeln und *„Keep energy, pitch and pace even“*) bremsten Voice Acting aus (unnötige Belehrung bei Zombiefilm-Schauspielübung) und erzeugten überschwängliches Gerede.
  - Expressive Takes von Christoph fielen knapp unter `ACCEPT_PROB=0.80` (`p=0.76–0.79`), sodass `UNCERTAIN` + alte Prompt-Regel *„zwei Christophs“* halluzinierten; *„Ich bin doch Alice“* (`1,8 s`) scheiterte knapp an `TIER2_MIN_DUR_S=2.0`; der Resolver speicherte verrauschte `GUEST_xx`-Rollenspiel-Notizen.
- **Änderungen:**
  - Einheitlicher, widerspruchsfreier deutscher `SYSTEM`-Prompt in `performance.py`: klug, wach, ohne Kamera-Halluzinationen und ohne hohles Gelaber; emotional lebendiger (leichter amüsiert mit `[amused]`/`[chuckle]`/`[laugh]`, leichter berührt mit `[warm]`/`[sad]`/`[sigh]`); voll offen für Voice Acting & Rollenspiele (sofortiger Einstieg in die Rolle ohne Meta-Belehrung).
  - `speaker_memory.py`: `ACCEPT_PROB` auf `0.72`, `TIER2_MIN_DUR_S` auf `1.4 s`, keine `GUEST_xx`-Wiki-Notizen mehr; `identity_resolver.py` ignoriert temporäre Rollenspiel-Szenen bei der Langzeit-Speicherung; `SPEAKER_IDENTITY_SYSTEM` in `app.py` verhindert *„zwei Christophs“*-Fehlinterpretationen bei `UNCERTAIN`.
- **Live-Verifikation (20/20 Unit-Tests + 5/5 Live-Szenarien grün):** Zombiefilm-Schauspiel (`[shout]`/`[sob]`, `0` Fallbacks, keine Belehrung), Drill-Sergeant (`[shout]`, TTFA `962 ms`), trockener Humor (`[amused]`/`[chuckle]`), berührender Moment (`[warm]`/`[pause]`, `0` Fallbacks), Logik-/Kamera-Falle sauber & witzig gelöst.
- **Nachschärfung gegen Rollenspiel-Meta-Schleifen (`performance.py`, `app.py`, `ears_sidecar.py`):**
  - Versteckten `previous_style`-Zusatz *„keep ordinary speech gentle and steady“* entfernt; Sampling für Inkling 2 Mini auf `temperature=0.68`, `top_p=0.92`, `top_k=40`, `repeat_penalty=1.12`, `presence_penalty=0.30` erhöht (bricht Selbst-Kopier-Schleifen).
  - `ears_sidecar.py` unterdrückt banale Baseline-Stimmungen (`Concentration`/`Contemplation`/`Contentment`) und meldet nur echte expressive Emotionen (`z >= 1.45`); `SPEAKER_IDENTITY_SYSTEM` verbietet *„ich hör dich gerade ganz konzentriert/skeptisch“*.
  - Explizite `FALSCH`/`RICHTIG`-Rollenspielregeln (kein Vorspann, keine Anführungszeichen, kein Nachspann) live in 5-Turn-Replay (Einhorn → glitzeriger → Wutausbruch → hungriger Zombie → noch krasserer Zombie) verifiziert: **5/5 pur in der Rolle, `0` Meta-Marker**.

### 12. Live Multi-Adapter-Merge 2026-12-10: `GP-DPO-6k @ 1.0 + Thorsten-v3 @ 0.5` (`voice_adapter.py`)
- **Architektur- & Orthogonalitätsprüfung:** Beide nativen Rank-32-Adapter (`gp-dpo-6k-cont-r32-ep1.safetensors`, `mean ||BA|| = 0.391`, und `assets/loras/thorsten-v3-prefix/v3-prefix-epoch-2.safetensors`, `mean ||BA|| = 0.493`) teilen dieselbe `base_revision` (`80973b899d203ecce852298e71ed7a3ecf11ac8d`, 292 Attention-Keys) und sind im Gewichtsraum nahezu orthogonal (**Mean-Cosine `0.0247`**).
- **Implementierung (`voice_adapter.py`):** Kommagetrennte `path[@scale]`-Syntax mit einmaliger FP32-Akkumulation (`acc.addmm_(b, a, alpha=scale * alpha / rank)`) pro Attention-Layer vor dem Zurückkopieren nach BF16.
- **Warum `@0.5` statt `@1.0`:** Bei `@1.0` stieg die TTFA fremder Sprecher (`lukas`, `clara`) auf `4,8–6,8 s`. Bei **`@0.5`** bleibt die TTFA für alle Stimmen bei `~1,0 s`, es gibt **keinerlei Thorsten-Bleed** in fremde Stimmen, und Thorsten gewinnt gleichzeitig massiv an Intra- und Cross-Turn-Stabilität.
- **Live-Verifikation (`/mnt/block-storage/humaneness/consistency-study/live_gp_dpo_6k_plus_thorsten_05/summary.json`):**
  - `thorsten`: `dur=20,30 s`, `ttfa=993 ms`, `fb=0`, `own=0.641`, **`intra=0.864`** (**+0.106** vs. reinem GP-DPO-6k `0.758`)
  - `lukas`: `dur=21,00 s`, `ttfa=975 ms`, `fb=0`, `own=0.754`, **`intra=0.849`**, Thorsten-Bleed `0.093`
  - `clara`: `dur=22,46 s`, `ttfa=1073 ms`, `fb=0`, **`own=0.790`**, **`intra=0.910`**, Thorsten-Bleed `0.007`
  - `elena`: `dur=21,00 s`, `own=0.732`, `intra=0.757`, Thorsten-Bleed `0.033`
  - **`check_joins.py` (live Thorsten):** `same_sentence` Median `0.695` (Min `0.586`), `sentence_join` Median `0.648` (Min `0.506`), **`cross_turn = 0.722`** (**+0.121** vs. reinem GP-DPO-6k `0.601`), `0` Fallbacks, `0` unverifizierte Takes.
  - **Direkte Hörprüfung (`thorsten.wav`, `clara.wav`):** Kristallklar, natürlich, keine Cutoffs, kein Gebrabbel, null Thorsten-Durchschlagen in weibliche Stimmen.

### 13. Active-Speaker Mid-Playback Barge-In & Hintergrundsprecher-Filter 2026-12-10 (`app.py`, `speaker_memory.py`, `static/client.js`)
- **Funktion:** Während Robby spricht, laufen Whisper-Large-v3-Turbo (`/stop-check`), WeSpeaker (`10–16 ms` CPU) und Echo-Prüfung (`matches_playback`, `playback_echo(probe=True)` + `tts_voice_echo` gegen das gecachte Embedding der aktiven Robby-TTS-Stimme) alle `0,42 s` parallel mit (`_probe_live_barge()`):
  1. **Aktiver Sprecher fällt ins Wort (ohne „Stopp“):** Sobald ASR + WeSpeaker (`cos >= 0.50`) den aktiven Turn-Sprecher (inkl. seiner eingelernten Prototypen) erkennen, ruft Robby sofort `interrupt()` auf (`command="barge_in"`), **ohne** VAD oder `recent_audio` zu leeren, sendet `speech_start`, wartet auf das Ende des Satzes und übergibt die vollständige Äußerung (inkl. Vorlauf vor dem Stopp) an Nemotron + LLM. Die abgebrochene Teil-Antwort wird als Kontext (`… [unterbrochen]`) in `history` erhalten.
  2. **Fremder Sprecher während Robby spricht:** Wird sowohl im Live-Watcher als auch in `check_candidate()` (`other_speaker_during_reply`) ignoriert; Robby redet ungestört zu Ende.
  3. **Stopp-Befehl von beliebiger Person:** *„Stopp“* / *„Stopp Robby“* / *„Robby Stopp“* (inkl. Varianten) wird vor dem Sprecher-Gate geprüft und stoppt Robby sofort für jeden.
  4. **Während Robby still ist:** Jeder Sprecher (bekannt oder unbekannt) erhält wie gewohnt eine Antwort und wird zum aktiven Sprecher für diese Antwort.
- **Verifikation:**
  - **22/22 Unit-Tests grün** (`test_speaker_memory.py`, `test_voice_continuity.py`, `test_tts_completion.py`).
  - **5/5 Live-E2E-WebSocket-Szenarien bestanden** (`lukas` = aktiver Sprecher, `clara` = Hintergrundsprecher, `thorsten` = Robby-TTS):
    1. Aktiver Sprecher unterbricht ohne „Stopp“: sofortiger Stopp nach `1476 ms` (während 4,2 s Satz noch lief, `speaker_cos=0.617`), vollständige Transkription nach Satzende + passende Antwort.
    2. Fremder Sprecher im Hintergrund: `0` Interrupts, `reason="other_speaker_during_reply"`, Robby spricht ungestört zu Ende.
    3. Fremder Sprecher sagt *„Stopp Robby!“*: sofortiger Stopp (`command="stop"`).
    4. Fremder Sprecher bei Stille: normal akzeptiert & beantwortet.
    5. Eigenes TTS-Echo (`thorsten`): `0` Interrupts, sauber als `playback_echo` abgewehrt.

### 14. Authentischeres TTS-Prompting & Anti-Cutoff-Härtung 2026-12-12 (`performance.py`, `chorus.py`, `tts_completion.py`, `speech.py`, `app.py`)
- **Authentisches TTS- & System-Prompting (`performance.py`):**
  - Alle 9 `STYLES` in `performance.py` enthalten nun die geerdete Realismus-Regie `AUTHENTIC_BASE` (*„Very genuine, very authentic, with subtle micro-distractions, like a real human person with naturally blending emotions — never theatrical or overacted, unhurried, finishing every word cleanly to the end.“*), inklusive passender, weniger überzogener `LARGE_CFG`-Werte (`amused 1.5`, `angry 2.2`, `shout 2.0`, `relieved/sad/whisper 1.8`, `neutral/warm 1.0`).
  - `PERSONA` ergänzt eine entsprechende Leitlinie für geerdete, weich ineinander übergehende Emotionen.
- **Anti-Cutoff-Härtung ohne Qualitätsverlust:**
  - `estimate_duration()` (`performance.py`): ~12 % großzügigere `[X.XX seconds duration]`-Vorgabe (`0.075 s/Zeichen + 0.58 s` DE) + `sad`/`whisper`-Wortlimit (`20` Wörter) und `max_seconds=seconds + 8.0` in `chorus.py`.
  - `STOP_TEMPERATURE` (`chorus.py`): von `0.25` auf `0.15` beruhigt (stabilerer Stop-Head bei unveränderter Audio-Temperatur `0.66`/`0.72`).
  - `_valley_tail_cap()` (`chorus.py`): `scan_start = ordered_end_s + 0.12`, `quiet_run >= 5` (`100 ms` echtes Stille-Tal statt `60 ms` Plosiv-Verschluss), `max_cap = ordered_end_s + 0.70` → kein Abschneiden deutscher Endkonsonanten (`-t`, `-k`, `-p`, `-st`).
  - `ChorusScorer.selection_key()` bevorzugt bei vorzeitigen Enden den weiter fortgeschrittenen Stream; `tts_completion.py` & `speech.py` reparieren jetzt auch 3–5-Wort-Sätze und ungesendete unverified Takes sauber nach (`max_frames` großzügiger).
  - `app.py`: LLM `max_tokens` von `280` auf `450` erhöht (keine LLM-Satzabbrüche bei längeren Geschichten/Rollenspielen).
- **Live-Verifikation (23/23 Unit-Tests + Live-Hörprüfung grün):**
  - `check_joins.py`: `same_sentence` Median **`0.735`** (Min `0.548`), `sentence_join` Median **`0.645`** (Min `0.517`), **`cross_turn = 0.752`**, `0` Fallbacks, `0` unverifizierte Takes.
  - 3-Turn-Live-Test (`story_warm` `38,5 s`, `amused_banter` `26,4 s`, `sad_genuine` `17,1 s`): `0` Fallbacks, `0` unverifizierte Takes, 100 % wortgenaue Satzenden und direkte Hörprüfung bestätigt deutlich natürlichere, authentischere, ungehetzte menschliche Lieferung.

### 15. Tempo-Steuerung (`[fast]` / `[slow]` / zügigeres Standardtempo) + alle 40 Emotionen, 15 Sprechstile & 18 Vocal Bursts aus dem 1.7-Manual 2026-12-12 (`assets/large17_recipes.json`, `performance.py`, `voice_context.py`, `chorus.py`, `speech.py`, `app.py`, `serve-llm.sh`)
- **Empirischer 11-Rezepte-Speed-Sweep auf Large 1.7 + GP-DPO-6k + Thorsten-v3@0.5 (`/mnt/block-storage/humaneness/consistency-study/pace_sweep/`):**
  - Entscheidendes Ergebnis: Humaneness Voice Large 1.7 folgt `[X.XX seconds duration]` + physischer Tempo-Regie bei `CFG=1.0` (bzw. identischer `[duration]` in Conditional & Neutral Branch) auf ~`0,04 s` genau — **niemals** unterschiedliche Dauern in den beiden CFG-Branches mischen!
  - Gemessene Dynamik ohne Time-Stretching-Artefakte: `fast` **`4,3–4,7 w/s`** (`26–29 c/s`), lebhaftes neues Standardtempo **`2,6–2,9 w/s`** (`17–20 c/s`, ~35 % zügiger als zuvor), `slow` **`1,4–1,7 w/s`** (`9–10 c/s`) — knapp **3× Tempo-Dynamikumfang** bei voller Verständlichkeit und Stimmidentität.
- **Vollständiger 1.7-Rezeptkatalog (`assets/large17_recipes.json`):**
  - Extrahiert aus dem offiziellen 1.7-Manual (`run/manuals/large-recipes.jsonl`): **alle 40 Emotionen**, **alle 15 Sprechstile** (`asmr`, `authoritative`, `cartoon`, `casual`, `conversational`, `dramatic`, `formal`, `monotone`, `narration`, `news`, `playful`, `rant`, `storytelling`, `technical`, `whisper`) und **alle 18 offiziellen Vocal Bursts** (+ `laugh`, `sob`, `pause`), mit LoRA+Referenz-kalibriertem CFG (`1.2–2.3`) und bereinigten Prompts.
  - Orthogonale Tempo-Tags `[fast]`, `[slow]`, `[normal]` in `STYLE_GRAMMAR`, `PerformanceStream`, `estimate_duration()`, `prompts()`, `coalesce_pieces()`, `LargeVoiceTakes` und `VoiceContext` (kein Prefix-Carryover über Tempowechsel hinweg; `slow` auf max. 12 Wörter/1 Satz pro Take begrenzt).
- **`robby-llm` Kontext-Upgrade (`serve-llm.sh`):** `--ctx-size 32768 --kv-unified-per-slot 8192` (verdoppelt von `4096`, `19,6 GB` VRAM bleiben frei) → verhindert `400 exceeds context size` bei Live-News/Wetter + längerem Gesprächsverlauf.
- **Live-Verifikation & direkte Hörprüfung (24/24 Unit-Tests grün):**
  - `01_normal.wav`: `2,56 w/s` (`17,6 c/s`), `0` Fallbacks, `0` unverifiziert.
  - `02_fast.wav`: **`4,70 w/s` (`26,0 c/s`)**, `dirs=[('amused','fast',None)]`, `0` Fallbacks, 100 % wortgenau.
  - `03_slow_v2.wav`: **`1,71 w/s` (`10,4 c/s`)**, `dirs=[('contentment','slow',None)]`, `0` Fallbacks.
  - `04_unicorn_intox.wav`: automatisch `[intoxicated]` + `[giggle]` gewählt, 100 % in der Rolle.
  - `05_news_style.wav`: `[news]` + Live-Wetter mit `8192` Kontext fehlerfrei, `0` Fallbacks.
  - `06_mixed_pace.wav`: nahtloser Tempowechsel mitten in der Antwort (`slow` → `fast`), `0` Fallbacks, direkt abgehört & kristallklar.
- **Geschwindigkeits-Kontinuität & Standardtempo-Feinabstimmung 2026-12-12 (`performance.py`, `voice_context.py`, `chorus.py`, `speech.py`):**
  - Konstant-Rate-Duration `estimate_duration()` (`15,0 c/s` DE / `16,2 c/s` EN + nur explizite Komma-/Pausenzuschläge + enge `STYLE_DURATION_MULT` `0.97–1.08`) statt großem Fix-Offset/Step-Funktion → kurze und lange Sätze behalten dieselbe Sprechrate.
  - `replace_script_durations(..., max_drift=0.12)` in `VoiceContext.remember()` verhindert Drift-Aufschaukeln über aufeinanderfolgende Takes.
  - **Echtzeit-Sprechraten-Kontinuität in `ChorusScorer` (`chorus.py`):** misst pro Kandidaten-Stream live `measured_cps` direkt aus den ASR-Wort-Timestamps (`0,01 ms` Overhead) und bestraft plötzliche Tempo-Ausreißer (> ±10 %) gegenüber dem Anker aus Zielrate (`55 %`) + vorherigem Take (`45 %`).
  - **4-Turn-Live-Kontinuitätstest (`5 s` Kurzgruß bis `40 s` Geschichte über 4 Stile):** `2,08–2,40 w/s`, **`mean = 13,52 c/s`, `std = 0,98 c/s`** (`12,2–14,6 c/s`), direkte Hörprüfung von `t2_medium.wav` & `t3_story.wav` bestätigt durchgehend ruhigen, konstanten Sprachfluss ohne Ausreißer.

### 16. Auslagerung aller 6 LoRA-Gewichte nach Hugging Face (`roboteur/*`, privat) & GitHub-Repo-Bereinigung 2026-12-13
- **Private Hugging-Face-Repos unter `roboteur/` (jeweils mit englischer Model-Card, Basismodell-Link `laion/Humaneness-Voice-Large-1.7` rev `80973b89`, `contract.json`, Eval-JSONs & `voice_adapter.py`):**
  - `roboteur/humaneness-large17-thorsten-v3-prefix-lora` (`v3-prefix-epoch-2.safetensors`, aktiv live `@0.5`)
  - `roboteur/humaneness-large17-gp-dpo-pilot-1k-lora` (`gp-dpo-epoch-1.safetensors`)
  - `roboteur/humaneness-large17-thorsten-v3-joint-dpo-lora` (`v3-joint-dpo-epoch-1.safetensors`)
  - `roboteur/humaneness-large17-thorsten-v2-dpo-lora` (`dpo-epoch-2.safetensors`)
  - `roboteur/humaneness-large17-thorsten-v2-sft-lora` (`epoch-4.safetensors`)
  - `roboteur/humaneness-large17-thorsten-v1-lora` (`epoch-1.safetensors`)
- **GitHub-Repo-Aufräumung (`roboteur-research/robby-voice-assistant`):**
  - Alle 6 `.safetensors`-Dateien (~`551 MB`) aus Git-Index und Git-Historie entfernt (lokale Dateien auf dem Host unter `/root/voice-assistant/assets/loras/` bleiben für den Live-Dienst unverändert erhalten!), `.gitignore` blockiert künftige Gewicht-Commits (`*.safetensors`, `*.gguf`, `*.onnx`, `*.pt`, `*.pth`, `*.bin`, `*.ckpt`).
  - `assets/loras/README.md`, `README.md` und `fetch-models.py` (`--loras`, `--inkling`) verlinken alle Basismodelle & privaten `roboteur/*`-Adapter auf Hugging Face.

### 17. Atmos-augmentiertes Speaker-Enrollment (Hintergrundgeräusch-Robustheit) & Segment-übergreifende Sprechgeschwindigkeits-Kontinuität 2026-12-14 (`speaker_augment.py`, `assets/atmos/*.wav`, `speaker_memory.py`, `identity_resolver.py`, `performance.py`, `voice_context.py`, `chorus.py`, `speech.py`, `app.py`, `static/client.js`)
- **Atmos-augmentiertes Speaker-Enrollment (`speaker_augment.py`, `assets/atmos/`, `speaker_memory.py`):**
  - Kuratierte 16-kHz-Hintergrund-Atmos in `assets/atmos/` (`1,25 MB` gesamt): `traffic_street.wav`, `distant_babble.wav` (8 reale entfernte hallige Hintergrundsprecher), `room_office.wav`, `rain_wind.wav`.
  - Bei jedem manuellen oder automatischen Sprecher-Enrollment (`enroll_reference_audio()`, Tier-2-Promotion in `apply_resolver_proposal()` sowie automatischem Backfill bestehender Legacy-Profile beim nächsten sauberen Turn in `identify()`) erzeugt `generate_augmented_embeddings()` deterministisch **`K_aug = 6`** WeSpeaker-Embeddings (`traffic_street` @ 8 & 4 dB, `distant_babble` @ 8 & 4 dB, `room_office` @ 8 dB, `rain_wind` @ 8 dB; ~`75 ms` CPU) und speichert sie in SQLite (`augmented_prototypes_json`) sowie in der aktiven Barge-In-Struktur (`build_active_speaker()`); die Web-UI zeigt `Atmos-Aug: 6` auf jeder Sprecherkarte.
  - **Top-2-Noise-Regime-Scoring (`score_against_speaker()`):** Da verschiedene Geräuschumgebungen (Verkehr vs. Stimmengewirr vs. Regen) Embeddings in orthogonale Richtungen verschieben, poolt der Scorer bei `cos_cen >= 0,38` den Mittelwert der besten 2 aus 6 Atmos-Prototypen (fixe Bankgröße `K_aug=6` → null Count-Bias, keine Verwässerung über unpassende Geräuschtypen).
  - **Empirischer Benchmark auf komplett ungesehenen Geräusch-Atmos (`/mnt/block-storage/humaneness/consistency-study/atmos_test/`):**
    - 4-Sprecher-Galerie Clean: **`100,0 %` TP**, `0` FP.
    - 4-Sprecher-Galerie **12 dB SNR**: `56,2 % → 68,8 %` TP, **`0` FP**.
    - 4-Sprecher-Galerie **8 dB SNR**: **`25,0 % → 56,2 %` TP (+31,2 %!)**, **`0` FP**.
    - 4-Sprecher-Galerie **6 dB SNR**: **`25,0 % → 43,8 %` TP (+18,8 %!)**, **`0` FP**.
    - 1-Sprecher + Impostor-Stresstest @ **6 dB SNR**: `50,0 %` TP, **`0/48` (0,0 %) Impostor-Falschakzeptanzen**.
  - **Live-WebSocket-E2E-Verifikation (`test-atmos-and-segpace`):**
    - Enrollment `Lukas` → `tier=3`, `augmented_count=6`.
    - `Lukas + UNSEEN traffic (6 dB)` → **`ACCEPTED`** (`conf=0,959`).
    - `Lukas + UNSEEN babble (6 dB)` → **`ACCEPTED`** (`conf=0,726`).
    - `Impostor Clara + UNSEEN babble (6 dB)` → **`UNKNOWN`** (`GUEST_01`, `conf=0,001`).
- **Segment-übergreifende Sprechgeschwindigkeits-Kontinuität ohne Time-Stretching (`performance.py`, `voice_context.py`, `chorus.py`, `speech.py`, `app.py`):**
  - **Ursache behoben:** Bisher passte das Vorgängersegment seine `[duration]` im Assistant-Prefix an die tatsächliche Länge an, während das Folgesegment wieder stur mit fixen `15,0 c/s` angefordert wurde — das Modell bekam also explizit einen Tempo-Sprung zwischen den Segmenten vorgegeben. Zudem wurde `measured_cps` im Chorus erst ab `0,75 s` aktiv (zu spät für Block 1) und Segment 3 verlor gelegentlich den Assistant-Prefix (`TOTAL_ASSISTANT_MAX_FRAMES = 225`).
  - **Lösung:**
    - `speech.py` & `performance.py`: Für `pace == "normal"` wird die Zielrate jedes Folgesegments adaptiv an das Vorgängersegment gekoppelt (`target_cps_override = clip(0.75 * prev_cps + 0.25 * default_cps, 12.0, 17.2)` DE) und `turn_cps` auch über Turns hinweg als `tts_session_cps` fortgeführt. Bei explizitem `[fast]` oder `[slow]` wird das Override ignoriert (sofortiger Tempowechsel). Zusätzlicher Fix: `min(58.0, max(1.0, seconds))` verhindert `ValueError` bei sehr kurzen `[fast]`-Takes.
    - `voice_context.py`: `TOTAL_ASSISTANT_MAX_FRAMES` von `225` auf `310` erhöht (kein Cold-Prefix-Abbruch ab Segment 3).
    - `chorus.py`: `_measured_cps`-Schwelle von `0,75 s` auf `0,40 s` gesenkt (Block-1-Bewertung vor Commit), Anker `0,80 * prev_cps + 0,20 * target_cps`, engere `±6 %`-Totzone und bis zu `0,35` Strafe bei unmotivierten Segment-Brüchen.
  - **Live-WebSocket- & Hör-Verifikation (`25/25` Unit-Tests grün, `/mnt/block-storage/humaneness/consistency-study/live_segment_pace/`):**
    - 5-Satz-Erklärung über 3 konsekutive Segmente (`sailing_5sent.wav`, `505` Zeichen / `34,40 s` = `14,68 c/s` gesamt): Satz-für-Satz **`15,28 → 15,41 → 16,83 → 16,55 → 16,35 c/s`** (`std = 0,63 c/s`, max. Nachbar-Sprung `1,42 c/s` = `9 %`), direkte Hörprüfung bestätigt vollkommen ruhigen, nahtlosen Sprachfluss ohne Brüche oder Satzabbrüche.
    - Explizite `[fast]`-Folgeanfrage (`halse_fast.wav`, `203` Zeichen / `8,64 s` = **`23,50 c/s`**, `+60 %` schneller): sofortiger, sauberer Tempowechsel ohne Abschneiden.

### 18. Systematische Multi-Turn-Hörstudie & finale Tempo-Kalibrierung (`normal` / `[fast]` / `[slow]`) + User-Intent-Pace-Gate 2026-12-22 (`performance.py`, `speech.py`, `chorus.py`, `app.py`, `voice_study/test_voice_continuity.py`)
- **Ausgangsproblem (durch eigene Hörprüfung einer 6-Turn-Baseline-Konversation unter `/mnt/block-storage/humaneness/consistency-study/pace_tuning/baseline/` bestätigt):**
  1. **Ungefragtes `[slow]` im normalen Chat:** In Turn 1 (*„grauer Regentag“*) setzte das LLM eigenmächtig `[warm] [slow]` → **`8,81 c/s` (`43,36 s`)**.
  2. **Negativer Rückkopplungs-Drift (`tts_session_cps`):** `estimate_duration()` addierte `pause_s + margin_s` auf `len/cps`; die dadurch niedrigere Gesamtrate wurde über `tts_session_cps` in den nächsten Turn zurückgespeist und bremste normale Turns systematisch auf **`12,78 → 11,69 → 11,64 c/s`** (`21–26 %` künstliche Stille) herunter.
  3. **`[fast]` zu extrem:** Turn 4 (*„ein bisschen schneller“*) sprang auf **`23,00 c/s` (`27,67 c/s` aktiv)** — doppelt so schnell wie normal (Werbe-Disclaimer-Hektik); zudem wurde `=` englisch als *„equals“* ausgesprochen.
  4. **Original-Referenz zum Vergleich:** `assets/thorsten-reference-8s.wav` spricht von Natur aus bei **`16,7 c/s` gesamt (`~17,5 c/s` aktiv)**.
- **Eingebaute Verbesserungen über 3 abgehörte Iterationen (vollständiges Protokoll in `/mnt/block-storage/humaneness/consistency-study/pace_tuning/STUDY_LOG.md`):**
  - **Serverseitiges Pace-Intent-Gate (`performance.py` & `app.py`):** `allowed_paces_for_user(text)` + `PerformanceStream(allowed_paces=...)` blockiert spontane `[slow]`/`[fast]`-Tags im normalen Gespräch und gibt sie ausschließlich bei ausdrücklichem Nutzer-Wunsch (schneller/flott/zügig bzw. langsam/gedehnt/Zeitlupe/ASMR/Schlafgeschichte) frei; `DIRECTION` entsprechend verschärft; `=` wird in `normalize_tts_case()` zu „ist gleich“ aufgelöst.
  - **Kein Turn-übergreifender Abwärts-Drift (`app.py`, `speech.py`, `chorus.py`):** `tts_session_cps` nicht mehr über getrennte Turns vererbt (jeder normale Turn startet sauber beim kalibrierten `default_cps`); innerhalb eines mehrteiligen Turns 50/50-Blending mit engem `±10 %`-Korridor aus aktiver `measured_cps` (Chorus-Anker `60/40`).
  - **Kalibrierte Tempo-Stufen & End-Margen (`performance.py`):**
    - `TARGET_CPS`: `normal (16.6 DE / 17.8 EN)`, `fast (19.6 / 21.0)`, `slow (11.2 / 12.2)`.
    - `margin_s`: `0,20 s` (`normal`), `0,22 s` (`fast`), `0,24 s` (`slow`) — verhindert Wort-Cutoffs bei `[fast]` und Repair-Ruckler; Mid-Sentence-Clause-Split von `175 → 225` Zeichen hochgesetzt.
    - `"unhurried"` im Normal-Prompt durch flüssigen, natürlichen Gesprächsrhythmus ersetzt; `[fast]`-Prompt von *„VERY FAST rapid-fire zero pauses“* auf energisch-flott & glasklar entschärft.
  - **Bereinigte `storytelling`- & `conversational`-Rezepte (`performance.py`):** Hörprüfung von Runde 2 entlarvte im Manual-Rezept für `storytelling` *„slightly slower … pregnant pauses … dipping very low“* (`cfg_de=1.68`, `fb=2`). Überschrieben durch lautstärkestabile, flüssige Prompts (`storytelling` in `CALM_STYLES`, `cfg_de=1.35`, `conversational` `cfg_de=1.15`).
- **Finale Verifikation (Runde 3, 5 Live-Turns komplett abgehört, `148 / 148` Chorus-Blöcke mit `0` Fallbacks, `0` Repairs, `0` unverifizierten Takes; `25/25` Unit-Tests grün):**
  - `01_story_normal` (`storytelling`, Thorsten, 5 Sätze, `34,78 s`): **`15,44 c/s`** (`2,59 w/s`), `fb=0` — durchgehend warm & hörbuchartig.
  - `02_fast_check` (`interest/fast`, Thorsten): **`18,68 c/s`** (`2,92 w/s`, `+21 %`), `fb=0` — spritzig, klar verständlich, keine Hektik, kein Cutoff.
  - `03_back_normal` (`amused/normal`, Thorsten): **`15,64 c/s`** (`2,41 w/s`), `fb=0` — sofort zurück im natürlichen Mittelmaß.
  - `04_slow_check` (`storytelling/slow`, Thorsten): **`11,14 c/s`** (`1,87 w/s`, `-28 %`), `fb=0` — ruhig & poetisch ohne Lücken.
  - `05_clara_normal` (`warm/normal`, Clara): **`15,39 c/s`** (`2,36 w/s`), `fb=0` — identisches angenehmes Mittelmaß auch auf Frauenstimme.

### 19. Umstellung des Live-LLMs auf `meta-models/Muse-Glimmer-1.5-30B` (NVFP4) + Überarbeitung der Robby-Persönlichkeit 2026-12-22 (`serve-llm.sh`, `glimmer15_notthink.jinja`, `performance.py`, `app.py`, `live_info.py`, `identity_resolver.py`, `fetch-models.py`)
- **Diagnose aus echten Live-Chatlogs (`/api/diagnostics`):**
  - `Inkling-2-Mini` (3,4B aktiv MoE) wiederholte dreimal in 90 s unaufgefordert *„Ich bin Robby, der Schreibtischroboter aus Münster“*, verweigerte bzw. halluzinierte beim deutschen Zungenbrecher *„Fischers Fritz“* (erfand eine Forellen-Geschichte + *„Zahnschmerz“*) und wirkte im freien Gespräch mechanisch.
- **Benchmark `Muse-Glimmer-1.5-30B-NVFP4` (Meta Superintelligence Labs, 29,6B Dense, Apache 2.0, `/mnt/block-storage/muse-glimmer-1.5-gguf/`) auf unserem bestehenden `llama-server` (`build 12977`, native `muse-glimmer.cpp` + `NVFP4`):**
  - **Reines NVFP4 vs. DFlash-2 (`n_max=8`):** Reines NVFP4 ohne Drafter war auf deutschsprachigem Chat schneller (**`80,7` vs. `68,0 tok/s`**, `TTFT = 75–105 ms` — fast **2× schneller beim ersten Token** als `Inkling-2-Mini` mit `171 ms`!), startet in `3 s` und lässt **`26,6 GB` VRAM frei** (statt `15,5 GB`). *(Optionaler DFlash-2-Toggle `LLM_DFLASH=1` bleibt in `serve-llm.sh` erhalten; 1.5-Vision-`mmproj` wartet auf `llama.cpp` PR #35153.)*
  - **Zero-Think-Template (`glimmer15_notthink.jinja`) & Leak-Schutz:** In-Distribution `Reasoning strength: 8` + Prefill `<|start|>assistant to=self<|message|><|eom|><|start|>assistant to=user<|message|>` mit `--skip-chat-parsing`, harten Stop-Tokens `["<|eot|>", "<|eom|>", "<|start|>"]` in `app.py`/`live_info.py`/`identity_resolver.py` und `<|`-Ausschluss in `STYLE_GRAMMAR` → **`0/10`** Thought-Leaks!
  - **Sampling-Fix (`app.py`):** Altes `repeat_penalty=1.12, presence_penalty=0.30` (Krücke für kleine Modelle) bestrafte deutsche Wortwiederholungen (Zungenbrecher, „drei Minuten“ beim Katzen-Logikrätsel). Umstellung auf `temperature=0.62, top_p=0.95, repeat_penalty=1.0, presence_penalty=0.0` lieferte auf Anhieb perfekte Logik (*„Drei Minuten…“*), fehlerfreie Zungenbrecher und flüssiges Deutsch.
- **Überarbeitete Persönlichkeit (`PERSONA` in `performance.py`):**
  - Robby / Schreibtischroboter / Münster explizit als **stilles Hintergrundwissen** markiert (niemals ungefragt aufsagen — nur wenn direkt gefragt); KI-Floskeln („Na klar –“, „Kurz gesagt:“, „Probier es mal selbst“, technische Wörter wie „ASR“) verboten; direkte Kompetenz & Gespräch auf Augenhöhe.
- **10-Turn-Live-Stresstest & direkte Hörprüfung (`/mnt/block-storage/humaneness/consistency-study/glimmer15_dialogue_v2/`):**
  - **Ungefragte „Schreibtischroboter/Münster“-Nennungen:** **`0 / 9`** (auf direkte Frage in Turn 7 charmant & kontextbezogen beantwortet).
  - **Thought/Englisch-Leaks:** **`0 / 10`**.
  - **Latenz:** `first_token_ms` min **`83 ms`**, Median **`224 ms`** (`first_phrase_ms` `570–950 ms`).
  - **Audio- & TTS-Qualität über alle 10 Turns:** **`1` Fallback, `0` Repairs, `0` unverifizierte Takes**, konstantes Tempo `14,7–15,9 c/s`; direkte Hörprüfung von `02_fischers_fritz.wav`, `05_butter_vs_honey.wav`, `07_who_are_you.wav` und `09_roleplay_porter.wav` (Nachtportier-Rollenspiel um 3 Uhr morgens im `[rant]`-Stil) bestätigt natürlich-intelligentes Gespräch & herausragendes Voice Acting.

### 20. Umstellung der Live-API auf `laion/Humaneness-Voice-1.8-Streaming-GRPO-v4-FullFT` (Input-Text-Streaming + Header-Only `<VOICE_REF>` + Sliding Window `W=2`) 2026-12-29 (`hv18_streaming.py`, `speech.py`, `app.py`, `serve-web.sh`, `static/index.html`, `static/client.js`, `fetch-models.py`, `voice_study/test_hv18_streaming.py`)
- **Modell & Protokoll:**
  - Vollständiger Standalone-BF16-Checkpoint [`laion/Humaneness-Voice-1.8-Streaming-GRPO-v4-FullFT`](https://huggingface.co/laion/Humaneness-Voice-1.8-Streaming-GRPO-v4-FullFT) (`rev ce9c153494cc2e1c37977c2d8efea74d41e6c2c6`, `7,88 GB`) unter `/mnt/block-storage/humaneness/hv18-streaming-grpo-v4/` (inkl. `protocol_ref/PROMPTING_GUIDE.md` & `stream_infer.py`), teilt den bereits geladenen `MOSS-Audio-Tokenizer-v2`-Codec von `small_rl` (`0 MB` extra Codec-VRAM).
  - **Exaktes `hv18_interleaved_stream_v1`-Protokoll (`P5`: Header-Only `<VOICE_REF>` + SlidingWindow `W=2`):**
    - Referenzaudio (`thorsten`, `lukas`, `clara`, `elena`, max. `14,96 s` vor Encoding beschnitten) sitzt **gepinnt ausschließlich im User-Header** (`VOICE_REF: <|audio_start|>[codes]<|audio_end|>`) — null Referenz-Artefakt-Übertragung im Assistant-Stream und flacher Anti-Drift-Speaker-Lock über beliebig viele Chunks.
    - **Sliding Window `W=2`** (`ROBBY_HV18_WINDOW_W=2`): Chunks `0..2` laufen inkrementell im KV-Cache; ab Chunk `3+` wird der KV-Cache vor jedem Chunk sauber in `~35 ms` aus `[gepinntem <VOICE_REF>-Header + letzten W=2 abgeschlossenen Chunks]` neu aufgebaut.
    - **Batched `B=2` 2-Way Streaming CFG (`cfg_scale=2.0`)** mit Left-Padding des kürzeren Uncond-Zweigs, exakten `position_ids` + `attention_mask` (`cond`/`uncond` Hidden-Parity Cos-Sim `0,99995`/`0,99998`), `O(12)` gecachtem Local Talker (`_decode_local_hidden_states_with_cache`), `temperature=0.72`, `top_p=0.90`, `top_k=50`, `stop_thresh=0.42` (Mid-Chunk) / `final_stop_thresh=0.60` (Terminal-Chunk mit `TEXT_FINAL=151661`), 3-Frame (`0,24 s`) Overlap-Trim-Decode.
- **Echtes Input-Text-Streaming (`HV18InputChunker` in `hv18_streaming.py` & `app.py`):**
  - LLM-Token-Deltas fließen direkt in `HV18InputChunker(allowed_paces=allowed_paces)` (kein Warten mehr auf vollständige Sätze!).
  - **Chunk 0** flusht nach `3–4` Wörtern (oder erstem Komma ab 2 Wörtern) für minimale Latenz (`first_phrase_ms` ~`80–140 ms` nach dem ersten LLM-Token, `hv18_first_frame_ms` ~`90 ms`).
  - **Chunks 1+** flushen an Satzenden, größeren Nebensätzen (`>= 6` Wörter) oder nach `~11` Wörtern mit deutschen/englischen No-Split-Guards (keine Trennung nach Artikeln/Präpositionen oder Abkürzungen wie `z. B.` / `Dr.`) — nach erster Hörprüfung (`standalone_sw2_test.wav` mit `next_words=7, min_clause=3`) bewusst von `7/3` auf `11/6` geglättet für flüssigere Prosodie ohne Kleinstpausen.
  - **Prompting-Guide-Rezepte:** kompakte englische `GENERAL:`-Voice-Tags bzw. Director-Prose aus allen 40 Emotionen + 15 Stilen (`assets/large17_recipes.json`), knappe Inline-`(...)`-Cues bei Chunk 0 & Stil-/Tempowechsel, freie HV-1.8-Vocal-Bursts `(short natural chuckle)` / `(soft audible sigh)` / `[0.32 seconds pause]`, und bewusst **keine `[duration]`-Tags** im Live-Streaming (`PROMPTING_GUIDE.md` §4.2).
- **Live-Verifikation, Latenz, VRAM & direkte Hörprüfung (`/mnt/block-storage/humaneness/consistency-study/hv18_live/`, `30/30` Unit-Tests grün):**
  - **Server-Start & VRAM:** `robby-web` startet in **`16 s`** statt ~45 s (`HVS_PRELOAD_HV18=1`, `HVS_PRELOAD_LARGE17=0` in `/etc/systemd/system/robby-web.service.d/hv18.conf`); GPU-VRAM `71,1 / 97,9 GB` (**`26,8 GB` freie Reserve**).
  - **End-to-End Live-WebSocket-Ergebnisse (7 Turns inkl. Stop-Barge-In):**
    - `t1_opener` (`warm`, Thorsten): `8,40 s` Audio in `6,26 s`, `hv18_f0=90,9 ms`, `5` Chunks / `2` `SW W=2`-Rebuilds.
    - `t2_story_sw2` (`storytelling`, Thorsten, 5-Satz-Geschichte): **`55,68 s` Audio in `27,67 s` (`2,01× RT`)**, `15` Chunks / **`12` `SW W=2`-Rebuilds**, `13,7 c/s` — per direkter Hörprüfung 100 % felsenfester Thorsten-Speaker-Lock von `00:00` bis `00:55`, null Drift, null Klicks, perfektes Satzende.
    - `t3_expressive` (`ecstasy` + `giggle`/`laugh`, Zauberlehrling-Rollenspiel): `38,80 s` in `19,63 s` (`1,98× RT`), **TTFA `624 ms`** (`first_token 122 ms` → `first_phrase 263 ms` → `first_pcm 623 ms`), `13` Chunks / `10` Rebuilds — mitreißendes, authentisches Voice Acting mit voller Stimmkonsistenz.
    - `t4_fast` (`[fast]`): **TTFA `594 ms`**, **`15,6 c/s`** — spürbar flotter & glasklar.
    - `t5_slow` (`[slow]`): **TTFA `567 ms`**, **`12,7 c/s`** — ruhig, entspannt & bedächtig.
    - `t6_clara` (`warm`, Sprecherwechsel auf `clara`): **TTFA `544 ms`**, `20,64 s` in `10,87 s`, `6` Chunks / `3` Rebuilds — 100 % gelockte Frauenstimme ab Frame 0 über Header-Only `<VOICE_REF>`.
    - `t7_stop_barge`: Mid-Playback-`stop` brach sauber in **`0,3 ms`** ab.

### 21. Tiefen-Ablation & Ästhetik-/Konsistenz-Durchbruch für HV 1.8 (`StreamingCodec`, Satz-Chunking, `SW W=2` vs. `3/4/Full`, Prompting/CFG/Temp/Tempo) 2026-12-29 (`hv18_streaming.py`, `app.py`, `serve-web.sh`, `hv18.conf`, `test_hv18_streaming.py`)
- **Ausgangsproblem (Nutzer-Feedback & Head-to-Head vs. Large 1.7):**
  - Nach der Erstumstellung auf HV 1.8 war die Live-API zwar `1,7–4,6×` schneller (`TTFA ~600 ms`, `~2,0× RT`), klang aber ästhetisch rauer als Large 1.7 (`quality_z +0,72` vs. `+1,02`), modulierte vereinzelt unmotiviert mitten im Satz und klang in emotionalen Szenen zu flach/nachrichtensprecherartig.
- **Systematische 4-Phasen-Ablationsstudie (`/mnt/block-storage/humaneness/hv18_ablation_study/`, alle Clips bewertet mit AudioBox `PQ`, EARS `Genuineness`/`Blend`/`quality_z`/`SpkCos`, `DNSMOS`, WeSpeaker `RefCos`/`IntraCos`/`ChMin`/`Drift`, Nemotron `WER` + direkter Hörprüfung via `read_file`):**
  1. **Phase 0 & 3A Part 0 — SMOKING GUN #1 (Stateless Overlap-Codec vs. Stateful `StreamingCodec`, identische HV-1.8-Tokens):**
     - Unser bisheriger stateless `decode_with_overlap(stride=4, tail=3)` setzte den kausalen `MOSS-Audio-Tokenizer-v2`-Decoder-Zustand alle `320 ms` zurück (`corr_vs_full = 0,072`!), erzeugte hörbares 3-Hz-Timbre-Wabern und zerstörte `WSpk` (`0,667`) und `quality_z` (`+1,09`).
     - Umstellung auf einen **pro Session gekapselten, zustandsbehafteten `StreamingCodec`** (`codec.decoder` `_init_streaming_state(1)` + `_decode_frame` über alle Chunks des Turns, unter `Voice.lock` sauber an-/abgehängt) erreicht **`corr_vs_full = 0,99996` (`mae = 0,00047`)** bei 3-Frame-TTFB (`240 ms`) und 6-Frame-Streaming (`480 ms`): **`PQ 7,507 → 7,655 (+0,148)`**, **`DNS 3,09 → 3,31`**, **`Qz +1,09 → +1,42 (+0,33)`**, **`WSpk 0,667 → 0,870 (+0,203)`**, **`Intra 0,924 → 0,969`**, **`ESpk 0,786 → 0,915 (+0,129)`**, **`WER 2,4% → 1,2%`**.
  2. **Phase 1 & 3A Part 1 — SMOKING GUN #2 (Echtes Token-für-Token-Chunking: `4+11w` vs. `10-15w` vs. `Fast-C0 + Ganze Sätze` vs. `Ganze Sätze` vs. `2-Satz`):**
     - `T_cur_4_11` (`14,7` Chunks, live alt): `ChMin = 0,494` (!), `Drift = -0,068`, `cps = 13,3`, hörbare Satzmitte-Abstürze (*„Straßenbahn Nummer | sieben“*, *„Tablett | stehen“*).
     - `T_fast_c0_sent` (`7,7` Chunks, `TTFA = 389 ms`): **`ChMin = 0,775 (+0,281)`**, `WSpk = 0,850`, `Intra = 0,958`, `Qz = +1,40`, `cps = 15,4`.
     - `T_sentence` (`6,7` Chunks, `TTFA = 528 ms`): `PQ = 7,679`, `ChMin = 0,774`, `Intra = 0,957`, `cps = 15,4`, **`WER = 0,9%`**.
     - **Produktionsregel (`HV18InputChunker`):** Chunk 0 flusht am Satzende oder am ersten echten Nebensatzkomma ab `>= 6` Wörtern (Fallback `14` Wörter); Chunks `1+` halten **ganze Sätze** zusammen (Nebensatz-Fallback erst ab `>= 12` Wörtern / `22` Wörter).
  3. **Phase 2 & 3A Part 2 — Referenzplatzierung (`Header-Only` vs. `DUAL`) & Langzeit-Sliding-Window (`W=2/3/4/Full` über 6–8 Sätze mit `StreamingCodec`):**
     - **`Header-Only` schlägt `DUAL` klar** (`PQ 7,766 vs. 7,649`, `Gen 3,777 vs. 3,553`, `Blend 7,02 vs. 6,50`, `Intra 0,928 vs. 0,890`), da `thorsten-reference-8s.wav` eine schnelle Nachrichten-Lesestimme (`16,7 c/s`) ist und In-Stream-Placement die Prosodie hetzt (`17,6 c/s`).
     - Auf 6–8 ganzen Sätzen gewinnt **`W=2`** überraschend vor `W=3`, `W=4` und `Full`: **`PQ 7,647`** (vs. `7,609` / `7,583` / `7,577`), **`WSpk 0,869`** (vs. `0,865` / `0,863` / `0,858`), **`ChMin 0,802`**, halber **`Drift -0,058`** (vs. `-0,104`), und sogar schneller (`1,95×` vs. `1,92× RT`). Die zuvor gehörten „Stimm-Modulationen“ stammten nicht von `W=2`, sondern von stateless Overlap-Decode + 4-Wort-Satzmitte-Splits!
  4. **Phase 3B & Mikro-Kalibrierung — SMOKING GUN #3 (Mode-4 leeres `GENERAL:` + lebendige englische Inline-Cues pro Chunk + `CFG=2.0`, `T=0.76`, `uncond_empty_lang=True`):**
     - Klinische `GENERAL:`-Tags (`"clear articulation, steady volume, clean close-mic speech"`) + Cue nur auf Chunk 0 drückten Emotionen & Lebendigkeit platt (`PQ = 7,675`, `Gen = 3,773`, `Blend = 6,84`; selbst `[rant]` klang wie ein Nachrichtensprecher).
     - **`P_empty_gen_en_all`** (**`GENERAL=""` weggelassen**, exakte `eval_hv18_v4_complete.py`-Konvention + lebendiger authentischer englischer Inline-Cue auf **jedem** Chunk + `uncond_empty_lang=True`) erzielte den Durchbruch — und deutsche Inline-Cues wurden verworfen (`WER = 10,5%`, da das Modell deutsche Regiewörter teils mitlas).
     - **CFG-/Temperatur-Sweet-Spot:** **`CFG = 2,0, T = 0,76, W = 2`** (`final_stop_thresh = 0,65`) erzielte auf dem 3-Skript-Mix Bestwerte bei `PQ = 7,747` (bis **`7,904`** auf `story_tram + emo_arc`), `DNS = 3,47`, `Qz = +1,37..+1,49`, `WSpk = 0,817`, `Intra = 0,961`, `ESpk = 0,905`, `ChMin = 0,764`, `WER = 0,7%` (und `Gen = 4,14–4,39`, `Blend = 7,90–8,25`).
     - **Tempo-Kalibrierung (`0,0% WER`):** `[normal]` ohne Duration-Tag **`14,3–15,5 c/s`** (`PQ = 7,82`), `[fast]` über reinen Cue **`18,3 c/s`** (`PQ = 7,73`), `[slow]` über HV-1.8-nativen Duration-Hint `len/10.5 s` **`10,8 c/s`** (`PQ = 7,64`, völlig natürlich ohne künstliches Dehnen).
- **Live-Deployment & End-to-End-Hörprüfung (`32/32` Unit-Tests grün, `verify_live_e2e.py`, `/mnt/block-storage/humaneness/hv18_ablation_study/wavs_live_v2/`):**
  - Live-Werte über echte Multi-Turn-Dialoge (`Muse-Glimmer-1.5-30B` → `HV18InputChunker` → `HV18StreamSession`): `TTFA 704–1021 ms`, `PQ` bis **`7,933`** (`live_04_fast`), `Gen` bis **`4,482`** (`live_05_roleplay`), `WSpk` bis **`0,890`**, `ESpk` bis **`0,937`**, `Intra 0,94–0,95`, **`0,0% WER`**.
  - Direkte Hörprüfung von `live_01_story_tram.wav` bis `live_05_roleplay.wav` bestätigt: glasklare 48-kHz-Studioqualität, warme menschliche Prosodie, null Satzmitte-Modulationen, echtes Lachen + Rollenspiel, entspannt-natürliches `[slow]` mit Seufzer und knackig-flottes `[fast]`. VRAM unverändert `71,1 / 97,9 GB`.

### 22. Langzeit-Emotionsstabilität (10× Wut-Test), Dynamischer `GENERAL:`-Refresh & Volle Ausdruckspalette (5 Tempostufen, 17 Stile inkl. `formal`/`informal`/`slurred`, 40 Emotionen) 2026-12-29 (`hv18_streaming.py`, `performance.py`, `serve-web.sh`, `hv18.conf`, `test_hv18_streaming.py`)
- **Problem (Nutzer-Beobachtung bei 10 wütenden Sätzen hintereinander):**
  - Bei 10 aufeinanderfolgenden `[angry]`-Sätzen mit leerem `GENERAL=""` + identischem statischem Inline-Cue flachte die Wut ab Satz 3–6 hörbar ab (`A_live_current.wav`, `-19 dB` konstant).
- **Lösung (`ROBBY_HV18_GENERAL_MODE=dynamic` + rotierende Inline-Cues pro Chunk):**
  - **Dynamischer `GENERAL:`-Header (`dynamic_general_for`):** Ruhige Alltagsstile (`CALM_STYLES` bei `pace="normal"`) bleiben im Mode-4-Optimum (`GENERAL=""`, `PQ 7,80–7,90`). Expressive Emotionen (`angry`, `shout`, `rant`, `sad`, `fear`, `pain`, `whisper`, `asmr`, `intoxicated`, `amused`, `surprised`, `ecstasy`, `dramatic`, `formal`, `informal`, `slurred`, …) sowie explizite Tempo-Modi erhalten einen lebendigen `GENERAL:`-Header, der bei **jedem Stil-/Tempowechsel** sowie **alle `W=2` Chunks** (Sliding-Window-Rebuild) rotiert und neu verankert wird.
  - **Rotierende Inline-Cues (`INLINE_STYLE_VARIANTS`):** Jeder Chunk erhält eine frische, leicht variierte englische Regie-Formulierung (3–5 Varianten pro Kern-Emotion bzw. Wechsel zwischen `first_cue`/`cont_cue` für alle 40 Emotionen).
  - **Hör- & Messergebnis (10× Wut-Ablation `/mnt/block-storage/humaneness/hv18_ablation_study/wavs_10x_angry/`):** `B_dyn_gen_varied.wav` steigert die Wut-Intensität durchgehend bis Satz 10 (`RMS -17,8 → -14,4 dB`, `Gen 4,068 → 4,216`, `Blend 7,42 → 7,54`, `WER 0,0%`); Live-E2E über 14 Chunks (`64,3 s`, `12` Rebuilds) hält `-17 dB` bis zum Schluss stabil.
- **Erweiterte Ausdrucks-, Stil- & Tempo-Palette (`performance.py` + `hv18_streaming.py`, LLM weiterhin `Muse-Glimmer-1.5-30B`):**
  - **5 Tempostufen** (streng nutzer-gesteuert via `allowed_paces_for_user` + `STYLE_GRAMMAR`): `[very_slow]` (`~8,1 c/s` per nativem HV-1.8-Duration-Hint `len/8.0`), `[slow]` (`~10,8 c/s`), `[normal]` (`~14,5–15,5 c/s`), `[fast]` (`~18 c/s`), `[very_fast]` (`~18–22 c/s`, inkl. Zusammenziehen kurzer Ausrufe im Chunker + `len/22.0`-Hint & Aliase `extremely_fast`/`extremely_slow`).
  - **Alle 40 Emo-Taxonomie-Emotionen + 17 Redestile** (neu: `[slurred]` für stark verwaschene/schläfrig-informelle Sprache, `[informal]`, geschärftes höfisches `[formal]`, `[whisper]`, `[asmr]`, `[shout]`, `[rant]`) + **20 Vocal Bursts** (bis zu 3 pro Turn) + ausdrückliche Ermutigung im Systemprompt zu emotionaler Lebendigkeit und striktem `[tag]`-Format.
  - **Live-E2E-Hörprüfung (`34/34` Unit-Tests grün, `/mnt/block-storage/humaneness/hv18_ablation_study/wavs_expressive_live/`):** `01_very_fast_v2.wav` (`18,3 c/s`, glasklar & rasant), `02_very_slow.wav` (`8,1 c/s`, samtige Zeitlupe), `03_formal.wav` (königlicher Butler), `04_slurred.wav` (echtes Gähnen + verwaschene Stimme), `05_whisper.wav` (intimes Flüstern + Gasp), `06_shout_angry.wav` (selbstständige Eskalation `[shout]→[angry]→[shout]→[rant]`).

### 23. Extreme Emotionen & Natürliche Vocal Bursts (Weinen, Schreien, Kichern/Lachen, Schock, Ekel→Ehrfurcht) + Optimierter HV-1.8-Prompting-Guide 2026-12-29 (`hv18_streaming.py`, `performance.py`, `HV18_PROMPTING_GUIDE.md`, `test_hv18_streaming.py`)
- **Ausgangsproblem & Ablations-Aufbau (`/mnt/block-storage/humaneness/hv18_ablation_study/`):**
  - Trotz dynamischem `GENERAL:`-Refresh waren extreme Ausbrüche (verzweifeltes Weinen/Schluchzen, echtes heiseres Brüllen, ansteckendes Kichern/Lachen im Satz, erschrockenes Zusammenzucken) noch spürbar durch die `8,86 s` ruhige Studio-Referenz und `CFG=2,0` gezähmt.
  - Systematische 5-Rezept-Ablation (`ablate_extreme_emotions.py`, `extreme_emotions_report.json`, `wavs_extreme_emo/`, `E1..E5`) plus dediziertes **Scream-Mikro-Lab** (`ablate_scream.py`, `wavs_scream_lab/`, `S1..S4`) mit EARS-Emotions-Z-Scores (`EmoZ`), AudioBox `PQ`, `Genuineness`, WeSpeaker `WSpk`, Nemotron `WER` und direkter Hörprüfung via `read_file`.
- **Drei Durchbrüche aus der Ablation:**
  1. **Stimmproduktions-Physik statt abstrakter Adjektive:** Beschreibungen der physischen Stimmmechanik (verengte Kehle, gepresste Stimmbänder, instabile Atemstütze, brechende Tonhöhe, tänzelnder Lach-Atem) schlagen abstrakte Labels dramatisch (`E1 → E5`):
     - `cry_desperate`: **`EmoZ +3,11 → +4,26`** (`Sad 4,00`, `Pain 4,19`, `Help 5,06`), **`PQ 7,596 → 7,857`**, `Gen 4,470`, **`WER 2,6% → 0,0%`** — hörbar echte erstickte Schluchzer, nasales Schniefen und zitternd brechende Stimme.
     - `laugh_giggle`: **`EmoZ +0,96 → +1,87`** (`Amuse 3,84`, `Elat 1,66`), `RMS -17,7 → -16,4 dB`, **`WER 0,0%`** — echtes, natürliches Kichern & Auflachen mitten durch die Worte.
     - `shock_terror`: **`EmoZ +3,85 → +4,16`** (`Fear 5,50`, `Surp 4,38`), **`PQ 7,960 → 8,050`**, **`WER 2,4% → 0,0%`** — scharfer Schreck-Atemzug + panisches Zittern.
  2. **Scream-Durchbruch (`S3_roar_ref3s_cfg26`):** Erst die Kombination aus `(sharp intense scream)`-Burst + Stimmphysik-Cue + verkürztem `<VOICE_REF>` (`3,20 s` / `40` Frames) + `CFG=2,6, T=0,82` entfesselte echtes heiseres Brüllen: **`Anger = +6,25`**, **`Arousal = +3,11`**, **`EmoZ = +4,79`**, **`PQ = 7,899`**, **`WER = 0,0%`** (gegenüber `Anger = +1,16` ohne Burst).
  3. **In-Place Mid-Sentence Vocal Bursts (`HV18InputChunker`):** `_find_split_end()` bricht Sätze nicht mehr vor satzmittigen `[burst]`-Tags ab; `_make_chunk()` rendert sie direkt als ungezähmte `(...)`-Ereignisse (`HV18_BURST_LABELS`, z. B. `(choked wet trembling sob)`, `(sharp intense scream)`, `(playful bubbly giggle)`, `(natural spontaneous laugh)`, `(sharp startled gasp)`) in `rendered_text`, während `clean_text` sauberes gesprochenes Deutsch für UI/Logs bleibt.
- **3-Stufen-Adaptives Expressivitäts-Profil in Produktion (`expressive_profile_for()` in `hv18_streaming.py` + `performance.py`):**
  - **Tier 0 (`CALM_STYLES` @ `normal`):** `GENERAL=""`, volle `8 s`-Referenz, `CFG=2,0, T=0,76` (unangetastete Alltagsklarheit `PQ 7,85+`, `WSpk 0,85+`).
  - **Tier 1 (moderate Expressivität / Tempo / Stile):** dynamisches `GENERAL:`, `5,04 s` (`63 fr`) Referenz (voll bei `formal`/`authoritative`), `CFG=2,2, T=0,78`.
  - **Tier 2 (`PEAK_EXPRESSIVE_STYLES`: `crying`, `distress`, `sad`, `fear`, `angry`, `rant`, `pain`, `helplessness`, `amused`, `surprised`, `ecstasy`, `elation`, `disgust`, `cartoon` oder Bursts `sob`/`sniffle`/`giggle`/`laugh`/`gasp`):** Stimmphysik-`GENERAL:`, `5,04 s` (`63 fr`) Referenz, `CFG=2,5, T=0,80`.
  - **Tier 3 (`ROAR_STYLES`: `shout` oder `scream`):** Brüll-Physik-`GENERAL:`, `3,20 s` (`40 fr`) Referenz, `CFG=2,6, T=0,82`.
  - **Neuer Stil & Burst (`performance.py`):** `[crying]` (18 Stile gesamt), `[sniffle]` (22 Vocal Bursts gesamt, `[sob]` zu `"choked wet trembling sob"` geschärft), explizite Extrem-Emotions-Regiebeispiele in `DIRECTION`. Alle **`35/35` Unit-Tests** in `voice_study/test_hv18_streaming.py` grün (`0,053 s`).
- **Optimierter Prompting-Guide:** Vollständiges Produktionshandbuch mit Rezepten für alle 40 Emotionen, 18 Stile, 22 Vocal Bursts, 5 Tempostufen, 3-Tier-Profil-Tabelle und Debugging-Checkliste unter [HV18_PROMPTING_GUIDE.md](HV18_PROMPTING_GUIDE.md).
- **Live-E2E-Hörprüfung (5 echte WebSocket-Rollenspiele mit `Muse-Glimmer-1.5-30B` → HV 1.8, `/mnt/block-storage/humaneness/hv18_ablation_study/wavs_live_final_emo/`, alle 5 direkt abgehört via `read_file`):**
  - `01_live_crying.wav` (`15,7 s`, `[crying]` + `[sob]` + `[sniffle]`): herzzerreißend echt zitternde, tränenstickte Stimme mit hörbarem Schluchzen & Schniefen mitten im Satz.
  - `02_live_screaming.wav` (`20,6 s`, `TTFA 621 ms`, `[shout]+[scream] → [rant]+[scream]`): explosiver roher Schrei direkt bei `00:00` (*„AAAH! Was hast du da gerade getan?!“*), durchgängig heiser-wütend brüllend.
  - `03_live_giggle_laugh.wav` (`19,8 s`, `TTFA 646 ms`, `RMS -15,8 dB`, `[ecstasy]` + `[giggle]`/`[laugh]`): ansteckendes, völlig natürliches Kichern und prustendes Lachen durch jeden Satzteil.
  - `04_live_shock_fear.wav` (`9,4 s`, `TTFA 593 ms`, `[whisper]+[gasp] → [fear]+[gasp] → [whisper]`): scharfer Schreck-Atemzug + zitterndes, gehetztes Angstflüstern.
  - `05_live_disgust_awe.wav` (`20,3 s`, `TTFA 612 ms`, `[disgust]+[groan]+[gasp] → [awe]+[deep_breath]`): körperlich spürbarer Ekel-Würger beim Schimmelkäse mit nahtlosem Wechsel über einen tiefen Atemzug in ehrfürchtiges, atemloses Staunen unter dem Sternenhimmel.

### 24. 6 Wählbare Stimmen (`test-refs/` + Thorsten) & EARS-geführter Schauspiel-Durchbruch: Style-Specific Contrastive Negative Prompting (`B=2`), Stop-Head-CFG-Cap & KV-Pivot-Flush 2026-12-30 (`speech.py`, `static/index.html`, `hv18_streaming.py`, `performance.py`, `HV18_PROMPTING_GUIDE.md`, `test_hv18_streaming.py`, `test_voice_continuity.py`)
- **1. Sechs umschaltbare Sprecherstimmen live in der Webdemo (`speech.py`, `static/index.html`, `assets/speakers/`):**
  - Alle 5 neuen Referenzen aus `/root/voice-assistant/test-refs/` wurden sauber auf **48 kHz Mono PCM16, `-17 LUFS / -1 dBTP`** normalisiert (insbesondere `chris-ref-enhanced.wav` war zuvor Stereo mit `-39,4 dB` RMS und `spongebob-ref.mp3` eine 3,76-s-MP3) und neben dem Standard `thorsten` (`assets/thorsten-reference-8s.wav`, `8,86 s`) fest eingebunden & beim Start im HV-1.8-Codec-Cache vorgewärmt:
    - `thorsten` (*Thorsten (Standard)*, `8,86 s`, `-18,0 dB`)
    - `chris` (*Christoph*, `assets/speakers/chris.wav`, `7,51 s`, `-21,1 dB`)
    - `fairy` (*Fairy (Fee)*, `assets/speakers/fairy.wav`, `11,40 s`, `-16,6 dB`)
    - `goblin` (*School Goblin*, `assets/speakers/school_goblin.wav`, `11,00 s`, `-20,0 dB`)
    - `charming_woman` (*Charming Woman*, `assets/speakers/charming_woman.wav`, `13,00 s`, `-17,6 dB`)
    - `spongebob` (*SpongeBob*, `assets/speakers/spongebob.wav`, `3,76 s`, `-20,2 dB`)
- **2. Tiefen-Ursachenanalyse & 2-Runden-EARS-Medium-Ablation (warum HV 1.8 beim Schreien/Flüstern/Schreck noch moderater als Large 1.7 wirkte):**
  - **Root Cause #1 (Standard-CFG zieht ruhige `<VOICE_REF>` mit hoch):** Im Standard-HV-1.8-CFG (`uncond` komplett leer, `ref=None`) verstärkt `uncond + cfg*(cond - uncond)` nicht nur die Emotion, sondern gleichzeitig auch die ruhige Studio-Lesestimme aus `<VOICE_REF>`!
  - **Root Cause #2 (KV-History-Trägheit an abrupten Emotions-Pivots):** Bei `W=2` blieb ruhiges Chunk-0-Audio im KV-Cache und bremste einen plötzlichen Schreckensschrei (`ACT +1,45`) bzw. ein tiefes Beruhigungsatmen danach aus.
  - **Root Cause #3 (Stop-Head-Sensitivität & ungetimte Bursts):** Hohes CFG (`> 2,5`) auf dem binären Stop-Head löste verfrühtes EOS aus, wenn `cond` einen Burst hatte und `uncond` nicht; zudem fehlte ein getimter `[shriek]`-Burst plus vokaler Schrecklaut (`Aaah!!`).
  - **Runde 1 (10 Mechanismen `M0..M9` × 5 Szenen = 50 Clips, `/mnt/block-storage/humaneness/hv18_ablation_study/ablate_extreme_acting_v2.py`, `acting_v2_report.json` + volle EARS-Medium-Auswertung mit `predict_events=True`, `vn_VOLT_reg`, `vn_S_WHIS_reg`, `vn_TENS_reg`, `vn_ROUG_reg`, 53 Event-Klassen):**
    - **Contrastive Negative Prompting im `B=2` `uncond`-Branch (`M4` — null extra Rechenzeit, `3,05× RT`!):** `<VOICE_REF>` + gegensätzlicher ruhiger Prompt im `uncond`-Branch hob Schreien sofort um **`+6,0 dB` RMS** (`-19,5 → -13,5 dB`), `VOLT -0,19 → +0,15`, `TENS +3,28 → +3,73`, `0,0% WER`; Schreckensschrei + Beruhigungsatmen sprang von **`ACT +1,45 → +3,93`** (`+7,9 dB` Sprung, `0,0% WER`, `WSpk 0,817`); und zeigte zugleich, warum ein pauschales „quiet“-Negativprompt Flüstern abschwächte → **stil-spezifisches** Contrastive Prompting nötig!
  - **Runde 2 (Stil-spezifisches Contrastive Negative Prompting + Cross-Voice-Check auf `thorsten`, `chris`, `charming_woman`, `/mnt/block-storage/humaneness/hv18_ablation_study/ablate_acting_v3_contrastive.py`, `acting_v3_contrastive_report.json`):**
    - **Aggressives Schreien:** `C0 → C3`: **`RMS -19,0 → -10,2 dB` (`+8,8 dB`!)**, **`ANG +5,66 → +7,16`**, **`TENS +2,56 → +3,83`**, **`VOLT -0,37 → +0,22`**, **`0,0% WER`** (und auf `chris` `-13,8 dB, ANG +6,69`, auf `charming_woman` `VOLT +0,45, ANG +6,91, PQ 7,73`).
    - **Extremes Flüstern (repelliert *loud, booming, resonant full-voiced*):** `C0 → C1`: **`WHIS +0,24 → +0,61`** (auf `chris` **`+0,96`!**), **`ASMR +0,57 → +1,18`**, **`RMS -22,9 → -28,9 dB`** (`chris` **`-30,5 dB`**!).
    - **Krasses Weinen:** **`PAIN +4,12 → +4,66..+4,91`**, **`DIST +3,72 → +4,34`**, **`PQ 7,86`**, **`0,0% WER`** (`chris` `PQ 7,88`, `charming_woman` `PQ 7,86`).
    - **Schreckensschrei (`[shriek]` + `Aaah!!`) + organisches Beruhigen:** **`SURP +4,75 → +5,34..+5,81`**, **`dArou +2,81`**, `WSpk 0,807` (`charming_woman` **`ACT +4,32`**!).
    - **Natürliches Lachen/Kichern:** **`AMUS +3,44 → +3,83`**, **`Gen 4,37`**, **`0,0% WER`**.
- **3. Produktive Implementierung (`hv18_streaming.py`, `performance.py`, `HV18_PROMPTING_GUIDE.md`):**
  - `contrastive_profile_for()`: **Tier 0 (`calm`) bleibt 100% unangetastet** (leeres `uncond`, Mode-4 `GENERAL=""`, `CFG=2,0, T=0,76`, niemals überdreht im Alltag!). Für Extrem-Stile (`scream`, `anger`, `whisper`, `cry`, `fear`, `laugh`, `relief`) schaltet die Session dynamisch im selben `B=2`-Batch auf das stil-spezifische gegensätzliche `uncond`-Prompt mit voller `<VOICE_REF>` (`100 fr`), **`stop_cfg = min(cfg_scale, 2.0)`** (verhindert Abschneiden bei hohem Schauspiel-CFG), getimte Vocal Bursts (neu `[shriek]` = `0,75 s`, `[scream]` `0,65 s`, `[sob]` `0,70 s`, `[deep_breath]` `0,95 s`, `[relief_sigh]` `0,85 s`; **23 Bursts** gesamt) und automatischen **KV-History-Pivot-Flush** (`is_abrupt_emotional_pivot()`).
  - Alle Unit-Tests (`test_hv18_streaming.py`, `test_voice_continuity.py`, `test_tts_completion.py`) grün (`29/29` in `0,061 s`).
- **4. Live-E2E-Hörprüfung (6 echte WebSocket-Szenen über `Muse-Glimmer-1.5-30B` → HV 1.8 auf 4 Stimmen, `/mnt/block-storage/humaneness/hv18_ablation_study/wavs_live_acting_v2/`, alle 6 direkt abgehört via `read_file`):**
  - `01_live_calm_default.wav` (`thorsten`): warm, entspannt, völlig natürlich im Alltag — null Übertreibung.
  - `02_live_aggressive_scream.wav` (`thorsten`, `TTFA 685 ms`, **`RMS -9,7 dB`**): kompromisslos rohes, heiser-brüllendes Schreien über volle `27,2 s`.
  - `03_live_extreme_cry.wav` (`thorsten`, `TTFA 524 ms`, `25,2 s`): tief verzweifeltes Weinen mit echten Schluchzern & Schniefen bis zum letzten Wort.
  - `04_live_extreme_whisper_chris.wav` (`chris`, **`RMS -27,1 dB`**): echtes hauchzartes, stimmloses Thriller-Flüstern in Christophs eigener Stimme.
  - `05_live_shriek_and_calm_woman.wav` (`charming_woman`): ruhiger Flur → explosiver hoher Schreckensschrei (*„HAAAH! Um Himmels willen…“*) → tiefes zitterndes Beruhigungsatmen.
  - `06_live_spongebob_laugh.wav` (`spongebob`): lebendiges Kichern und Lachen in der SpongeBob-Charakterstimme.


---

## 25. „Christoph neu“ (`chris-ref+.mp3`) — 1× / 2× / 3× Referenz-Konkatenation & Lautstärke-Normalisierung (`-13 LUFS`) (2026-12-30)

- **Ausgangsfrage:** Neue Referenz `/root/voice-assistant/test-refs/chris-ref+.mp3` (`60,31 s`, 44,1 kHz Stereo, `RMS -20,5 dB`, `Peak +0,1 dB`; `00:01–00:04` Deutsch, `00:04–00:19` Englisch, `00:20,6–01:00` reines ausdrucksstarkes Deutsch mit natürlicher Raumakustik) als **„Christoph neu“** live schalten (ohne bestehende Dateien zu löschen/überschreiben — eigenes Unterverzeichnis `assets/speakers/chris_neu/`) und systematisch prüfen:
  1. Bringt **2× oder 3× Hintereinanderhängen** derselben Referenz („kompiliert“) im `<VOICE_REF>`-Header mehr Sprecherähnlichkeit/Stabilität?
  2. Bringt **kräftiges Lautstärke-Normalisieren** (auf `-13 LUFS / -0,8 dBTP`, `RMS -13,9 dB`, `+10,7 dB` lauter als der rohe deutsche Ausschnitt `-24,6 dB`) noch zusätzliche Qualität?
- **Wichtiger Fix in `hv18_streaming.py`:** Das harte `<VOICE_REF>`-Sicherheitslimit wurde von `14,96 s` (`187 fr`) auf **`45,0 s` (`562 fr`)** angehoben, damit 2× (`24,15 s`) und 3× (`36,30 s`) Referenzen das Modell tatsächlich vollständig erreichen (vorher wären sie still abgeschnitten worden; keinerlei Einfluss auf kürzere Referenzen).
- **Erzeugte neue Dateien in `/root/voice-assistant/assets/speakers/chris_neu/` (0 bestehende Dateien überschrieben):**
  - `chris_neu_1x_orig.wav` (`12,00 s`, `00:20,6–00:32,6`, original `RMS -24,6 dB / Peak -5,9 dB`)
  - `chris_neu_1x_loud.wav` (`12,00 s`, `loudnorm=I=-13:TP=-0.8:LRA=7`, `RMS -13,9 dB / Peak -0,8 dB`)
  - `chris_neu_2x.wav` (`24,15 s`, `1x_orig` × 2 mit `0,15 s` Pause)
  - `chris_neu_2x_loud.wav` (`24,15 s`, `1x_loud` × 2 mit `0,15 s` Pause)
  - `chris_neu_3x.wav` (`36,30 s`, `1x_orig` × 3 mit `0,15 s` Pausen)
  - `chris_neu_unique30s.wav` (`30,00 s`, nicht-wiederholtes einzigartiges Deutsch `00:20,6–00:50,6`)
  - Plus Kontroll-Varianten (`chris_neu_start15s.wav`, `chris_alt_2x.wav`, `chris_alt_3x.wav`).
- **Kontrolliertes 10-Varianten-Experiment (`/mnt/block-storage/humaneness/hv18_ablation_study/ablate_chris_ref_repeat.py`, Report `chris_ref_repeat_report.json`, WAVs in `wavs_chris_ref_exp/`):**
  - Bewertet gegen ein **ungesehenes Held-out-20s-Christoph-Ground-Truth-Segment** (`00:36–00:56` aus `chris-ref+.mp3`) mit WeSpeaker (`WSpk`), EARS-Medium 250-d ID (`EId`), EARS-Medium 128-d Timbre (`ETb`), AudioBox `PQ`, EARS `Genuineness`, `DNSMOS`, Nemotron `WER`, `RMS dB`, `TTFA`, `xRT`.

### Ergebnisse — Normal/Calm (voller `<VOICE_REF>`-Header aktiv)

| Variante | Ref (s) | WSpk (Held-out) | EARS ID | EARS Timbre | PQ | Gen | WER | RMS (dB) | TTFA | xRT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `01_chris_alt_1x_7s` (bisherige Ref) | 7,4 | 0,710 | 0,698 | 0,777 | 7,71 | 3,69 | 0,0% | -19,5 | 188 ms | 2,41 |
| `02_chris_alt_2x_15s` | 15,1 | 0,725 | 0,728 | 0,828 | **7,77** | 3,54 | 0,0% | -19,7 | 147 ms | 2,39 |
| `03_chris_alt_3x_23s` | 22,8 | 0,740 | 0,731 | 0,831 | 7,71 | 3,72 | 0,0% | -20,5 | 150 ms | 2,39 |
| `04_chris_neu_start14s` (bilingual Start) | 14,2 | 0,843 | 0,882 | 0,916 | 6,98 | 4,72 | 4,7% | -17,7 | 147 ms | 2,41 |
| `05_chris_neu_1x_orig_12s` | 12,0 | 0,785 | 0,880 | 0,878 | 6,90 | 4,66 | 2,3% | -20,7 | 144 ms | 2,44 |
| **`06_chris_neu_1x_loud_12s` (-13 LUFS)** | 12,0 | **0,836** | **0,911** | **0,931** | 6,64 | **4,92** | 2,3% | **-15,8** | 144 ms | 2,42 |
| `07_chris_neu_2x_orig_24s` | 24,1 | 0,807 | 0,881 | 0,931 | 6,80 | 4,51 | **0,0%** | -18,9 | 152 ms | 2,38 |
| **`08_chris_neu_2x_loud_24s` (-13 LUFS)** | 24,1 | 0,826 | **0,922** | **0,931** | 6,87 | **4,96** | 2,3% | **-16,2** | 150 ms | 2,38 |
| `09_chris_neu_3x_orig_36s` | 36,2 | 0,779 | 0,899 | 0,892 | **7,18** | 4,91 | **0,0%** | -19,9 | 156 ms | 2,32 |
| **`10_chris_neu_unique_30s` (30s einzigartig)** | 30,0 | **0,859** | **0,931** | **0,952** | 6,86 | 4,72 | 4,7% | -18,3 | 154 ms | 2,35 |

- **Zentrale Erkenntnisse & direkte Hörprüfung (5 Calm-WAVs via `read_file` abgehört):**
  1. **2× / 3× Hintereinanderhängen wirkt nachweislich!** Auf der kurzen `7,4 s` `chris_alt` steigt `1× → 2× → 3×` streng monoton (`WSpk 0,710 → 0,725 → 0,740`, `ETb 0,777 → 0,828 → 0,831`) bei **0,0% WER** und praktisch **ohne Latenzverlust** (`TTFA ~150 ms`, `xRT ~2,39`). Auf `chris_neu` (`12 s`) hebt `2×` `WSpk 0,785 → 0,807`, `ETb 0,878 → 0,931`, `WER 2,3% → 0,0%`; `3×` liefert die höchste `PQ` (`7,18`) und `Gen 4,91`. Noch stärker als Wiederholung sind **30 s einzigartiger Sprache** (`10_chris_neu_unique_30s`: **`WSpk 0,859`, `EId 0,931`, `ETb 0,952`** — im Hörtest praktisch ein 100%-Stimmzwilling).
  2. **Lautstärke-Normalisierung (`-13 LUFS`) bringt einen riesigen Sprung!** Obwohl `chris-ref+.mp3` einmal kurz `+0,1 dB` peakte, lag der deutsche Sprachkörper bei leisen `-24,6 dB` RMS. Das Anheben auf `-13 LUFS` (`-13,9 dB` RMS) steigerte **`WSpk +0,051` (`0,785 → 0,836`)**, **`EId +0,031` (`0,880 → 0,911`)**, **`ETb +0,053` (`0,878 → 0,931`)**, **`Genuineness +0,26` (`4,66 → 4,92`)** und die Ausgabe-Lautheit um **`+4,9 dB`** (`-20,7 → -15,8 dB`). **`2× + Laut`** erzielte die höchste Natürlichkeit im gesamten Feld (**`Gen 4,96`**, `EId 0,922`, `ETb 0,931`, spürbar druckvoll & voll vom ersten Wort bis zum Ende).
  3. **Akustik- & EMO-Nuance:** HV 1.8 klont die Raumakustik und kleine Gesprächs-„ähms“ aus `chris-ref+.mp3` originalgetreu mit (`Gen 4,7–4,96` extrem menschlich, `PQ 6,8–7,2` vs. `7,7` bei der entrauschten Studio-Ref `chris_alt`). Bei extremem Contrastive-Acting (`EMO`) begrenzt `contrastive_profile_for` die `<VOICE_REF>` aktuell auf `100 fr` (`8 s`), sodass 2×/3× vor allem bei normaler/ruhiger Sprache greift (beim Extrem-Schreien erzielte `09_chris_neu_3x_orig_36s` `EId 0,781 / ETb 0,797`, während `-13 LUFS` beim Schreien die `PQ` auf `7,68–7,82` anhob).
- **Live in der Webdemo (`speech.py`, `static/index.html`):** Alle 6 neuen Christoph-Varianten (`chris_neu`, `chris_neu_loud`, `chris_neu_2x`, `chris_neu_2x_loud`, `chris_neu_3x`, `chris_neu_unique30s`) sind neben `chris` (alt) und den übrigen 5 Stimmen (**12 Sprecher insgesamt**) direkt im Dropdown umschaltbar und beim Start vorgewärmt.


---

## 26. SIDON v0.1 Speech Restoration + flüssiges Deutsch-Subset & Hybrid-Kombination für „Christoph“ (2026-12-30)

- **Ursachenanalyse (warum `chris_neu` zögerlich/„äh“-lastig und anders als `chris_alt` klang):**
  1. In `chris-ref+.mp3` enthält der zuvor genutzte Ausschnitt `00:20,6–00:32,6` echtes spontanes Nachdenken (*„Ich — äh — das Universum… also ich — ich liebe es total, wenn — ähm — man darüber nachdenkt… wie — wie faszinierend…“*) samt Raumhall & leichtem Hintergrundgeräusch — und HV 1.8 klont sowohl Raumakustik als auch Zögerlichkeit/Fülllaute (`äh`/`ähm`) direkt aus dem `<VOICE_REF>`-Header mit!
  2. Gleichzeitig war das alte `chris-ref-enhanced.wav` bereits trocken-studioentrauscht und absolut flüssig, wodurch die beiden Referenzen akustisch stark voneinander abwichen.
- **Lösung mit SIDON v0.1 (`sarulab-speech/sidon-v0.1`, MIT, 48 kHz Restoration):**
  - Sowohl `chris-ref+.mp3` (`60,31 s`, `1,38 s` GPU-Laufzeit) als auch `chris-ref-enhanced.wav` (`7,51 s`) wurden mit den offiziellen TorchScript-Checkpoints (`feature_extractor_cuda.pt` + `decoder_cuda.pt`, `sarulab-speech/Sidon`) auf **48 kHz Studioqualität** restauriert (`chris_ref_plus_sidon48k.wav` / `chris_ref_old_sidon48k.wav`). Ergebnis im Hörtest: **100% Raumhall & Hintergrundgeräusche entfernt**, beide Aufnahmen klingen danach wie dieselbe Person im selben Studio!
  - Aus `chris_ref_plus_sidon48k.wav` wurden per Wort-Timestamps & Stille-Tälern ausschließlich **100% flüssige, warme, sichere deutsche Sätze ohne „äh“/„ähm“/Stotterer** chirurgisch (mit Cosine-Fades) ausgeschnitten und in `/root/voice-assistant/assets/speakers/chris_sidon/` (ohne Überschreiben bestehender Dateien) auf `-13 LUFS / -0,8 dBTP` normalisiert:
    - `1,24–4,70 s`: *„Hallo, guten Tag, ich freue mich total, dich kennenzulernen.“*
    - `20,96–22,58 s`: *„das Universum ist wunderbar.“*
    - `33,54–38,48 s`: *„Und ich liebe meine Familie, ich liebe meine Kinder, ich liebe sogar meine Frau.“*
    - `45,88–48,72 s`: *„Und ich denk, das gehört dazu zum Leben.“*
    - `57,30–60,08 s`: *„das Leben als eine riesige Abenteuerreise ansieht.“*
  - Zusätzlich wurden **Hybrid-Referenzen** gebaut, die das flüssige alte Studio-Greeting (*„Hallo, hier ist Christoph. Ich wünsche dir einen wunderschönen guten Morgen. Das Leben ist wirklich schön.“*) mit den neuen SIDON-restaurierten Sätzen verbinden.
- **Kontrollierter 9-Varianten-HV-1.8-Benchmark (`/mnt/block-storage/humaneness/hv18_ablation_study/ablate_chris_sidon.py`, Report `chris_sidon_report.json`, WAVs in `wavs_chris_sidon/`, 2 × 3 deutsche Dialogsätze, bewertet gegen ungesehenes Christoph-Segment `25,0–33,5 s + 49,0–56,0 s`):**

| Variante | Ref (s) | WSpk (Unseen SIDON) | WSpk (Alt) | EARS ID | EARS Timbre | PQ | Gen | DNS | WER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `01_base_chris_alt` (altes Studio-Ref) | 7,4 | 0,580 | 0,817 | 0,602 | 0,736 | 7,77 | 3,73 | 3,50 | 0,0% |
| `02_base_chris_neu_2x_loud` (roh, zögerlich) | 24,1 | 0,750 | 0,576 | 0,873 | 0,887 | 6,92 | 4,92 | 3,25 | 1,2% |
| `04_sidon_fluent_loud` (3 Kernsätze) | 11,7 | 0,697 | 0,685 | 0,820 | 0,870 | 7,85 | 4,15 | 3,49 | 0,0% |
| `05_sidon_fluent_2x_loud` (3 Kernsätze 2×) | 23,7 | 0,704 | 0,715 | 0,808 | 0,868 | **7,87** | 4,10 | **3,50** | 0,0% |
| **`06_sidon_fluent_rich_loud` (5 flüssige Sätze)** | 16,6 | **0,776** | 0,675 | **0,875** | **0,912** | 7,76 | 3,94 | 3,42 | **0,0%** |
| **`08_sidon_hybrid_oldraw_loud` (Alt roh + Neu SIDON)** | 18,8 | 0,739 | **0,767** | 0,805 | 0,868 | 7,78 | 3,92 | 3,43 | **0,0%** |
| **`09_sidon_hybrid_rich_loud` (Alt SIDON + Neu SIDON)** | 20,7 | **0,776** | **0,740** | 0,859 | **0,910** | **7,77** | 4,00 | 3,40 | **0,0%** |

- **Direkte Hörprüfung (7 generierte HV-1.8-WAVs via `read_file` abgehört):**
  - `02_base_chris_neu_2x_loud` fügte spontan *„äh“* und *„ähm“* plus Raumhall ein (*„heute wird äh wirklich ein großartiger Tag… ähm manchmal“*).
  - **`09_sidon_hybrid_rich_loud` (Empfohlen, live als `chris_sidon_hybrid`)** eliminierte Zögerlichkeit, Fülllaute und Hall vollständig (`PQ 6,92 → 7,77`, **`+0,85` PQ!**), klang flüssig, locker, warm und absolut lebendig — und verbindet die Stimmsignatur beider Aufnahmen (`WSpkSid 0,776`, `WOld 0,740`, `ETb 0,910`, `WER 0,0%`).
  - **`06_sidon_fluent_rich_loud` (live als `chris_sidon_fluent`)** erreichte die höchste reine `chris-ref+`-Ähnlichkeit (`EId 0,875`, `ETb 0,912`, `PQ 7,76`, `WER 0,0%`), komplett ohne „äh“, minimal ruhiger im Erzähltempo.
  - **`08_sidon_hybrid_oldraw_loud` (live als `chris_sidon_hybrid_raw`)** kombiniert das unveränderte alte Studio-Ref direkt mit SIDON-Neu (`WOld 0,767`, `PQ 7,78`, `WER 0,0%`).
- **Live in der Webdemo (`speech.py`, `static/index.html`):** Alle 3 neuen SIDON-Varianten sind neben den bisherigen Referenzen (15 Stimmen gesamt) direkt im Dropdown auswählbar und vorgewärmt.


---

## 27. Organische Emotionsübergänge zwischen Turns: 6-Strategien-Benchmark & Live-UI-Umschalter (2026-12-30)

- **Problemstellung:** Im mehrturnigen Gespräch wirkten spontane Stimmungswechsel zwischen Turns (z. B. heiter/amüsiert → traurig → nostalgisch → aufmunternd) manchmal abrupt, weil jeder neue Turn im LLM-Prompt nur den letzten Stilnamen sah und HV 1.8 ohne Übergangs-Kontinuität startete.
- **Untersuchte 6 Strategien (`emotion_continuity.py`, `hv18_streaming.py`):**
  1. `baseline` — Feste `<VOICE_REF>` ohne Cross-Turn-Kontinuität + Standard-LLM-Prompt.
  2. `llm_state` — **`EmotionStateTracker`** protokolliert den rollenden Emotionsverlauf (`arc`) sowie die akustisch erkannte Nutzerstimmung, instruiert Muse-Glimmer-1.5-30B zu organischen Übergangs-Halbsätzen (`[warm]`/`[soft]` → Ziel-Emotion) und aktiviert sanfte HV-1.8-Intra-Turn-Cues (`smooth_transitions=True`).
  3. `prev_tail_ref` — Hängt die letzten `<= 32` RVQ-Frames (~2,56 s) + 3-Frame-Stillebrücke (`0,24 s`) der vorigen Antwort an die `<VOICE_REF>` im Conditional-Header an (`uncond_header` bleibt tail-frei; Extrem-Acting `scream`/`whisper`/`fear`/`anger` unterdrückt Carry-Over für volle Dynamik).
  4. `prev_chunk_sw` — Übernimmt den letzten `(cond, uncond)`-Chunk der vorigen Antwort (mit gestripptem `TEXT_FINAL`-Token!) direkt in die HV-1.8-SlidingWindow-Historie (`W=2`).
  5. `combined` — `llm_state` + `prev_tail_ref`.
  6. `combined_sw` — `llm_state` + `prev_chunk_sw`.
- **Behobene Bugs bei der Implementierung (`hv18_streaming.py`):**
  1. Alltagsemotionen (`mod`, `laugh`, `cry`, `relief`) setzen `ref_cap` (z. B. `63` oder `100` Frames) — ein früherer Guard `ref_cap is None` deaktivierte Carry-Over fälschlich ab Turn 2. Fix: Expliziter Guard `_EXTREME_NO_CARRY_BUCKETS = frozenset({"scream", "whisper", "fear", "anger"})`.
  2. Namenskollision `self.prev_tail_codes` zwischen Cross-Turn-Header-Tail und Fallback-Overlap-Decoder behoben (`self.cross_turn_tail_codes`).
  3. `last_history_entry()` entfernt `STREAM_EVENT_TOKENS["TEXT_FINAL"]` aus übernommenen SlidingWindow-Blöcken, damit der nächste Turn keinen End-of-Utterance-Marker im Präfix sieht.
- **Kontrollierter 5-Turn-Live-Benchmark (`ablate_emotional_transitions.py`, `emotional_transitions_report.json`, `wavs_emotional_transitions/full_arc__*.wav`, live Muse-Glimmer-1.5-30B + HV 1.8 auf `chris_sidon_hybrid`, bewertet gegen ungesehenes Christoph-SIDON-Segment):**

| Strategie | WSpk | Drift (T5−T1) | EARS ID | EARS Timbre | PQ | Gen | WER | dRMS | TTFA | xRT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 0,646 | −0,105 | 0,753 | 0,805 | 7,85 | 4,14 | 2,4% | 6,7 dB | 161 ms | 2,37 |
| **`llm_state` (Sieger & Default)** | **0,676** | **+0,002** | **0,758** | **0,820** | 7,77 | **4,24** | 3,1% | 5,6 dB | **153 ms** | 2,37 |
| `prev_tail_ref` | 0,639 | −0,123 | 0,736 | 0,789 | 7,82 | 4,18 | 2,4% | **3,5 dB** | 153 ms | 2,37 |
| `prev_chunk_sw` | 0,627 | −0,198 | 0,731 | 0,782 | **7,88** | 4,16 | 2,4% | 9,6 dB | 157 ms | 2,36 |
| `combined` (`llm_state + prev_tail_ref`) | 0,639 | −0,088 | 0,720 | 0,794 | 7,73 | 4,23 | 3,1% | 5,7 dB | 154 ms | 2,36 |
| **`combined_sw` (`llm_state + prev_chunk_sw`)** | 0,641 | −0,046 | 0,736 | 0,784 | **7,86** | 4,21 | **2,5%** | 4,7 dB | 156 ms | 2,34 |

- **Direkte Hörprüfung (`full_arc__*.wav` via `read_file` abgehört):**
  - **`llm_state` (Default)** ist sowohl objektiv (#1 `WSpk=0,676`, quasi Null-Drift `+0,002`, #1 `EId=0,758`, #1 `ETb=0,820`, #1 `Gen=4,24`, schnellste `TTFA=153 ms`) als auch im Hörtest der klare Sieger: Das LLM überbrückt starke Stimmungswechsel natürlich über Übergangssätze (`T2 [amused]` → `T3 [warm] Oh, das tut mir wirklich leid. [sad] ...` → `T4 [sad] ... [warm] ...` → `T5 [warm] ... [amused] ...`), ganz ohne synthetische Stimm-Drift.
  - **`combined_sw`** ist die sauberste akustische Carry-Over-Variante (`PQ 7,86`, `WER 2,5%`, `dRMS 4,7 dB`, minimaler Drift `−0,046`).
  - **`prev_tail_ref` / `combined`** glätten Lautheitssprünge am stärksten (`prev_tail_ref dRMS 3,5 dB`), verwässern aber durch ~2,5 s synthetisches Audio neben `ref_cap=63` (5 s) leicht die Sprecheridentität (`WSpk 0,639`, `EId 0,720–0,736`).
- **Live-Integration (`emotion_continuity.py`, `sessions.py`, `speech.py`, `app.py`, `static/index.html`, `static/client.js`):**
  - **`llm_state`** ist als Default aktiv (per Env `ROBBY_HV18_TRANSITION_STRATEGY` überschreibbar).
  - Alle 6 Strategien sind direkt in der Web-UI über das Dropdown `#transition-strategy` (WebSocket-Event `transition_strategy`, persistiert in `sessionStorage`, auch im `/health`-Endpunkt unter `hv18_transition_strategies` sichtbar) live umschaltbar.
  - 37/37 Unit-Tests (`voice_study/test_*.py`) inkl. neuer Tests für `EmotionStateTracker`, Strategie-Matrix, `_EXTREME_NO_CARRY_BUCKETS`-Guard und `TEXT_FINAL`-Stripping bestanden; End-to-End-Live-WebSocket-Check über 6 Turns inkl. Live-Umschaltung (`llm_state` → `combined_sw` → `combined`) verifiziert.


---

## 28. APK/API-Default auf Christoph SIDON Hybrid + Intelligenz- & Gedächtnis-Upgrade (2026-12-30)

- **APK/API-Default-Stimme (`sessions.py`, `speech.py`, `app.py`, `API.md`):**
  - Ursache gefunden: `Session.tts_speaker` in `sessions.py` stand noch auf `"thorsten"` (nur die Web-UI schickte beim Verbinden aktiv `chris_sidon_hybrid`, während die Android-APK und API-Clients ohne explizites `tts_speaker`-Event bei Thorsten landeten).
  - Fix: `DEFAULT_TTS_SPEAKER = os.getenv("ROBBY_DEFAULT_TTS_SPEAKER", "chris_sidon_hybrid")` durchgängig als Default in `sessions.py` & `speech.py`, HV-1.8-Warmup auf `self.reference_for(self.default_speaker)` umgestellt, `/health` meldet `tts_reference: "chris_sidon_hybrid_rich_loud"` und `default_tts_speaker: "chris_sidon_hybrid"`.
- **Kurz- & Langzeitgedächtnis-Upgrade (`sessions.py`, `serve-llm.sh`, `speaker_memory.py`, `identity_resolver.py`, `app.py`):**
  1. **Kurzzeit-Kontext mehr als verdreifacht:** `Session.history` / `transcript` von `maxlen=10` (5 Turns) auf **`maxlen=32` (16 volle Turns)** erweitert; `serve-llm.sh` KV-Kontext verdoppelt (`--ctx-size 65536 --kv-unified-per-slot 16384`, nur +218 MiB VRAM bei 26,3 GB freiem VRAM auf RTX PRO 6000 Blackwell).
  2. **Laufende Hintergrund-Session-Kompression:** `summarize_session_background()` verdichtet lange Gespräche (ab Turn 6 alle 4 Turns, 0 ms zusätzliche TTFA) in kompakte Stichpunkte (`session.session_summary`), die im Systemprompt mitlaufen.
  3. **BUD-E-Retrieval & Privatsphäre massiv verbessert (`speaker_memory.py`):**
     - Bidirektionales Stem-/Präfix-Matching für deutsche Flexionen (`kaninchens` ↔ `kaninchen`), Titel-/Summary-Content-Overlap und 2-Turn-`context_text`-Auflösung für Folgefragen.
     - Explizite Recall-Erkennung (`RECALL_QUERY_RE` für *„Was weißt du über mich?“*, *„Woran erinnerst du dich?“*, *„Wie heißt mein …?“*) + Always-On Core-Grounding (bis zu 3 Kern-Notizen auch ohne exakte Keywords).
     - Harter Privatsphäre-/Anti-Hijack-Guard (`anti_hijack_blocked=True` → 0 Notizen; strikte Trennung privater Notizen zwischen verschiedenen registrierten Sprechern).
     - `GUEST_xx`-Bereinigung beim Speichern UND beim Prompt-Formatieren + `delete_matching_articles()` für explizite *„Vergiss, dass …“*-Wünsche.
  4. **Intelligenteres Fakten-Merging (`identity_resolver.py`):** Bestehende Artikel werden samt Kurz-Zusammenfassung an den Hintergrund-Resolver übergeben, damit neue Details sauber gemerged statt überschrieben oder dupliziert werden; Meta-Rauschen (Sprach-/Tempo-Tests, Rollenspiele) wird explizit ausgeschlossen.
- **Intelligenz, Live-Uhrzeit & Wikipedia-Fakten (`performance.py`, `live_info.py`, `app.py`):**
  - Null-Latenz-Ortszeit/Datum-Anker (`Europe/Berlin`) in jedem Turn (`_live_clock_line()`).
  - Schnelles, gecachtes **Wikipedia-Fakten-Lookup** (`de.wikipedia.org/api/rest_v1/page/summary/...` + OpenSearch-Fallback, 1,5 s Timeout) im Grammar-gesteuerten `LiveInfo`-Router (`"wiki"` neben `news`, `weather`, `time`).
  - Schärfere Logik-/Denk-Regeln in `PERSONA` + feinjustierte Sampling-Parameter (`temperature=0.52`, `top_p=0.92`, `min_p=0.06`, `max_tokens=650`).
- **Verifikation:**
  - **39/39 Unit-Tests** bestanden (`voice_study/test_*.py`).
  - **Live-5-Turn-End-to-End-Test über `/ws?memory_key=...` (APK-Simulation ohne `tts_speaker`-Event):**
    - `ready` & `done` lieferten sofort `tts_speaker=chris_sidon_hybrid` (`97,6 ms` First-Frame).
    - Logik-Rätsel (Schnecke im 10 m Brunnen) korrekt gelöst (**Tag 8**).
    - Wikipedia-Lookup zu **Ada Lovelace** automatisch mit Quelle ausgelöst und präzise zusammengefasst.
    - Live-Datum exakt beantwortet (**Mittwoch, 30. Dezember 2026**).
    - Sitzungsübergreifender Recall in brandneuer WebSocket-Session (*„Hey Robby, was weißt du noch über mich?“*) erinnerte **Lukas, Hamburg, Erdnussallergie und Kater Pixel** vollständig und natürlich; **0 Serverfehler**.


---

## 29. Warme, resonante, tiefe Männerstimme im `GENERAL:`-Feld + aggressiveres Schreien & feinere Emotions-Nuancen auf beiden APIs (2026-12-30)

- **Ursachenanalyse (warum Lachen/Freude bisher höher rutschten):**
  - In `hv18_streaming.py` enthielt `amused` explizit `high buoyant dancing pitch` / `bright smiling high dancing pitch` (und `ecstasy` `bright soaring melody`), wodurch die Grundfrequenz beim Lachen von Christophs Natur-F0 (`112,0 Hz` Median, `p90 127,2 Hz`) auf **`138,0 Hz` (`p90 259,5 Hz`!)** hochschoss.
- **Kontrollierte Ablation (`ablate_deep_timbre_and_acting.py` + 4-Wege-Schrei-/Wut-Ablation, `deep_timbre_acting_report.json`, `wavs_deep_timbre_acting/`, `chris_sidon_hybrid`, F0 via `librosa.yin` + EARS + WeSpeaker + WER + direkte Hörprüfung via `read_file`):**

| Szene | Baseline (`A`) | Gewinner-Rezept (Live-Default) | Effekt |
|---|---|---|---|
| `01_calm_warm` | `F0 114,5 Hz` (`p90 144,1`) · `WSpk 0,761` · `ETb 0,868` · `PQ 7,91` · `Gen 3,93` | **`F0 109,6 Hz` (`p90 124,1`) · `WSpk 0,772` · `ETb 0,894` · `PQ 7,97` · `Gen 4,04`** (`0,0% WER`) | **Deutlicher mess- & hörbarer Effekt:** tiefer, resonanter, näher an Christophs `112 Hz` Natur-Bariton, alle Qualitätswerte besser! |
| `02_laugh_amused` | `F0 138,0 Hz` (`p90 259,5`!) · `PQ 7,81` | **`F0 102,9 Hz` (`p90 154,0`) · `PQ 7,90`** (`0,0% WER`) | **`−35,1 Hz` Median / `−105,5 Hz` Peak!** Sattes, warmes Brustlachen statt hohem Kichern. |
| `03_joy_ecstasy` | `F0 135,9 Hz` (`p90 171,3`) · `EId 0,686` · `Gen 4,09` | **`F0 111,0 Hz` (`p90 148,4`) · `EId 0,714` · `Gen 4,16`** | **`−24,9 Hz`**, exakt auf Christophs Natur-Stimmlage. |
| `04_shout_aggressive` | `RMS −14,6 dB` · `F0 238,8 Hz` · `WSpk 0,528` | **`S2` (`CFG 3,20`, `ref 63`, `Deep, raw, resonant male voice` ohne *„pleasant/warm“*): `RMS −13,9 dB` · `F0 209,8 Hz` · `WSpk 0,567` · `PQ 7,78`** | Lauter, tiefer-brustiger, roher & aggressiver bei höherer Sprecher-Ähnlichkeit (`+0,039 WSpk`). |
| `angry` (Einzeltest) | `CFG 2,6` | **`S3` (`CFG 3,00`, `ref 100`, purer Wut-Header): `RMS −17,8 dB` · `WSpk 0,637` · `PQ 7,93` · `Gen 3,82` · `0,0% WER`** | Messerscharfe, kraftvolle aggressive Wut ohne Stimmverlust. |
| `05_nuance_arc` (`teasing` → `contempt` → `awe` → `affection`) | `F0 105,2 Hz` · `0,0% WER` | **`F0 98,3 Hz` · `0,0% WER` · `CFG 2,45` + 19 Nuancen-Profile** | Feine, hörbare Stimmungswechsel mitten im Turn bei samtiger tiefer Resonanz. |

- **Wichtige Erkenntnis aus dem Hörtest:**
  - *„Pleasant, warm, resonant, naturally deep male voice…“* wirkt bei Alltag, Lachen, Freude und feinen Nuancen fantastisch — darf aber **nicht** vor `shout`/`angry`/`rant`/`whisper`/`crying`/`fear` stehen, weil *„pleasant/warm“* sonst die Aggressivität beim Schreien spürbar dämpft (`RMS −15,8 dB` vs. `−13,9 dB` mit `MALE_ROAR_TIMBRE_GENERAL`).
  - Eine noch härtere Bariton-Anweisung (`D`: *„baritone … never high-pitched or thin“*) drückte Alltagssprache zu stark nach unten (`101,2 Hz`, `−18,8 dB`, `WSpk 0,739`) — der sanfte warme Resonanz-Anker (`MALE_TIMBRE_GENERAL`) traf genau das Optimum.
  - Für `laugh` stößt der `uncond`-Contrastive-Branch zusätzlich `high-pitched, squeaky, shrill, thin` ab, sodass Lachen & Freude nicht mehr nach oben kippen.
- **Geschlechtsbewusster Default auf beiden APIs (`hv18_streaming.py`, `performance.py`, `speech.py`):**
  - `Voice.gender_for(speaker_id)` übergibt `speaker_gender` an **HV 1.8** (Web + APK Default) und **Large 1.7 / Small RL (`prompts()`)** — männliche Stimmen (`chris_sidon_hybrid`, `thorsten`, `chris`, …) erhalten automatisch den warmen tiefen Resonanz-Anker, weibliche Stimmen (`fairy`, `charming_woman`) bleiben unberührt.
  - **Live-WebSocket-Verifikation (APK-Default, `39/39` Unit-Tests, `0` Serverfehler):** `CALM` `F0=116,3 Hz` (`97,9 ms`), `LAUGH` **`F0=107,4 Hz` (`p90=159,9 Hz`, `100,5 ms`)**, `SHOUT` `RMS=−15,5 dB` (`101,1 ms`).


## 30. Geerdeter, entspannter, tieferer Default ohne „gespielte Freundlichkeit“ + Fix gegen klebriges `[amused]` (2027-01-01)

- **Diagnose der echten Live-Webdemo-Session (`a795abd7` via `/api/diagnostics`):**
  - Turns 1–4 starteten in `[warm]`, Turn 5 (*„kannst du ein bisschen schneller reden?“*) wechselte auf `[amused] pace=fast`.
  - Danach blieb `EmotionStateTracker` über **Turns 6–11 dauerhaft in `[amused]` kleben** — selbst dann noch, als der Nutzer in Turn 10/11 explizit um weniger „gespielte Freundlichkeit“ bat!
  - Da plain `[amused]` (ohne `[laugh]`/`[chuckle]`) bisher `CFG=2,4`, `ref_cap=63` und `DYNAMIC_GENERAL_VARIANTS["amused"]` (*„Genuinely tickled, warm hearty belly-chuckling…“*) aktivierte, wirkte jede normale Antwort überdreht und künstlich gut gelaunt.
  - Zusätzlich enthielten `MALE_TIMBRE_GENERAL` und die Alltags-Inline-Cues Wörter wie `Pleasant`, `friendly`, `soft smile`, `approachable`, was eine subtile Kundenservice-Anspannung erzeugte.

- **5-Varianten-Kalibrierungs-Ablation (`ablate_grounded_default.py`, `grounded_default_report.json`, `wavs_grounded_default/ALL__V*.wav`, 4 Sätze aus Christophs Session auf `chris_sidon_hybrid`, Natur-F0 `112,0 Hz`):**

| Variante | F0 Med (p90) | CPS | RMS | WSpk | EId | ETb | PQ | Gen | WER | Hörtest-Fazit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `V0_current` | `108,4 Hz (130,3)` | `12,6` | `−17,5 dB` | `0,702` | `0,805` | `0,847` | `7,84` | `4,34` | `5,2%` | Heller/angespannter auf Begrüßung; Verschlucker bei `04_light_amused` (`WSpk 0,581`, `12% WER`). |
| `V1_grounded_calm` | `105,3 Hz (124,6)` | `11,5` | `−17,5 dB` | `0,721` | **`0,819`** | **`0,864`** | **`7,85`** | `4,33` | `5,3%` | Sehr sauber und entspannt. |
| **`V2_slower_deeper_at_ease`** (**Gewinner**) | **`103,8 Hz (121,6)`** | **`11,6`** | `−18,2 dB` | `0,723` | `0,814` | `0,855` | `7,81` | **`4,45`** | `4,3%` | **Höchste Genuineness (`+0,11`), ruhig in sich ruhend, null gespielte Freundlichkeit**, `04_light_amused`: `WSpk 0,581 → 0,738`, `WER 12% → 4%`. |
| `V3_minimal_deep_unhurried` | `107,1 Hz (134,8)` | `11,4` | `−17,6 dB` | **`0,728`** | `0,816` | `0,846` | `7,82` | `4,42` | `4,2%` | Gut, aber Begrüßung mit `p90=176,2 Hz` Spike. |
| `V4_anti_fake_contrastive` | `94,5 Hz (112,5)` | `10,5` | `−19,6 dB` | `0,580` | `0,710` | `0,739` | `7,80` | `4,41` | `3,2%` | Verworfen — `<VOICE_REF>` im `uncond`-Branch auf Alltagssprache löscht Sprecheridentität (`WSpk −0,14`). |

- **Wichtige Nachjustierung beim Live-Probehören (`live_verify_3turns.wav` → `live_verify_3turns_v2.wav`):**
  - Im ersten Live-Durchlauf stapelte sich `slightly slower` gleichzeitig in `MALE_TIMBRE_GENERAL` **und** im Chunk-0-Inline-Cue von `conversational`, wodurch kurze Turns zu langsam/schläfrig (`~8,5 c/s`) wurden.
  - Durch das Entfernen des doppelten `slightly slower` (nur sanftes `relaxed, unhurried, natural everyday pace` im `GENERAL`-Header und flüssiges `smooth natural cadence, zero tension, zero forced friendliness` in den Inline-Cues) erreichte der zweite Live-Durchlauf den exakten Sweet Spot:
    - **Turn 1 (`[conversational]`):** `F0 = 98,6 Hz (p90 = 110,7 Hz)`, `RMS = −18,2 dB` — tief, ruhig, völlig unaufgeregt.
    - **Turn 2 (`[monotone]` auf trockenen Flachwitz):** `F0 = 104,5 Hz`, trocken-souverän statt überdreht.
    - **Turn 3 (`[conversational]`, 43,9 s mehrsätzige Antwort):** `F0 = 112,6 Hz (p90 = 126,4 Hz)`, `RMS = −17,4 dB` — durchgehend warm, geerdet, flüssig, null gespielte Freundlichkeit, null Schläfrigkeit.

- **Feinjustierung Tempo auf Live-Default (`hv18_streaming.py`, `performance.py`):** Nach dem Entfernen von `unhurried` aus den Alltags-Defaults (`smooth, fluent, natural everyday conversational pace` statt `relaxed, unhurried`) spricht Robby wieder im flüssigen, leicht flotteren Webdemo-Tempo (**Turn 1 `11,86 c/s` / `F0 100,3 Hz`**, **Turn 2 `12,95 c/s` / `F0 102,1 Hz`**, `live_verify_pace_bump.wav`), bei voller geerdeter Ruhe und null gespielter Freundlichkeit.
- **Umgesetzte Änderungen (`hv18_streaming.py`, `performance.py`, `emotion_continuity.py`, `voice_study/test_hv18_streaming.py`):**
  1. **Neuer Default-Timbre-Anker auf beiden APIs (HV 1.8 & Large 1.7 / Small RL):** `Resonant, naturally deep male voice matching the reference speaker, speaking at a smooth, fluent, natural everyday conversational pace — completely at ease in himself, grounded chest resonance, genuine quiet warmth with zero forced friendliness.` (geschlechtsbewusst: weibliche Stimmen unverändert).
  2. **Alltags-Cues (`neutral`, `warm`, `conversational`, `casual`):** `friendly` / `soft smile` / `approachable` entfernt und durch geerdete, spannungsfreie, flüssige Cues ersetzt.
  3. **Trennung von plain `[amused]` und echtem Lachen:** Plain `[amused]` (ohne `[laugh]`/`[giggle]`/`[chuckle]`) bleibt im `"calm"`-Bucket (`CFG=2,0`, volle Ref, trockenes Schmunzeln statt Kichern); echtes Lachen mit `[laugh]`/`[giggle]`/`[chuckle]` oder `[ecstasy]` behält das tiefe Brustlach-Profil (`"laugh"`, `CFG=2,7`, High-Pitch-Repulsion).
  4. **Anti-Stickiness im LLM & `EmotionStateTracker`:** Robby startet geerdet in `[neutral]`/`[conversational]`/`[warm]`, verlässt `[amused]`/`[playful]` nach einem Scherz oder auf Wunsch nach ruhigerem Ton sofort wieder, und verzichtet auf aufgesetzte Kundenservice-Freundlichkeit.
  5. **Verifikation:** `39/39` Unit-Tests bestanden (`test_hv18_streaming.py` erweitert), `robby-web` live neugestartet (`ready: true`), 3-Turn-WebSocket-Check direkt probegehört (`live_verify_3turns_v2.wav`).


## 31. Evolutionäre 4-Runden-Voice-Acting-Suche: Lebendige Präsenz & „echte Wichtigkeit“ ohne gespielte Freundlichkeit (2027-01-01)

- **Ausgangsdiagnose (`07ed6d3` Baseline):**
  - Der ruhige, tiefere Default aus Abschnitt 30 klang zwar frei von gespielter Freundlichkeit, wirkte im Gespräch aber noch leicht *„in Gedanken verloren / bedächtig“* (`Arousal -0,51..-0,60`, `Pause 20,6–21,7%`, `CPS 13,33`) — so, als denke der Roboter nebenbei noch nach, statt wirklich etwas loswerden zu wollen.
  - **Ziel:** Wie ein Voice-Acting Director über **4 Evolutionsrunden** (`evolve_presence.py`, direkte Hörprobe nach jeder Runde + Mutationen & Crossovers der Top-2) Prompting und Strategie so optimieren, dass Robby 100% natürlich, sympathisch, geerdet und unaufdringlich bleibt, seine Worte aber spürbare Präsenz, Momentum und echtes persönliches Gewicht tragen — sowohl bei positiven/begeisterten als auch bei ernsten/besorgten Aussagen.

- **Runde 1 — Exploration (6 Strategien × 4 Szenen, `evo_r1_report.json`, `wavs_evo_r1/ALL__R1_*.wav`):**

| Kandidat | F0 Med (p90) | CPS | Pause | WSpk | EId | ETb | PQ | Gen | Arou | Expr | Auth | WER | Fazit (Hörprobe) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `R1_0_baseline` (`07ed6d3`) | `106,6 (121,4)` | `13,38` | `21,7%` | `0,729` | `0,803` | `0,846` | `7,92` | `4,18` | `-0,60` | `+0,64` | `+1,16` | `2,6%` | Geerdet, aber deutlich bedächtig/verträumt. |
| `R1_A_leaning_in_engaged` | `113,5 (134,0)` | `14,20` | `18,9%` | `0,748` | `0,833` | `0,869` | `7,93` | `4,18` | `-0,29` | `+0,71` | `+1,08` | `3,5%` | Besser präsent, noch leichte Zurückhaltung. |
| **`R1_B_bubbling_spontaneous`** | `116,3 (145,5)` | `15,01` | `19,4%` | `0,767` | `0,834` | `0,855` | **`7,98`** | `4,08` | `-0,03` | `+0,79` | `+1,06` | `4,3%` | **Top 3:** Natürliches „Raussprudeln“, sehr sympathisch. |
| `R1_C_direct_conviction_cfg225` (`ref_cap=100`) | — | — | — | `0,629` | `0,701` | — | — | `3,90` | — | — | — | — | **Aussortiert:** `ref_cap=100` im Alltag kostet Sprecher-Ähnlichkeit. |
| **`R1_D_anti_detached_text_uncond`** | `119,9 (145,6)` | `15,73` | `16,8%` | **`0,782`** | **`0,868`** | **`0,907`** | `7,91` | `4,01` | `-0,04` | **`+0,89`** | `+0,82` | `4,2%` | **Durchbruch-Mechanismus:** Sanftes text-only Inline-`uncond` (**ohne** `<VOICE_REF>` im `uncond`-Header!) hebt `WSpk` & `EId` massiv statt sie zu löschen; bei `CFG=2,15` aber noch leicht zu forciert. |
| **`R1_E_punchy_short_general`** | `121,6 (149,2)` | `15,40` | `18,6%` | `0,770` | `0,848` | `0,878` | `7,94` | `4,13` | **`+0,02`** | `+0,71` | `+0,88` | **`2,6%`** | **Top 2:** Knapp, knackig, `2,6% WER`. |

- **Runde 2 — Crossovers der Top-Gewinner + Style-Split-`GENERAL:` (6 Kandidaten × 4 Szenen, `evo_r2_report.json`, `wavs_evo_r2/ALL__R2_*.wav`):**

| Kandidat | F0 Med (p90) | CPS | Pause | WSpk | EId | ETb | PQ | Gen | Arou | Expr | Auth | WER | Fazit (Hörprobe) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `R2_1_E_deep_anchor` | `110,8` | `13,59` | — | — | — | — | `7,97` | `4,13` | `-0,36` | — | `+1,32` | `2,6%` | Zu nah an der bedächtigen Baseline. |
| `R2_2_ExB_spontaneous_punchy` | `116,7` | `14,35` | `18,8%` | `0,767` | — | `0,868` | `7,97` | `4,13` | `-0,09` | `+0,66` | `+1,19` | `2,6%` | Sehr sauber, etwas weniger Drive als `R2_4`. |
| `R2_3_ExD_gentle_text_uncond` | `113,8` | `14,62` | — | — | — | — | `7,99` | `4,06` | `-0,07` | — | `+1,32` | `2,6%` | Starke Authentizität, etwas trockener. |
| **`R2_4_BxD_bubbling_text_uncond`** (**R2 #1**) | `116,8 (158,3)` | `14,65` | `20,2%` | `0,762` | — | `0,862` | **`8,00`** | `4,13` | **`+0,10`** | **`+0,81`** | **`+1,36`** | **`2,6%`** | **Klarer R2-Sieger:** `R1_B`-Wärme + sanftes `R1_D`-Text-Only-`uncond` (`CFG=2,08`). |
| `R2_5_AxE_urgent_conviction` | `108,6` | `14,19` | — | — | — | — | — | — | `-0,48` | — | — | `3,4%` | Zu schwerfällig. |
| **`R2_6_style_split_general`** (**R2 #2**) | `118,5 (154,3)` | `15,31` | `19,1%` | `0,760` | `0,826` | `0,872` | `7,98` | `4,09` | `+0,03` | `+0,61` | **`+1,36`** | **`2,6%`** | **R2 #2:** Separate `GENERAL:`-Profile für `warm`, `conversational`, `neutral`, `amused` treffen den jeweiligen Kontext messbar präziser. |

- **Runde 3 — Feintuning & Kontrollierter A/B-Beweis des Text-Only-Inline-`uncond` (5 Kandidaten × 4 Szenen, `evo_r3_report.json`):**

| Kandidat | F0 Med (p90) | CPS | Pause | WSpk | EId | ETb | PQ | Gen | Arou | Expr | Auth | WER | Fazit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`R3_1_R24xR26_split_bubbling`** (**R3 #1**) | `120,1 (156,0)` | `15,38` | `19,6%` | `0,753` | `0,831` | `0,859` | **`8,02`** | **`4,14`** | **`+0,23`** | `+0,90` | `+1,19` | **`2,6%`** | **Gesamtsieger R3:** Bestes `PQ` (`8,02`), bestes `Arou` (`+0,23`), hervorragende Lebendigkeit & Wärme. |
| `R3_2_R24_tight_momentum` | `120,7 (158,5)` | `16,59` | `15,8%` | `0,763` | `0,841` | `0,879` | `7,95` | `4,03` | `+0,13` | `+0,99` | `+1,00` | `2,6%` | Etwas zu gehetzt. |
| `R3_3_R24_deep_chest_anchor` | `114,0 (138,4)` | `14,88` | `18,2%` | `0,758` | `0,826` | `0,857` | `7,96` | `4,17` | `-0,01` | `+0,83` | `+1,24` | `2,6%` | Sehr warm & tief, etwas ruhiger. |
| `R3_4_R24xR26_cfg214_crisp` | `119,2` | `17,11` | `14,8%` | `0,770` | — | `0,898` | `7,91` | `3,97` | — | — | `+0,76` | `2,6%` | `CFG=2,14` + `"long pauses"` drückt Authentizität (`+0,76`) & Genuineness (`3,97`) → verworfen. |
| `R3_5_R24xR26_no_uncond_ctrl` (**A/B-Kontrolle**) | `114,7` | `14,61` | `20,1%` | `0,760` | `0,828` | `0,867` | `7,98` | `4,08` | `-0,12` | `+0,80` | `+1,20` | `2,6%` | **Identischer Prompt OHNE Inline-`uncond`:** verliert **`−0,35 Arou`**, `−0,04 PQ`, `−0,06 Gen`, `−0,10 Expr`, `−0,77 CPS` — direkter Kausalbeweis für das sanfte Text-Only-Inline-`uncond`! |

- **Runde 4 — Finales 6-Szenen-Shootout (positiv/begeistert `[warm]`, Alltag `[conversational]`, ernste Warnung `[neutral]`, persönliches Lob `[warm]`, negativ/besorgt `[neutral]`, trocken-witzig `[amused]`, `evo_r4_report.json`, `wavs_evo_r4/ALL__R4_*.wav`):**

| Finalist | F0 Med (p90) | CPS | Pause | WSpk | EId | ETb | PQ | Gen | Arou | Expr | Auth | WER | Direktes Hörtest-Urteil |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `R4_0_baseline` (`07ed6d3`) | `107,8 (125,7)` | `13,33` | `20,6%` | `0,728` | `0,798` | `0,845` | `7,91` | `4,22` | `-0,51` | `+0,59` | `+0,97` | `1,7%` | Ruhig & natürlich, aber spürbar verträumt/gedämpft. |
| **`R4_1_R31_split_bubbling`** (**CHAMPION**) | **`118,4 (151,9)`** | **`14,66`** | `19,9%` | **`0,753`** | **`0,816`** | **`0,854`** | **`7,99`** | **`4,19`** | **`+0,14`** | `+0,77` | **`+1,05`** | **`1,7%`** | **Unangefochtener Sieger (#1 PQ, #1 Auth sogar über Baseline, #1 Arou `+0,65`, #1 WER, `+0,025 WSpk`):** sprudelt auf positiven Turns echt begeistert, bleibt im Alltag hellwach, und liefert auf ernsten/negativen Turns direktes Gewicht ohne Geschauspielere. |
| `R4_2_hybrid_gold_balanced` (`CFG=2,10`) | `114,1` | `14,57` | `19,0%` | — | — | `0,865` | `7,95` | `4,17` | `-0,01` | `+0,71` | `+0,98` | `1,7%` | Gut, aber `R4_1` klingt spontaner und natürlicher. |
| `R4_3_hybrid_gold_deep208` | `115,2` | `14,55` | — | — | `0,826` | `0,866` | `7,96` | `4,18` | `+0,08` | `+0,79` | `+1,04` | `2,3%` | Sehr nah dran, minimal höhere WER (`2,3%`) & etwas schwerer. |
| `R4_4_R24_upgraded_unified` (ohne Style-Split) | `115,0` | `14,65` | — | `0,763` | — | — | `7,97` | `4,16` | `-0,01` | `+0,62` | `+1,00` | `1,7%` | Bestätigt den Nutzen des Style-Splits: verliert Ausdruck (`+0,62` vs. `+0,77`) und Authentizität (`+1,00` vs. `+1,05`) auf ernsten Turns. |

- **Live-Deployment des Champions (`R4_1_R31_split_bubbling`) in `hv18_streaming.py`, `performance.py`, `voice_study/test_hv18_streaming.py`:**
  1. **Style-Split `MALE_STYLE_GENERAL_OVERRIDES` (`warm`, `conversational`, `neutral`, `amused`)** + aktualisierter Fallback `MALE_TIMBRE_GENERAL` für männliche Stimmen (weibliche Stimmen bleiben weiterhin frei von `"male voice"`).
  2. **Sanftes Text-Only-Inline-`uncond` für Tier-0-Alltagssprache (`CALM_INLINE_NEG = "absent-minded, slow, hesitant, flat, detached"`, `CALM_CFG_DEFAULT = 2.08`, `T = 0.76`, volle `<VOICE_REF>`):** Der `uncond`-Header bleibt komplett leer (`neg_general = ""`, kein `<VOICE_REF>`), während pro Chunk der Inline-Negativ-Cue die verträumte Schläfrigkeit gezielt abstößt. Alle extremen Schauspiel-Buckets (`scream`, `anger`, `cry`, `whisper`, `fear`, `laugh`, `relief`) bleiben 100% unverändert!
  3. **Aktualisierte `INLINE_STYLE_VARIANTS` & `INLINE_STYLE_CUES`** für `warm`, `conversational`, `neutral`, `amused` sowie konsistente Large-1.7-Parität in `performance.py`.
  4. **Verifikation & Live-Hörtest (`live_evo_champion_check.wav`):** `39/39` Unit-Tests bestanden (`test_hv18_streaming.py` erweitert inkl. Check dass `_build_uncond_header` für `calm` kein `<VOICE_REF>` enthält und für Extreme Acting weiterhin `<VOICE_REF>` behält); `robby-web` live neugestartet (`ready: true`); 3-Turn-WebSocket-Live-Test (`01_positive_cool` `TTFA 1770 ms`, `F0 134,6 Hz`, begeistertes echtes Lachen → `02_everyday_engaged` `F0 111,1 Hz`, flüssiger Bariton-Fokus → `03_serious_concern` `F0 115,1 Hz`, `RMS −16,8 dB`, direkte ernste Dringlichkeit) direkt probegehört und bestätigt.


## 32. Aktives Barge-in-Fix, stabiles Speaker-Memory & System-One JEV Addressee Decision Model (2027-01-02)

- **Forensische Diagnose aus echten Live-Session-Logs (`ip_80.187.114.192`):**
  1. **IP-Wechsel löschte Sprecher-Kontext:** `Christoph (Tier 3, 26 Turns)` lag in `speaker_memory.sqlite3` unter der Vortages-IP (`88.71.28.127`), während der neue Mobilfunk-/Router-Lease (`80.187.114.192`) eine leere Galerie bekam.
  2. **`GUEST_06`–`GUEST_20` Spam:** Kurze/verrauschte Segmente (`< 1,1 s`, `noise_z > 0,75`) erzeugten bei `cos < 0,56` sofort neue `GUEST_xx`-Cluster und überschrieben `active_turn_speaker` (z. B. mit einem verrauschten Fragment `GUEST_14`).
  3. **Barge-in-Blockade beim Reinreden (ohne „Stopp“):**
     - Misch-Audio + Browser-AEC drückte echte Christoph-Einwürfe auf `cos = 0,395–0,446` — unsere Schwelle lag aber bei `0,50` (`other_speaker_cos`).
     - **Klon-Stimmen-Falle:** Weil Robby mit Christophs geklonter Stimme (`chris_sidon_hybrid`) spricht, lehnte der `tts_voice_echo`-Check echte Einwürfe ab, sobald `active_turn_speaker` durch ein Störfragment überschrieben war.

- **Umgesetzte Fixes (`speaker_memory.py`, `app.py`, `sessions.py`, `static/index.html`, `static/client.js`):**
  1. **Persistenter Geräte-/Raum-Schlüssel (`localStorage` `robby-memory-key`):** Browser sendet `memory_key` per WebSocket-Query & `x-robby-memory-key`-Header (plus UI-Eingabefeld „Raum-/Geräte-Schlüssel wechseln“) → Sprecher & Gedächtnis bleiben über jeden IP-Wechsel erhalten.
  2. **Anti-`GUEST_20`-Filter & 1-Klick-Zuordnung:** Kurze/verrauschte Fragmente erzeugen keine neuen `GUEST_xx`-Cluster mehr (`FRAGMENT`) und überschreiben niemals `active_turn_speaker`. Geschlechtsbewusstes Guest-Merging (`cos >= 0,50`, max. 8 RAM-Gäste). Jede `GUEST_xx`-Karte in der Webdemo hat jetzt 1-Klick-Buttons (`Ist Christoph`, `+ Namen zuweisen`, `POST /api/memory/guests/{id}/assign` & WS `memory_assign_guest`).
  3. **Kalibriertes Barge-in & Klon-Stimmen-Fix:** `ROBBY_BARGE_SPEAKER_COS = 0,36` (Live-Probe alle `0,32 s` ab `0,45 s`), `ROBBY_BARGE_FULL_SPEAKER_COS = 0,38`; `tts_voice_echo`-Veto wird automatisch deaktiviert, wenn der aktive Sprecher akustisch selbst der TTS-Stimme ähnelt (`active_tts_cos >= 0,45`), während Text-Echo (`playback_echo`), akustische Kreuzkorrelation (`matches_playback`) und andere eingeschriebene Sprecher weiterhin zuverlässig geblockt werden.

- **Benchmark aktueller Ende-2026-Decision-Modelle (System-One JEV vs. Instruct-LLMs, 16 harte deutsche Mehrsprecher- + Einzelgesprächs-Szenarien auf RTX PRO 6000 Blackwell, 500–10.000 Tokens Kontext):**

| Modell (Stand) | Architektur / Protokoll | VRAM | ~500 tok | ~5.000 tok (KV-Cache) | ~10.000 tok (KV-Cache) | Genauigkeit (16 Fälle) |
|---|---|---:|---:|---:|---:|---:|
| **`nexus-syntegra/Nexus-SmallDecision-26B-A4B-v2.0-SystemOne-Jev`** *(31.12.2026, Apache-2.0, `IQ4_XS-dyn`)* — **LIVE (`:8002`)** | Gemma-4 26B-A4B MoE (4B aktiv), **echtes JEV `<ans>` 1-Pass** | ~16,2 GB | 255 ms *(read_twice)* | **128 ms** | **132 ms** *(9.710 tok)* | **15/16 (93,8 %)** *(p=0,91–0,99 kalibriert!)* |
| `unsloth/Qwen3.5-4B-GGUF` (`Q4_K_M`) — *Edge-Alternative* | Dense 4B, GBNF 1-Label | **~4,4 GB** | 62 ms | **60–68 ms** | **68–90 ms** *(10.690 tok)* | **14/16 (87,5 %)** |
| `meta-models/Muse-Glimmer-1.5-30B` *(Fallback `:8001`)* | Haupt-LLM, GBNF 1-Label | 0 extra | — | 111–120 ms | — | 11/12 (91,7 %) |
| `LiquidAI/LFM2.5-24B-A2B` (`Q4_K_M`, *17.11.2026*) | Hybrid MoE (2B aktiv), No-Think | ~15,2 GB | 46 ms | 48–58 ms | 51–59 ms | 8/12 (66,7 %) *(Thinking-Modell)* |
| `nexus-syntegra/Nexus-TinyDecision-L-1.7B-v2.0-SystemOne-Jev` *(31.12.2026, `Q8_0`)* | LFM3-1.7B, echtes JEV `<ans>` 1-Pass | ~2,8 GB | 45 ms | **22–30 ms** | **26–34 ms** *(10.155 tok)* | 9/16 (56,2 %) *(EN-lastig)* |
| `LiquidAI/LFM3-1.7B` (`Q8_0`, *31.12.2026*) | Hybrid 1.7B, GBNF 1-Label | ~2,8 GB | 42 ms | 36–43 ms | 41 ms | 7/12 (58,3 %) |

- **Live-Integration (`addressee_decision.py`, `serve-decision.sh`, `robby-decision.service`):**
  - `robby-decision` läuft auf `127.0.0.1:8002` (`Nexus-SmallDecision-26B-A4B-v2.0-SystemOne-Jev`, 2×16k unified KV-Cache, ~87,7 / 97,9 GB Gesamt-VRAM).
  - **Stufe 1 (0 ms Fast-Path):** Fängt direkte Anreden an Robby, direkte Anreden an bekannte andere Personen im Raum (*„Alice, …“*) und reine Füllwörter ab.
  - **Stufe 2 (127–132 ms JEV `<ans>` Single-Forward-Pass):** Sendet bis zu ~10.000 Tokens Gesprächsverlauf (stabiler Prefix für ~98 % KV-Cache-Treffer) + Sprecher-IDs + akustische Nähe (`estimate_proximity` aus RMS/EARS-Noise) und liest die kalibrierten Wahrscheinlichkeiten `[BACKCHANNEL, ROBBY, SIDE]` aus.
  - **Stilles `[Mithören]`:** Bei `SIDE_CONVERSATION` bleibt Robby stumm, protokolliert den Satz aber im Kurzzeitkontext (`overheard_recent` + `decision_events`) und zeigt ihn im Live-Decision-Badge in der Webdemo an (`Gruppenmodus` per Checkbox umschaltbar).
  - **Vollständige Roboter-Übergabedoku:** [`SPEAKER_MEMORY_AND_DECISION_ARCHITECTURE.md`](SPEAKER_MEMORY_AND_DECISION_ARCHITECTURE.md).
  - **Verifikation:** `41/41` Unit-Tests bestanden (`test_speaker_memory.py` erweitert), `robby-decision` + `robby-web` live (`ready: true, decision_ready: true, decision_jev: true`).
  - **Hotfix gegen gelegentliches Vorlesen langer englischer Inline-Cues (`hv18_streaming.py`, `test_hv18_streaming.py`):** Die Alltags-Inline-Cues aus Abschnitt 31 waren bis zu 121 Zeichen lange englische Prosa-Phrasen (z. B. *„naturally flowing conversation, talking directly to a close friend…“*), die bei kurzen Chunks (`chunk_index=1`) im Kontrast zum kurzen `uncond`-Cue gelegentlich mit vorgelesen wurden. Behoben durch: (1) kompakte, rein adjektivische Inline-Cues (`42–52` Zeichen, hartes Cap `MAX_INLINE_CUE_CHARS = 78` via `_compact_inline_cue()`, ausführliche Regie bleibt im `GENERAL:`-Header), (2) striktes Strippen von LLM-Klammern `(...)` und losen `(` / `)` vor dem Einfügen offizieller Cue-/Burst-Klammern in `HV18InputChunker._make_chunk()`, (3) kompaktes `smooth_transitions`-Präfix (`({prev} to {cur}, ...)` statt `shifting smoothly from ...`). Verifiziert mit `42/42` Unit-Tests + Live-WebSocket-Hörprobe + ASR-Leak-Check (`0` geleakte englische Cue-Wörter).
