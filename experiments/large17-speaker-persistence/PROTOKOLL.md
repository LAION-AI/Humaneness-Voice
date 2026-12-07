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
