# Versuch: Ruhezustand (EC/EO, Blinzeln)

Augen abwechselnd geschlossen/geöffnet (eyes closed / eyes open) und Blinzeln.
Die Wechselzeitpunkte werden per Video bestimmt. Dafür wird jedes Frame mit einem
Unix-Zeitstempel gespeichert, aus derselben Uhr (`UnixClock`) wie die Event-Logs,
sodass Video-Frames und EEG direkt zeitlich zugeordnet werden können.

Benötigt OpenCV (`python -m pip install -e ".[video]"` bzw. `opencv-python` aus
`requirements.txt`). Kamera-Backend ist AVFoundation, also macOS (auch iPhone per
Continuity Camera).

## Skripte

| Aufruf | Zweck |
|---|---|
| `python -m ps_eeg.experiments.eyes_open_closed.list_cameras` | Kameraindizes finden (z. B. iPhone) |
| `python -m ps_eeg.experiments.eyes_open_closed.camera_benchmark` | Tatsächliche FPS und Frame-Jitter je Auflösung messen |
| `python -m ps_eeg.experiments.eyes_open_closed.record_video` | Aufnahme: SPACE startet, Q stoppt |

Einstellungen (Kameraindex, Auflösung, FPS, Codec, Benchmark-Konfigurationen) in
`config.yaml`; andere Config mit `--config pfad.yaml`.

## Ausgabe

Unter `data/video/` (per `.gitignore` ausgeschlossen), im Tagesordner und mit
derselben Namenskonvention wie die Event-Logs (UTC, fortlaufende Nummer pro Tag):

```
data/video/2026-12-03/video_01_2026-12-03_10-15-42_123456Z.mp4
data/video/2026-12-03/video_01_2026-12-03_10-15-42_123456Z_frames.csv   frame_index, unix_timestamp_ns, unix_timestamp_seconds
data/video/2026-12-03/camera_benchmark_01_2026-12-03_09-58-01_000123Z.csv
```

Laden in der Auswertung: `ps_eeg.common.loading.load_video_frames(pfad)` liefert
`frame_index` und `time_unix` (s), auch für ältere Dateien mit `Frame`/`Unix_Time_ms`.
