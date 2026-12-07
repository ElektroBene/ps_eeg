# ps_eeg
Repository for project seminar for measuring reaction time of brain waves to visual stimuli with Muse S Athena headband.

## Struktur

Ein Repo für alle Versuche: Messkette (Muse-Stream, Timestamps, Event-Logs, CSV-Format) und Auswertung sind gemeinsam, nur Stimulus-Skript und Config unterscheiden sich je Versuch.

```
src/ps_eeg/
  common/                  gemeinsam für alle Versuche
    config.py              Projektpfade (PROJECT_ROOT, data/events), YAML laden
    loading.py             Event-Logs und Muse-EEG-CSV laden, Abtastrate schätzen
    filters.py             Tiefpass (Butterworth, nullphasig)
    timing/                Unix-Zeitstempel, Synchronisation
    storage/               EventLogger (eine CSV pro Durchlauf)
    acquisition/           Muse-Aufnahme (CSV, LSL, OSC) + device_config.yaml
  experiments/             ein Ordner pro Versuch: Stimulus-Skript + config.yaml
    visual_stimuli/        Farben (s/w, bunt, Reaktion auf Farbe) und Straßenschilder
    eyes_open_closed/      Ruhezustand EC/EO und Blinzeln (Skripte folgen)
  analysis/                wiederverwendbare Auswertungsfunktionen
analysis/                  Auswertungs-Notebooks
assets/images/             Bilder für Stimuli (Straßenschilder, Ampeln)
tests/                     Unit-Tests
data/                      Messdaten, per .gitignore ausgeschlossen (z. B. data/events/<datum>/)
```

Neuer Versuch: Ordner unter `src/ps_eeg/experiments/` mit `__init__.py`, Skript und `config.yaml` anlegen und den gemeinsamen Code aus `ps_eeg.common` importieren.

## requirements
- Python 3.11

## run
- start Python environment
- install dependencies: `python -m pip install -r requirements.txt`
- install project: `python -m pip install -e .`
- run experiment (in external native terminal, *do not* run in embedded terminal e.g. VS Code terminal): `python -m ps_eeg.experiments.visual_stimuli` (der alte Aufruf `python -m ps_eeg.run_experiment` funktioniert weiterhin)
- configure in `src/ps_eeg/experiments/visual_stimuli/config.yaml` (mode `color` or `image`, target stimuli, output directory)
- react to target stimulus with `space` key
- leave fullscreen with `esc` key
- find results in `data/events` directory
- run tests: `python -m pytest tests`
