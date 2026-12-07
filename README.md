# ps_eeg
Repository for project seminar for measuring reaction time of brain waves to visual stimuli with Muse S Athena headband.

## structure

```
src/ps_eeg/
  common/                  
    config.py              project paths (PROJECT_ROOT, data/events), load yaml
    loading.py             load event-logs and muse-eeg-csv, estimate sampling rate
    filters.py             low pass (butterworth, nullphasig)
    timing/                Unix-timestamps, synchronisation
    storage/               EventLogger (one CSV per program start)
    acquisition/           Muse-recording (CSV, LSL, OSC) + device_config.yaml
  experiments/             one directory per experiment: stimulus-scripts + config.yaml
    visual_stimuli/        colors (b/w, colored, reaction to color change) and road signs
    eyes_open_closed/      relaxation state EC/EO and blinking (video recording with frame timestamps, macOS)
  analysis/                reusable analysis functions
analysis/                  analysis notebooks
assets/images/             images for stimuli (road signs)
tests/                     unit-tests
data/                      measurement data (git-ignored): data/events/<date>/, data/video/<date>/
```

Neuer Versuch: Ordner unter `src/ps_eeg/experiments/` mit `__init__.py`, Skript und `config.yaml` anlegen und den gemeinsamen Code aus `ps_eeg.common` importieren.

## requirements
- Python 3.11

## run in external terminal
- start Python environment
- install dependencies: `python -m pip install -r requirements.txt`
- install project: `python -m pip install -e .`
- run experiments (in external native terminal, *do not* run in embedded terminal e.g. VS Code terminal):
  - experiment 1: `python -m ps_eeg.experiments.visual_stimuli`
  - experiment 2: `python -m ps_eeg.experiments.eyes_open_closed.record_video` (see `src/ps_eeg/experiments/eyes_open_closed/README.md`)
- configure in `src/ps_eeg/experiments/visual_stimuli/config.yaml` (mode `color` or `image`, target stimuli, output directory)
- react to target stimulus with `space` key
- leave fullscreen with `esc` key
- find results in `data/events` directory
- run tests: `python -m pytest tests`
