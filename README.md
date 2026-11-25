# ps_eeg
Repository for project seminar for measuring reaction time of brain waves to visual stimuly with Muse S Athena headband.

## requirements
- Python 3.11

## run
- start Python environment
- install dependencies: `python -m pip install -r requirements.txt`
- install project: `python -m pip install -e .`
- run experiment (in external native terminal, *do not* run in embedded terminal e.g. VS Code terminal): `python -m ps_eeg.run_experiment`
- react to color change (default: red) with `space` key
- leave fullscreen with `esc` key
- find results in `data/events` directory