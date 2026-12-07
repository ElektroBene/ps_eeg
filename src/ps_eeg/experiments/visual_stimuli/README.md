# Versuch: Visuelle Reize (Farben und Straßenschilder)

Ein Skript für alle bisherigen Bildschirm-Versuche, umgeschaltet über `config.yaml`:

| Variante | `experiment.mode` | Ziel-Reize |
|---|---|---|
| Schwarz/weiß, Farben | `color` | `response_target_colors` |
| Reaktion auf bestimmte Farbe | `color` | `response_target_colors` |
| Straßenschilder mit Reaktion | `image` | `response_target_images` |

Start (in einem nativen Terminal, nicht im VS-Code-Terminal):

```bash
python -m ps_eeg.experiments.visual_stimuli
# oder mit anderer Config
python -m ps_eeg.experiments.visual_stimuli --config pfad/zur/config.yaml
```

- `space`: Reaktion, `esc`: Abbruch
- Bilder liegen in `assets/images/`, relative Pfade gelten ab Repo-Wurzel
- Event-Log landet in `logging.output_directory` (Standard `data/events`), dort automatisch im Tagesordner `YYYY-MM-DD/` als `experiment_01_2026-11-30_14-05-17_433523Z.csv` (fortlaufende Nummer pro Tag, UTC-Zeit)

Dateien: `run_experiment.py` (Einstieg, Config, Sequenz), `engine.py` (PsychoPy-Darstellung),
`randomization.py` (Reihenfolge und Dauern), `config.yaml` (Parameter).
