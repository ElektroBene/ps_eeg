# Versuch: Ruhezustand (EC/EO, Blinzeln)

Platz für die Skripte zum Ruhezustands-Versuch: Augen abwechselnd geschlossen/geöffnet
(eyes closed / eyes open) und Blinzeln. Der Wechselzeitpunkt wurde per Video bestimmt.

Ablage-Konvention (wie beim Versuch `visual_stimuli`):

- Skripte als Python-Module in diesem Ordner, z. B. `run_experiment.py`
  (Aufruf dann `python -m ps_eeg.experiments.eyes_open_closed.run_experiment`)
- Parameter in `config.yaml` in diesem Ordner
- Gemeinsamen Code aus `ps_eeg.common` verwenden (z. B. `EventLogger`, `UnixClock`,
  `load_muse_eeg`, `load_event_log`, Filter), statt ihn zu kopieren
- Messdaten nach `data/events/...` schreiben (per `.gitignore` ausgeschlossen),
  Pfade mit `ps_eeg.common.config.resolve_project_path` relativ zum Repo auflösen
