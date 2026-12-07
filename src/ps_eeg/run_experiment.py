"""Kompatibilität: ``python -m ps_eeg.run_experiment`` startet weiterhin den Farb-/Schilder-Versuch.

Neuer Aufruf: ``python -m ps_eeg.experiments.visual_stimuli``.
"""

from ps_eeg.experiments.visual_stimuli.run_experiment import main


if __name__ == "__main__":
    main()
