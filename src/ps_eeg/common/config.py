"""Projektpfade und YAML-Konfiguration, gemeinsam für alle Versuche."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import yaml


# src/ps_eeg/common/config.py -> parents[3] ist das Repository-Wurzelverzeichnis.
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Standardordner für Messdaten. Der Ordner data/ ist per .gitignore ausgeschlossen.
DATA_DIR = PROJECT_ROOT / "data"
EVENTS_DIR = DATA_DIR / "events"
EEG_DIR = DATA_DIR / "eeg"

# Exported results (reports, figures). Not in git, see .gitignore.
RESULTS_DIR = PROJECT_ROOT / "results"
REPORTS_DIR = RESULTS_DIR / "reports"


def resolve_project_path(path: str | Path) -> Path:
    """Return absolute paths unchanged and resolve relative paths against PROJECT_ROOT."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(
    config_path: str | Path,
    required_sections: Iterable[str] = (),
) -> dict:
    """Load a YAML configuration file and check that required sections exist."""
    with Path(config_path).open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    missing = set(required_sections).difference(config or {})
    if missing:
        raise ValueError(f"Missing configuration sections: {sorted(missing)}")

    return config
