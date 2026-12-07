"""Gemeinsame Namenskonvention für Ausgabedateien aller Versuche.

    <basis>/<YYYY-MM-DD>/<präfix>_<NN>_<YYYY-MM-DD>_<HH-MM-SS>_<ffffff>Z<endung>

Datum und Uhrzeit sind UTC (``Z``), die Nummer zählt pro Tagesordner und
Präfix hoch. Beispiel: ``data/events/2026-11-30/experiment_01_2026-11-30_14-05-17_433523Z.csv``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass(frozen=True)
class RunFiles:
    """Day folder, run number and filename stem for one recording run."""

    directory: Path
    run_number: int
    stem: str

    def path(self, suffix: str) -> Path:
        """Return ``<directory>/<stem><suffix>``, e.g. ``suffix=".csv"``."""
        return self.directory / f"{self.stem}{suffix}"


def next_run_number(directory: Path, prefix: str) -> int:
    """Return 1 + the highest run number of files named ``<prefix>_<NN>_...``."""
    pattern = re.compile(rf"^{re.escape(prefix)}_(\d+)_")
    numbers = [
        int(match.group(1))
        for file in Path(directory).glob(f"{prefix}_*")
        if (match := pattern.match(file.name))
    ]
    return max(numbers, default=0) + 1


def new_run_files(
    base_directory: str | Path,
    prefix: str,
    now: datetime | None = None,
) -> RunFiles:
    """Create the day folder under ``base_directory`` and reserve the next run name."""
    now = now or datetime.now(timezone.utc)
    now = now.astimezone(timezone.utc)

    directory = Path(base_directory) / now.strftime("%Y-%m-%d")
    directory.mkdir(parents=True, exist_ok=True)

    run_number = next_run_number(directory, prefix)
    timestamp = now.strftime("%Y-%m-%d_%H-%M-%S_%fZ")
    return RunFiles(directory, run_number, f"{prefix}_{run_number:02d}_{timestamp}")
