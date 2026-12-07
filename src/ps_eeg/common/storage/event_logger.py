
"""CSV event logging with one uniquely named file per experiment run."""

from __future__ import annotations

import csv
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import TextIO

from ps_eeg.common.timing.clock import UnixClock


class EventLogger:
    """Write stimulus-independent events to a run-specific CSV file."""

    FIELDNAMES = [
        "unix_timestamp_ns",
        "unix_timestamp_seconds",
        "timestamp_utc",
        "timestamp_local",
        "event",
        "sequence_index",
        "stimulus_duration_seconds",
        "stimulus_id",
        "stimulus_type",
        "stimulus_name",
        "stimulus_value",
        "key",
        "response_target_ids",
        "response_is_target",
    ]

    FILENAME_PREFIX = "experiment"
    _FILENAME_PATTERN = re.compile(rf"^{FILENAME_PREFIX}_(\d+)_.*\.csv$")

    def __init__(self, output_directory: str | Path) -> None:
        """Create a new CSV log file for this experiment run.

        Files are stored in a per-day subfolder of ``output_directory``::

            <output_directory>/2026-11-30/experiment_01_2026-11-30_14-05-17_433523Z.csv

        The number counts up per day folder; date and time are UTC
        (hence the trailing ``Z``), with microseconds.
        """
        now = datetime.now(timezone.utc)

        self.output_directory = Path(output_directory) / now.strftime("%Y-%m-%d")
        self.output_directory.mkdir(parents=True, exist_ok=True)

        run_number = self.next_run_number(self.output_directory)
        timestamp = now.strftime("%Y-%m-%d_%H-%M-%S_%fZ")
        self.path = (
            self.output_directory
            / f"{self.FILENAME_PREFIX}_{run_number:02d}_{timestamp}.csv"
        )

        self._file: TextIO = self.path.open(
            mode="x",
            newline="",
            encoding="utf-8",
        )

        self._writer = csv.DictWriter(
            self._file,
            fieldnames=self.FIELDNAMES,
        )
        self._writer.writeheader()
        self._file.flush()

    @classmethod
    def next_run_number(cls, directory: Path) -> int:
        """Return 1 + the highest run number of existing logs in ``directory``."""
        numbers = [
            int(match.group(1))
            for file in directory.glob(f"{cls.FILENAME_PREFIX}_*.csv")
            if (match := cls._FILENAME_PATTERN.match(file.name))
        ]
        return max(numbers, default=0) + 1

    def log_event(
        self,
        *,
        unix_timestamp_ns: int,
        event: str,
        sequence_index: int | None = None,
        stimulus_duration_seconds: float | None = None,
        stimulus_id: str | None = None,
        stimulus_type: str | None = None,
        stimulus_name: str | None = None,
        stimulus_value: str | None = None,
        key: str | None = None,
        response_target_ids: str | None = None,
        response_is_target: bool | None = None,
    ) -> None:
        """Append one event row and flush it to disk."""

        self._writer.writerow({
            "unix_timestamp_ns": unix_timestamp_ns,
            "unix_timestamp_seconds": unix_timestamp_ns / 1_000_000_000,
            "timestamp_utc": datetime.fromtimestamp(
                unix_timestamp_ns / 1_000_000_000,
                tz=timezone.utc,
            ).isoformat(),
            "timestamp_local": UnixClock.to_german_time(
                unix_timestamp_ns
            ),
            "event": event,
            "sequence_index": sequence_index,
            "stimulus_duration_seconds": stimulus_duration_seconds,
            "stimulus_id": stimulus_id,
            "stimulus_type": stimulus_type,
            "stimulus_name": stimulus_name,
            "stimulus_value": stimulus_value,
            "key": key,
            "response_target_ids": response_target_ids,
            "response_is_target": response_is_target,
        })

        self._file.flush()

    def close(self) -> None:
        """Close the underlying CSV file."""
        if not self._file.closed:
            self._file.close()

    def __enter__(self) -> "EventLogger":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
