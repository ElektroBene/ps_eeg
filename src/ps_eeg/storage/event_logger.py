"""CSV event logging with one uniquely named file per experiment run."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import TextIO
from ps_eeg.timing.clock import UnixClock


class EventLogger:
    """Write stimulus events to a run-specific CSV file."""

    FIELDNAMES = [
        "unix_timestamp_ns",
        "unix_timestamp_seconds",
        "timestamp_utc",
        "timestamp_local",
        "event",
        "sequence_index",
        "stimulus_duration_seconds",
        "color_name",
        "color_hex",
        "key",
        "response_target_color",
        "response_is_target",
    ]

    def __init__(self, output_directory: str | Path) -> None:
        """Create a new CSV log file for this experiment run."""
        self.output_directory = Path(output_directory)
        self.output_directory.mkdir(parents=True, exist_ok=True)

        # Microseconds plus a collision-safe suffix ensure distinct filenames.
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        self.path = self.output_directory / f"experiment_{timestamp}.csv"

        self._file: TextIO = self.path.open(
            mode="x", newline="", encoding="utf-8"
        )
        self._writer = csv.DictWriter(self._file, fieldnames=self.FIELDNAMES)
        self._writer.writeheader()
        self._file.flush()

    def log_event(
        self,
        *,
        unix_timestamp_ns: int,
        event: str,
        sequence_index: int | None = None,
        stimulus_duration_seconds: float | None = None,
        color_name: str | None = None,
        color_hex: str | None = None,
        key: str | None = None,
        response_target_color: str | None = None,
        response_is_target: bool | None = None,
    ) -> None:
        """Append one event row and flush it to disk."""

        self._writer.writerow({
            "unix_timestamp_ns": unix_timestamp_ns,
            "unix_timestamp_seconds": unix_timestamp_ns / 1_000_000_000,
            "timestamp_utc": datetime.fromtimestamp(
                unix_timestamp_ns / 1_000_000_000,
                tz=timezone.utc
            ).isoformat(),
            "timestamp_local": UnixClock.to_german_time(unix_timestamp_ns),
            "event": event,
            "sequence_index": sequence_index,
            "stimulus_duration_seconds": stimulus_duration_seconds,
            "color_name": color_name,
            "color_hex": color_hex,
            "key": key,
            "response_target_color": response_target_color,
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
