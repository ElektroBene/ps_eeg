
"""Log experiment events to a CSV file."""

import csv
from pathlib import Path


class EventLogger:
    """Write experiment events to a structured CSV file."""

    FIELDNAMES = [
        "event_id",
        "session_id",
        "trial_id",
        "event_type",
        "color",
        "color_hex",
        "trigger",
        "key",
        "unix_timestamp",
        "unix_timestamp_ns",
        "monotonic_timestamp",
        "monotonic_timestamp_ns",
    ]

    def __init__(self, output_directory, session_id):
        self.session_id = session_id
        self.event_id = 0

        self.output_directory = Path(output_directory)
        self.output_directory.mkdir(parents=True, exist_ok=True)

        self.file_path = (
            self.output_directory / "experiment_events.csv"
        )

        self.file = self.file_path.open(
            mode="w",
            newline="",
            encoding="utf-8",
        )

        self.writer = csv.DictWriter(
            self.file,
            fieldnames=self.FIELDNAMES,
        )

        self.writer.writeheader()
        self.file.flush()

    def log_event(
        self,
        event_type,
        timestamp,
        trial_id=None,
        color=None,
        trigger=None,
        key=None,
    ):
        """Record a single experiment event."""

        self.event_id += 1

        row = {
            "event_id": self.event_id,
            "session_id": self.session_id,
            "trial_id": trial_id,
            "event_type": event_type,
            "color": color["name"] if color else None,
            "color_hex": color["hex"] if color else None,
            "trigger": trigger,
            "key": key,
            **timestamp,
        }

        self.writer.writerow(row)
        self.file.flush()

    def close(self):
        """Close the CSV file safely."""

        if not self.file.closed:
            self.file.close()
