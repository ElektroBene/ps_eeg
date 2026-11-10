
"""Unix timestamp and local time utilities."""

from __future__ import annotations

import time
from datetime import datetime
from zoneinfo import ZoneInfo


GERMAN_TIMEZONE = ZoneInfo("Europe/Berlin")


class UnixClock:
    """Provide Unix timestamps and German local time representations."""

    @staticmethod
    def now_ns() -> int:
        """Return the current Unix timestamp in nanoseconds."""
        return time.time_ns()

    @staticmethod
    def now_seconds() -> float:
        """Return the current Unix timestamp in seconds."""
        return time.time()

    @staticmethod
    def to_german_time(timestamp_ns: int) -> str:
        """Convert a Unix timestamp to German local time (Europe/Berlin).

        The resulting ISO 8601 string includes the UTC offset, which
        distinguishes summer time (UTC+02:00) from winter time (UTC+01:00).
        """
        timestamp_seconds = timestamp_ns / 1_000_000_000

        local_datetime = datetime.fromtimestamp(
            timestamp_seconds,
            tz=GERMAN_TIMEZONE,
        )

        return local_datetime.isoformat(timespec="microseconds")
