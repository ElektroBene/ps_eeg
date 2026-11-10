
"""Provide synchronized Unix and monotonic timestamps."""

import time


class TimestampClock:
    """Manage high-resolution timestamps for experiment events."""

    def __init__(self, keyboard_clock):
        """
        Initialize clock synchronization.

        Args:
            keyboard_clock: PsychoPy keyboard clock instance.
        """
        self.keyboard_clock = keyboard_clock

        monotonic_ns = time.perf_counter_ns()
        keyboard_seconds = keyboard_clock.getTime()

        self.monotonic_offset_ns = (
            monotonic_ns - int(keyboard_seconds * 1_000_000_000)
        )

        self.unix_offset_ns = time.time_ns() - monotonic_ns

    def from_monotonic_ns(self, monotonic_ns):
        """Convert a monotonic timestamp into a timestamp record."""

        unix_ns = monotonic_ns + self.unix_offset_ns

        return {
            "unix_timestamp_ns": unix_ns,
            "unix_timestamp": unix_ns / 1_000_000_000,
            "monotonic_timestamp_ns": monotonic_ns,
            "monotonic_timestamp": monotonic_ns / 1_000_000_000,
        }

    def now(self):
        """Return the current synchronized timestamps."""

        return self.from_monotonic_ns(time.perf_counter_ns())

    def from_keyboard_time(self, keyboard_seconds):
        """
        Convert a PsychoPy keyboard event timestamp.

        The keyboard timestamp is mapped to the monotonic clock
        using the offset measured during initialization.
        """

        monotonic_ns = (
            self.monotonic_offset_ns
            + int(keyboard_seconds * 1_000_000_000)
        )

        return self.from_monotonic_ns(monotonic_ns)
