"""PsychoPy-based color stimulus presentation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from psychopy import core, event, visual
from psychopy.visual.rect import Rect

from ps_eeg.storage.event_logger import EventLogger
from ps_eeg.timing.clock import UnixClock


def hex_to_psychopy_rgb(hex_color: str) -> tuple[float, float, float]:
    """Convert a six-digit HTML hex color to PsychoPy's -1..1 RGB range."""
    value = hex_color.removeprefix("#")

    if len(value) != 6:
        raise ValueError(f"Invalid hex color: {hex_color!r}")

    try:
        channels = [
            int(value[index:index + 2], 16)
            for index in (0, 2, 4)
        ]
    except ValueError as exc:
        raise ValueError(
            f"Invalid hex color: {hex_color!r}"
        ) from exc

    # Return an explicitly defined three-element tuple.
    return (
        (channels[0] / 127.5) - 1.0,
        (channels[1] / 127.5) - 1.0,
        (channels[2] / 127.5) - 1.0,
    )


class ExperimentEngine:
    """Run a fixed-duration sequence of full-screen color stimuli."""

    def __init__(
        self,
        config: dict[str, Any],
        sequence: list[dict[str, str]],
        durations: list[float],
    ):
        self.config = config
        self.sequence = sequence
        self.durations = durations

    def run(self) -> Path:
        """Present the sequence and return the path to its event log.

        Stimulus onset timestamps are recorded in a callback scheduled on
        PsychoPy's window flip. This is more closely tied to the frame update
        than timestamping before drawing; physical display latency still
        requires external validation (for example, a photodiode).
        """
        display = self.config["display"]
        experiment = self.config["experiment"]
        logging = self.config["logging"]
        target_colors = experiment["response_target_colors"]

        logger = EventLogger(logging["output_directory"])
        window = None
        experiment_clock = core.Clock()
        # Map PsychoPy's global monotonic clock to Unix time.
        unix_clock_offset_ns = (
            UnixClock.now_ns() - int(core.getTime() * 1_000_000_000)
        )

        try:
            window = visual.Window(
                fullscr=bool(display.get("fullscreen", True)),
                screen=int(display.get("screen_number", 0)),
                color=hex_to_psychopy_rgb(display.get("background_color", "#000000")),
                colorSpace="rgb",
                units="pix",
            )

            # Explicitly activate the PsychoPy window.
            if hasattr(window.winHandle, "activate"):
                window.winHandle.activate()

            logger.log_event(
                unix_timestamp_ns=UnixClock.now_ns(),
                event="experiment_start",
                response_target_color=";".join(target_colors),
            )

            # stimulus loop
            for index, (color, duration) in enumerate(
                zip(self.sequence, self.durations),
                start=1,
            ):
                stimulus = visual.Rect(
                    win=window,
                    width=window.size[0],
                    height=window.size[1],
                    fillColor=hex_to_psychopy_rgb(color["hex"]),
                    lineColor=hex_to_psychopy_rgb(color["hex"]),
                    colorSpace="rgb",
                )
                stimulus.draw()

                # Capture the wall-clock timestamp immediately after the
                # display flip that presents this stimulus.
                window.callOnFlip(
                    lambda stimulus_index=index, stimulus_color=dict(color): logger.log_event(
                        unix_timestamp_ns=UnixClock.now_ns(),
                        event="stimulus_onset",
                        sequence_index=stimulus_index,
                        color_name=stimulus_color["name"],
                        color_hex=stimulus_color["hex"],
                    )
                )
                window.flip()

                # Use PsychoPy's monotonic clock for duration scheduling.
                onset_time = experiment_clock.getTime()
                while experiment_clock.getTime() - onset_time < duration:
                    key_events = event.getKeys(timeStamped=True)

                    # protocol key presses
                    for key_name, key_time in key_events:
                        key_timestamp_ns = (
                            unix_clock_offset_ns
                            + int(float(key_time) * 1_000_000_000)
                        )

                        if key_name == "escape":
                            logger.log_event(
                                unix_timestamp_ns=key_timestamp_ns,
                                event="experiment_aborted",
                                sequence_index=index,
                                color_name=color["name"],
                                color_hex=color["hex"],
                                key=key_name,
                                response_target_color=";".join(target_colors),
                            )
                            return logger.path

                        if key_name == "space":
                            is_target = color["name"] in target_colors

                            logger.log_event(
                                unix_timestamp_ns=key_timestamp_ns,
                                event="key_press",
                                sequence_index=index,
                                color_name=color["name"],
                                color_hex=color["hex"],
                                key="space",
                                response_target_color=";".join(target_colors),
                                response_is_target=is_target,
                            )


                    core.wait(0.001)

            logger.log_event(
                unix_timestamp_ns=UnixClock.now_ns(),
                event="experiment_end",
            )
            return logger.path

        finally:
            if window is not None:
                window.close()
            logger.close()
            core.quit()
