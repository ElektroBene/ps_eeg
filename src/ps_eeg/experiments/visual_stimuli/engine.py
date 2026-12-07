"""PsychoPy-based color stimulus presentation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from psychopy import core, event, visual

from ps_eeg.common.storage.event_logger import EventLogger
from ps_eeg.common.timing.clock import UnixClock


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
        sequence: list[dict[str, str | bool]],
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
        # color vs. image mode
        mode = experiment["mode"]
        if mode == "color":
            target_stimuli = experiment["response_target_colors"]
        elif mode == "image":
            target_stimuli = experiment["response_target_images"]
        else:
            raise ValueError(f"Unsupported experiment mode: {mode!r}")
        target_ids_string = ";".join(target_stimuli)
        # check durations
        if len(self.sequence) != len(self.durations):
            raise ValueError(
                "Stimulus sequence and duration list must have equal lengths."
            )

        if not self.sequence:
            raise ValueError("Stimulus sequence must not be empty.")

        for stimulus_data in self.sequence:
            if stimulus_data["type"] != mode:
                raise ValueError(
                    f"Stimulus type {stimulus_data['type']!r} "
                    f"does not match experiment mode {mode!r}."
                )

            if mode == "color":
                hex_to_psychopy_rgb(str(stimulus_data["value"]))

            elif mode == "image":
                if not Path(str(stimulus_data["value"])).is_file():
                    raise FileNotFoundError(
                        f"Image file does not exist: {stimulus_data['value']}"
                    )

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
                response_target_ids=target_ids_string,
            )

            
            # Stimulus loop
            for index, (stimulus_data, duration) in enumerate(
                zip(self.sequence, self.durations),
                start=1,
            ):
                stimulus_type = stimulus_data["type"]
                stimulus_value = str(stimulus_data["value"])
                stimulus_name = str(stimulus_data["name"])

                # Create the appropriate PsychoPy stimulus.
                if stimulus_type == "color":
                    stimulus_rgb = hex_to_psychopy_rgb(stimulus_value)

                    stimulus = visual.Rect(
                        win=window,
                        width=window.size[0],
                        height=window.size[1],
                        fillColor=stimulus_rgb,
                        lineColor=stimulus_rgb,
                        colorSpace="rgb",
                    )

                elif stimulus_type == "image":
                    # Use the same square display size for every image.
                    image_size = min(window.size) * 0.3

                    stimulus = visual.ImageStim(
                        win=window,
                        image=stimulus_value,
                        units="pix",
                        pos=(0, 0),
                        size=(image_size, image_size),
                        interpolate=True,
                    )

                else:
                    raise ValueError(
                        f"Unsupported stimulus type: {stimulus_type!r}"
                    )

                stimulus.draw()

                # Preserve the existing event logger structure.
                log_color_hex = (
                    stimulus_value if stimulus_type == "color" else ""
                )

                window.callOnFlip(
                    lambda stimulus_index=index,
                    current_stimulus=dict(stimulus_data): logger.log_event(
                        unix_timestamp_ns=UnixClock.now_ns(),
                        event="stimulus_onset",
                        sequence_index=stimulus_index,
                        stimulus_id=str(current_stimulus["id"]),
                        stimulus_type=str(current_stimulus["type"]),
                        stimulus_name=str(current_stimulus["name"]),
                        stimulus_value=str(current_stimulus["value"]),
                        stimulus_duration_seconds=float(duration),
                    )
                )

                window.flip()

                # Use PsychoPy's monotonic clock for duration scheduling.
                onset_time = experiment_clock.getTime()

                while experiment_clock.getTime() - onset_time < duration:
                    key_events = event.getKeys(timeStamped=True)

                    for key_name, key_time in key_events:
                        key_timestamp_ns = (
                            unix_clock_offset_ns
                            + int(float(key_time) * 1_000_000_000)
                        )

                        # stop program
                        if key_name == "escape":
                            logger.log_event(
                                unix_timestamp_ns=key_timestamp_ns,
                                event="experiment_aborted",
                                sequence_index=index,
                                stimulus_id=str(stimulus_data["id"]),
                                stimulus_type=str(stimulus_data["type"]),
                                stimulus_name=str(stimulus_data["name"]),
                                stimulus_value=str(stimulus_data["value"]),
                                stimulus_duration_seconds=float(duration),
                                key=key_name,
                                response_target_ids=target_ids_string,
                            )
                            return logger.path

                        # register key press
                        if key_name == "space":
                            logger.log_event(
                                unix_timestamp_ns=key_timestamp_ns,
                                event="key_press",
                                sequence_index=index,
                                stimulus_id=str(stimulus_data["id"]),
                                stimulus_type=str(stimulus_data["type"]),
                                stimulus_name=str(stimulus_data["name"]),
                                stimulus_value=str(stimulus_data["value"]),
                                stimulus_duration_seconds=float(duration),
                                key="space",
                                response_target_ids=target_ids_string,
                                response_is_target=bool(stimulus_data["is_target"]),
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
