
"""Control the visual color-switching experiment."""

import json
import platform
import time

from datetime import datetime
from pathlib import Path

import psychopy
from psychopy import core, visual
from psychopy.hardware import keyboard

from pem3.experiment.randomization import generate_color_sequence
from pem3.timing.clock import TimestampClock
from pem3.storage.event_logger import EventLogger


def hex_to_rgb(hex_color):
    """Convert a hexadecimal color into PsychoPy RGB coordinates."""

    value = hex_color.lstrip("#")

    if len(value) != 6:
        raise ValueError(f"Invalid hexadecimal color: {hex_color}")

    rgb_255 = [
        int(value[i:i + 2], 16)
        for i in (0, 2, 4)
    ]

    return [(value / 127.5) - 1.0 for value in rgb_255]


def poll_keyboard(
    keyboard_device,
    timestamp_clock,
    logger,
    next_key,
    exit_key,
    manual_mode=False,
    trial_id=None,
):
    """Read and log keyboard events."""

    key_events = keyboard_device.getKeys(
        keyList=[next_key, exit_key],
        waitRelease=False,
    )

    for key_event in key_events:
        key_name = key_event.name

        timestamp = timestamp_clock.from_keyboard_time(
            key_event.tDown
        )

        if key_name == exit_key:
            trigger = "exit"
        elif manual_mode and key_name == next_key:
            trigger = "manual"
        else:
            trigger = "ignored"

        logger.log_event(
            event_type="key_press",
            timestamp=timestamp,
            trial_id=trial_id,
            trigger=trigger,
            key=key_name,
        )

        if key_name == exit_key:
            return "exit"

        if manual_mode and key_name == next_key:
            return "next"

    return None


def wait_for_manual_trigger(
    keyboard_device,
    timestamp_clock,
    logger,
    next_key,
    exit_key,
    trial_id,
):
    """Wait until the user presses the configured next key."""

    while True:
        result = poll_keyboard(
            keyboard_device,
            timestamp_clock,
            logger,
            next_key,
            exit_key,
            manual_mode=True,
            trial_id=trial_id,
        )

        if result in ("next", "exit"):
            return result

        core.wait(0.001)


def wait_for_automatic_interval(
    onset_timestamp,
    interval_seconds,
    keyboard_device,
    timestamp_clock,
    logger,
    next_key,
    exit_key,
    trial_id,
):
    """Wait for the configured stimulus interval."""

    deadline_ns = (
        onset_timestamp["monotonic_timestamp_ns"]
        + int(interval_seconds * 1_000_000_000)
    )

    while time.perf_counter_ns() < deadline_ns:

        result = poll_keyboard(
            keyboard_device,
            timestamp_clock,
            logger,
            next_key,
            exit_key,
            manual_mode=False,
            trial_id=trial_id,
        )

        if result == "exit":
            return False

        remaining_ns = deadline_ns - time.perf_counter_ns()

        if remaining_ns > 0:
            core.wait(min(0.005, remaining_ns / 1_000_000_000))

    return True


def run_experiment(config):
    """Run the configured color-switching experiment."""

    experiment_config = config["experiment"]
    display_config = config["display"]
    stimulus_config = config["stimuli"]
    control_config = config["controls"]
    storage_config = config["storage"]

    mode = experiment_config["mode"].lower()

    if mode not in ("automatic", "manual"):
        raise ValueError("Mode must be 'automatic' or 'manual'.")

    number_of_stimuli = experiment_config["number_of_stimuli"]
    colors = stimulus_config["colors"]
    interval = stimulus_config["interval_seconds"]

    if interval <= 0:
        raise ValueError("interval_seconds must be positive.")

    next_key = control_config["next_key"]
    exit_key = control_config["exit_key"]

    random_seed = experiment_config.get("random_seed")

    sequence = generate_color_sequence(
        colors=colors,
        number_of_stimuli=number_of_stimuli,
        random_seed=random_seed,
    )

    # Create a unique session directory.
    session_id = datetime.now().astimezone().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_root = Path(storage_config["output_directory"])
    session_directory = output_root / session_id
    session_directory.mkdir(parents=True, exist_ok=False)

    logger = EventLogger(
        output_directory=session_directory,
        session_id=session_id,
    )

    # Initialize the keyboard and its clock.
    keyboard_clock = core.Clock()
    keyboard_device = keyboard.Keyboard(clock=keyboard_clock)

    timestamp_clock = TimestampClock(keyboard_clock)

    # Save session metadata.
    metadata = {
        "session_id": session_id,
        "experiment_name": experiment_config["name"],
        "mode": mode,
        "random_seed": random_seed,
        "number_of_stimuli": number_of_stimuli,
        "stimulus_sequence": [
            color["name"] for color in sequence
        ],
        "configuration": config,
        "python_version": platform.python_version(),
        "psychopy_version": psychopy.__version__,
        "platform": platform.platform(),
        "started_at": datetime.now().astimezone().isoformat(),
    }

    metadata_path = session_directory / "session_metadata.json"

    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4, ensure_ascii=False)

    window = None
    end_reason = "completed"

    try:
        # Initialize the fullscreen window.
        background_rgb = hex_to_rgb(
            display_config["background_color"]
        )

        window = visual.Window(
            fullscr=display_config["fullscreen"],
            color=background_rgb,
            colorSpace="rgb",
            units="pix",
            waitBlanking=True,
        )

        logger.log_event(
            event_type="experiment_start",
            timestamp=timestamp_clock.now(),
            trigger=mode,
        )

        print(f"Session ID: {session_id}")
        print(f"Mode: {mode}")
        print(f"Number of stimuli: {number_of_stimuli}")

        if mode == "manual":
            print("Press ENTER to display the first color.")
            print("Press ENTER again to switch colors.")
            print("Press ESC to exit.")

            result = wait_for_manual_trigger(
                keyboard_device,
                timestamp_clock,
                logger,
                next_key,
                exit_key,
                trial_id=1,
            )

            if result == "exit":
                end_reason = "user_abort"
                return

        else:
            print("Automatic experiment started.")
            print("Press ESC to exit.")

        # Present all configured stimuli.
        for index, color in enumerate(sequence):

            trial_id = index + 1

            # Convert color and update the display.
            window.color = hex_to_rgb(color["hex"])
            window.flip()

            # Record the timestamp immediately after the flip.
            onset_timestamp = timestamp_clock.now()

            logger.log_event(
                event_type="stimulus_onset",
                timestamp=onset_timestamp,
                trial_id=trial_id,
                color=color,
                trigger=mode,
            )

            print(
                f"Trial {trial_id}/{number_of_stimuli}: "
                f"{color['name']}"
            )

            # No waiting is required after the final stimulus.
            if trial_id == number_of_stimuli:
                break

            if mode == "manual":

                result = wait_for_manual_trigger(
                    keyboard_device,
                    timestamp_clock,
                    logger,
                    next_key,
                    exit_key,
                    trial_id=trial_id + 1,
                )

                if result == "exit":
                    end_reason = "user_abort"
                    break

            else:

                continue_experiment = wait_for_automatic_interval(
                    onset_timestamp,
                    interval,
                    keyboard_device,
                    timestamp_clock,
                    logger,
                    next_key,
                    exit_key,
                    trial_id,
                )

                if not continue_experiment:
                    end_reason = "user_abort"
                    break

    finally:
        logger.log_event(
            event_type="experiment_end",
            timestamp=timestamp_clock.now(),
            trigger=end_reason,
        )

        logger.close()

        if window is not None:
            window.close()

        print(f"Experiment ended: {end_reason}")
        print(f"Results saved in: {session_directory}")
