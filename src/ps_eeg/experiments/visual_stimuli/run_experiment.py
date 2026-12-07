"""Command-line entry point for the visual stimulus experiment (colors or road signs)."""

from __future__ import annotations

import argparse
from pathlib import Path

from ps_eeg.common.config import load_config as _load_config, resolve_project_path
from ps_eeg.experiments.visual_stimuli.engine import ExperimentEngine
from ps_eeg.experiments.visual_stimuli.randomization import create_stimulus_sequence, generate_stimulus_durations


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"
REQUIRED_SECTIONS = {"experiment", "display", "stimuli", "logging"}


def load_config(config_path: Path) -> dict:
    """Load and minimally validate the YAML experiment configuration."""
    return _load_config(config_path, REQUIRED_SECTIONS)


def main() -> None:
    """Load configuration, generate the sequence, and start the experiment."""
    parser = argparse.ArgumentParser(description="Run the visual stimulus experiment (colors or road signs).")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to the YAML configuration file.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    
    # Select experiment mode.
    experiment = config["experiment"]
    mode = experiment.get("mode")

    if mode not in {"color", "image"}:
        raise ValueError(
            f"Invalid experiment mode: {mode!r}. "
            "Allowed modes are 'color' and 'image'."
        )

    # Select stimulus definitions and target stimuli.
    if mode == "color":
        stimulus_definitions = config["stimuli"].get("colors")
        target_stimuli = experiment.get("response_target_colors")

        if not stimulus_definitions:
            raise ValueError(
                "No colors configured for color mode."
            )

        if not target_stimuli:
            raise ValueError(
                "At least one response target color must be configured."
            )

        stimuli = [
            {
                "id": color["name"],
                "type": "color",
                "name": color["name"],
                "value": color["hex"],
                "is_target": color["name"] in target_stimuli,
            }
            for color in stimulus_definitions
        ]

    else:
        stimulus_definitions = config["stimuli"].get("images")
        target_stimuli = experiment.get("response_target_images")

        if not stimulus_definitions:
            raise ValueError(
                "No images configured for image mode."
            )

        if not target_stimuli:
            raise ValueError(
                "At least one response target image must be configured."
            )

        stimuli = []

        for image in stimulus_definitions:
            image_path = resolve_project_path(image["path"])

            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Image file does not exist: {image_path}"
                )

            stimuli.append(
                {
                    "id": image["name"],
                    "type": "image",
                    "name": image["name"],
                    "value": str(image_path),
                    "is_target": image["name"] in target_stimuli,
                }
            )

    # Validate target definitions.
    stimulus_ids = [stimulus["id"] for stimulus in stimuli]

    if len(stimulus_ids) != len(set(stimulus_ids)):
        raise ValueError(
            "Stimulus IDs must be unique within the selected mode."
        )

    invalid_targets = set(target_stimuli) - set(stimulus_ids)

    if invalid_targets:
        raise ValueError(
            f"Target stimuli {sorted(invalid_targets)} are not configured. "
            f"Available stimuli: {stimulus_ids}"
        )

    # Generate randomized stimulus sequence.
    sequence = create_stimulus_sequence(
        stimuli=stimuli,
        number_of_stimuli=int(experiment["number_of_stimuli"]),
        seed=experiment.get("random_seed"),
    )


    # randomize durations
    duration_config = config["experiment"]["stimulus_duration"]

    durations = generate_stimulus_durations(
        number_of_stimuli=len(sequence),
        min_seconds=float(duration_config["min_seconds"]),
        max_seconds=float(duration_config["max_seconds"]),
        seed=config["experiment"].get("random_seed"),
    )

    # Relative output paths (default: data/events/...) are resolved against
    # the repository root, independent of the current working directory.
    config["logging"]["output_directory"] = resolve_project_path(
        config["logging"]["output_directory"]
    )

    # start experiment
    log_path = ExperimentEngine(config, sequence, durations).run()
    print(f"Experiment log written to: {log_path}")


if __name__ == "__main__":
    main()
