"""Command-line entry point for the PEM3 color experiment."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from ps_eeg.experiment.engine import ExperimentEngine
from ps_eeg.experiment.randomization import create_stimulus_sequence, generate_stimulus_durations


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(config_path: Path) -> dict:
    """Load and minimally validate the YAML experiment configuration."""
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    required_sections = {"experiment", "display", "stimuli", "logging"}
    missing = required_sections.difference(config or {})
    if missing:
        raise ValueError(f"Missing configuration sections: {sorted(missing)}")

    return config


def main() -> None:
    """Load configuration, generate the sequence, and start the experiment."""
    parser = argparse.ArgumentParser(description="Run the PEM3 color experiment.")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config" / "experiment_config.yaml",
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
            image_path = Path(image["path"])

            if not image_path.is_absolute():
                image_path = PROJECT_ROOT / image_path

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

    output_dir = Path(config["logging"]["output_directory"])
    if not output_dir.is_absolute():
        config["logging"]["output_directory"] = PROJECT_ROOT / output_dir

    # start experiment
    log_path = ExperimentEngine(config, sequence, durations).run()
    print(f"Experiment log written to: {log_path}")


if __name__ == "__main__":
    main()
