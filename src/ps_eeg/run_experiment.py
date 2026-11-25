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
    colors = config["stimuli"]["colors"]
    color_names = [color["name"] for color in colors]

    # load target colors
    target_colors = config["experiment"]["response_target_colors"]
    # Validate that at least one target color is configured.
    if not target_colors:
        raise ValueError(
            "At least one response target color must be configured."
        )
    # Validate that all target colors exist in the stimulus configuration.
    invalid_targets = set(target_colors) - set(color_names)
    if invalid_targets:
        raise ValueError(
            f"Target colors {sorted(invalid_targets)} are not configured. "
            f"Available colors: {color_names}"
        )

    # randomize colors
    sequence = create_stimulus_sequence(
        colors=colors,
        number_of_stimuli=int(config["experiment"]["number_of_stimuli"]),
        seed=config["experiment"].get("random_seed"),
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
