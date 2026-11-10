
"""Load the experiment configuration and start the experiment."""

import argparse
from pathlib import Path

import yaml

from pem3.experiment.engine import run_experiment


def main():
    """Application entry point."""

    project_root = Path(__file__).resolve().parents[2]

    parser = argparse.ArgumentParser(
        description="Run the PEM3 color-switching experiment."
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=project_root / "config" / "experiment_config.yaml",
        help="Path to the experiment configuration file.",
    )

    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    run_experiment(config)


if __name__ == "__main__":
    main()
