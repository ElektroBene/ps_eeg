"""Generate randomized stimulus sequences."""

from __future__ import annotations

import random
from collections.abc import Sequence


def create_stimulus_sequence(
    colors: Sequence[dict[str, str]],
    number_of_stimuli: int,
    seed: int | None = None,
) -> list[dict[str, str]]:
    """Create a randomized sequence without adjacent repetitions.

    With exactly two colors, the sequence alternates between them. With more
    than two colors, each next color is selected randomly from all colors
    except the previously selected color.

    Args:
        colors: Color definitions containing at least ``name`` and ``hex``.
        number_of_stimuli: Number of stimulus presentations to generate.
        seed: Optional random seed for reproducible sequences.

    Returns:
        A list of color definitions in presentation order.

    Raises:
        ValueError: If the configuration is invalid.
    """
    if not colors:
        raise ValueError("At least one color must be configured.")
    if number_of_stimuli < 1:
        raise ValueError("number_of_stimuli must be at least 1.")
    if any("name" not in color or "hex" not in color for color in colors):
        raise ValueError("Every color requires 'name' and 'hex' fields.")

    rng = random.Random(seed)

    if len(colors) == 1:
        return [dict(colors[0]) for _ in range(number_of_stimuli)]

    if len(colors) == 2:
        first = rng.choice(list(colors))
        second = colors[1] if first is colors[0] else colors[0]
        return [
            dict(first if index % 2 == 0 else second)
            for index in range(number_of_stimuli)
        ]

    sequence: list[dict[str, str]] = []
    for _ in range(number_of_stimuli):
        candidates = [color for color in colors
                      if not sequence or color["name"] != sequence[-1]["name"]]
        sequence.append(dict(rng.choice(candidates)))
    return sequence

def generate_stimulus_durations(
    number_of_stimuli: int,
    min_seconds: float,
    max_seconds: float,
    seed: int | None = None,
) -> list[float]:
    """Generate uniformly distributed stimulus durations."""

    if number_of_stimuli < 1:
        raise ValueError("Number of stimuli must be at least 1.")

    if min_seconds <= 0:
        raise ValueError("Minimum duration must be greater than 0.")

    if max_seconds < min_seconds:
        raise ValueError("Maximum duration must be >= minimum duration.")

    rng = random.Random(seed)

    return [
        rng.uniform(min_seconds, max_seconds)
        for _ in range(number_of_stimuli)
    ]