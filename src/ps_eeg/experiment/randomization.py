"""Generate randomized stimulus sequences."""

from __future__ import annotations

import random
from collections.abc import Sequence


def create_stimulus_sequence(
    stimuli: Sequence[dict[str, str | bool]],
    number_of_stimuli: int,
    seed: int | None = None,
) -> list[dict[str, str | bool]]:
    """Create a randomized sequence without adjacent repetitions.

    With exactly two stimuli, the sequence alternates between them. With more
    than two stimuli, each next stimulus is selected randomly from all
    stimuli except the previously selected one.
    """
    if not stimuli:
        raise ValueError("At least one stimulus must be configured.")

    if number_of_stimuli < 1:
        raise ValueError("number_of_stimuli must be at least 1.")

    required_fields = {"id", "type", "name", "value", "is_target"}
    if any(not required_fields.issubset(stimulus) for stimulus in stimuli):
        raise ValueError(
            "Every stimulus requires 'id', 'type', 'name', 'value' "
            "and 'is_target' fields."
        )

    rng = random.Random(seed)

    if len(stimuli) == 1:
        return [dict(stimuli[0]) for _ in range(number_of_stimuli)]

    if len(stimuli) == 2:
        first = rng.choice(list(stimuli))
        second = stimuli[1] if first is stimuli[0] else stimuli[0]
        return [
            dict(first if index % 2 == 0 else second)
            for index in range(number_of_stimuli)
        ]

    sequence: list[dict[str, str | bool]] = []

    for _ in range(number_of_stimuli):
        candidates = [
            stimulus
            for stimulus in stimuli
            if not sequence or stimulus["id"] != sequence[-1]["id"]
        ]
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