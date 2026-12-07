"""Unit tests for stimulus sequence generation."""

from ps_eeg.experiments.visual_stimuli.randomization import (
    create_stimulus_sequence,
    generate_stimulus_durations,
)


def _color(name: str, hex_value: str, is_target: bool = False) -> dict:
    return {"id": name, "type": "color", "name": name, "value": hex_value, "is_target": is_target}


def test_two_colors_alternate():
    colors = [_color("red", "#FF0000", True), _color("blue", "#0000FF")]
    sequence = create_stimulus_sequence(colors, 6, seed=1)
    assert all(sequence[i]["name"] != sequence[i - 1]["name"] for i in range(1, 6))


def test_multiple_colors_have_no_adjacent_repetitions():
    colors = [
        _color("red", "#FF0000", True),
        _color("green", "#00FF00"),
        _color("blue", "#0000FF"),
    ]
    sequence = create_stimulus_sequence(colors, 20, seed=42)
    assert len(sequence) == 20
    assert all(sequence[i]["name"] != sequence[i - 1]["name"] for i in range(1, 20))


def test_durations_within_bounds():
    durations = generate_stimulus_durations(30, 3.0, 5.0, seed=0)
    assert len(durations) == 30
    assert all(3.0 <= d <= 5.0 for d in durations)
