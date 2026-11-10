"""Unit tests for stimulus sequence generation."""

from ps_eeg.experiment.randomization import create_stimulus_sequence


def test_two_colors_alternate():
    colors = [{"name": "red", "hex": "#FF0000"}, {"name": "blue", "hex": "#0000FF"}]
    sequence = create_stimulus_sequence(colors, 6, seed=1)
    assert all(sequence[i]["name"] != sequence[i - 1]["name"] for i in range(1, 6))


def test_multiple_colors_have_no_adjacent_repetitions():
    colors = [
        {"name": "red", "hex": "#FF0000"},
        {"name": "green", "hex": "#00FF00"},
        {"name": "blue", "hex": "#0000FF"},
    ]
    sequence = create_stimulus_sequence(colors, 20, seed=42)
    assert len(sequence) == 20
    assert all(sequence[i]["name"] != sequence[i - 1]["name"] for i in range(1, 20))
