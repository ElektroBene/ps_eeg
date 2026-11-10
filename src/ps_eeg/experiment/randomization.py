
"""Generate reproducible randomized stimulus sequences."""

import random


def generate_color_sequence(colors, number_of_stimuli, random_seed=None):
    """
    Generate a randomized sequence of color stimuli.

    For two colors, the sequence alternates between both colors.
    For more than two colors, each color is presented once per cycle,
    with a randomized order.

    Args:
        colors (list): List of color dictionaries.
        number_of_stimuli (int): Total number of presentations.
        random_seed (int | None): Optional random seed.

    Returns:
        list: Randomized list of color dictionaries.
    """
    if not colors:
        raise ValueError("At least one color must be configured.")

    if number_of_stimuli < 1:
        raise ValueError("number_of_stimuli must be at least 1.")

    if len(colors) != len({color["name"] for color in colors}):
        raise ValueError("Color names must be unique.")

    rng = random.Random(random_seed)

    # One color: repeat the same color.
    if len(colors) == 1:
        return [colors[0]] * number_of_stimuli

    # Two colors: alternate between both colors.
    if len(colors) == 2:
        first_color = rng.choice(colors)
        second_color = colors[1] if first_color == colors[0] else colors[0]

        return [
            first_color if i % 2 == 0 else second_color
            for i in range(number_of_stimuli)
        ]

    # More than two colors: shuffle each complete cycle.
    sequence = []
    previous_color = None

    while len(sequence) < number_of_stimuli:
        cycle = colors.copy()
        rng.shuffle(cycle)

        # Avoid identical colors at cycle boundaries if possible.
        if cycle[0] == previous_color and len(cycle) > 1:
            cycle[0], cycle[1] = cycle[1], cycle[0]

        sequence.extend(cycle)
        previous_color = cycle[-1]

    return sequence[:number_of_stimuli]
