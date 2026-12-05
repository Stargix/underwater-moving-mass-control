"""Reproducible sensitivity variants of a nominal vehicle model."""

from dataclasses import replace

import numpy as np


def random_plant(nominal, seed):
    """Generate a synthetic plant. The ranges are sensitivity assumptions."""
    if nominal.actuation_model != "piecewise_static" or not nominal.thrust_force_knots:
        raise ValueError("Random thrust sensitivity requires a piecewise-static thrust curve")
    random = np.random.default_rng(seed)
    drag_scale = random.uniform(0.8, 1.2)
    thrust_scale = random.uniform(0.8, 1.2)
    rail_slew_scale = random.uniform(0.8, 1.2)
    rail_force_scale = random.uniform(0.8, 1.2)
    volume_scale = random.uniform(0.98, 1.02)
    return replace(
        nominal,
        volume=nominal.volume * volume_scale,
        drag_linear_v=tuple(value * drag_scale for value in nominal.drag_linear_v),
        drag_quadratic_v=tuple(value * drag_scale for value in nominal.drag_quadratic_v),
        thrust_force_knots=tuple(value * thrust_scale for value in nominal.thrust_force_knots),
        rail_reference_slew_rate=nominal.rail_reference_slew_rate * rail_slew_scale,
        rail_max_force=nominal.rail_max_force * rail_force_scale,
        provenance={
            **nominal.provenance,
            "sensitivity_seed": seed,
            "sensitivity_note": "Synthetic independent scaling, not hardware data",
        },
    )
