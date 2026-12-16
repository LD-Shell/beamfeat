"""Prespecified anchors plus a random joint design. Unspecified fields use the baseline."""

from __future__ import annotations

import random

ANCHORS = {
    "parsimony_tol": [
        0.0001,
        0.0005,
        0.0015,
        0.002,
        0.0025,
        0.003,
        0.004,
        0.005,
        0.006,
        0.008,
        0.01,
        0.015,
        0.02,
    ],
    "node_penalty": [0.000025, 0.00005, 0.0001, 0.0002, 0.0003, 0.0005, 0.001],
    "beam_penalty": [0.001, 0.002, 0.005, 0.01],
    "equation_selection": ["path", "backward"],
    "parsimony_alpha": [0.01, 0.05, 0.1],
    "residual_slots": [5, 20],
    "beam_width": [25, 100, 200],
    "max_depth": [1, 3],
    "redundancy_threshold": [0.90, 0.99],
}


def settings():
    grid = [{}]
    for name, values in ANCHORS.items():
        grid.extend({name: v} for v in values)
    grid.extend(
        dict(node_penalty=node, beam_penalty=beam)
        for node, beam in [(0.0001, 0.002), (0.00005, 0.001), (0.0002, 0.002), (0.0003, 0.005)]
    )
    grid.extend(
        dict(node_penalty=node, parsimony_tol=tol)
        for node, tol in [(0.00005, 0.002), (0.0001, 0.003), (0.0002, 0.003), (0.0001, 0.005)]
    )
    rng = random.Random(195289)
    for i in range(24):
        args = dict(
            max_depth=rng.choice([1, 2, 2, 2, 3]),
            beam_width=rng.choice([25, 50, 75, 100, 200]),
            parsimony_tol=rng.choice([0.0001, 0.001, 0.002, 0.003, 0.005, 0.01, 0.02]),
            node_penalty=rng.choice([0, 0, 0.00005, 0.0001, 0.0002, 0.0005, 0.001]),
            beam_penalty=rng.choice([0, 0, 0.001, 0.002, 0.005, 0.01]),
            redundancy_threshold=rng.choice([0.90, 0.95, 0.99]),
            residual_slots=rng.choice([0, 0, 5, 10, 20]),
            parsimony_alpha=rng.choice([None, None, None, None, 0.01, 0.05, 0.1]),
        )
        if i % 3:
            args.update(
                equation_selection="path" if i % 3 == 1 else "backward",
                validation_fraction=rng.choice([0.1, 0.15, 0.2, 0.25, 0.3]),
                equation_tolerance=rng.choice([0, 0.002, 0.005, 0.01, 0.02]),
            )
        grid.append(args)
    return {f"s{i:02}": v for i, v in enumerate(grid)}
