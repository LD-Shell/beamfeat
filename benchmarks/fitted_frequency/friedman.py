"""Friedman #1 with three searches on identical rows."""

import csv
import sys
from time import process_time
from unittest.mock import patch

import numpy as np
from residual import OPS, ResidualProbe

from beamfeat import BeamFeatRegressor, BeamSearch
from beamfeat.search import DEFAULT_FITTED


def product_sines(features):
    """Frequencies used in sin(a*x0*x1), including within a larger expression."""
    return sorted(
        {
            node.const if node.const is not None else 1.0
            for feature in features
            for node in feature.subnodes()
            if node.op in ("sin", "sin_scaled")
            and node.children[0].op == "mul"
            and all(child.is_leaf for child in node.children[0].children)
            and node.columns() == {"x0", "x1"}
        }
    )


def main():
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["seed", "setting", "test_r2", "terms", "formula", "product_sines", "fit_cpu_s"])
    settings = [("default", (), BeamSearch), ("scaled", OPS, BeamSearch), ("probe", (), ResidualProbe)]
    # Warm up each path once, then rotate the fit order across seeds.
    for seed in [20, *range(20)]:
        rng = np.random.default_rng(seed)
        X = rng.uniform(0, 1, (800, 10))
        y = (
            10 * np.sin(np.pi * X[:, 0] * X[:, 1])
            + 20 * (X[:, 2] - 0.5) ** 2
            + 10 * X[:, 3]
            + 5 * X[:, 4]
            + rng.normal(size=800)
        )
        shift = seed % len(settings)
        for name, extra, search in settings[shift:] + settings[:shift]:
            model = BeamFeatRegressor(random_state=seed, fitted_ops=DEFAULT_FITTED + extra)
            with patch("beamfeat._base.BeamSearch", search):
                start = process_time()
                model.fit(X[:600], y[:600])
                seconds = process_time() - start
            if seed == 20:
                continue
            out.writerow(
                [
                    seed,
                    name,
                    model.score(X[600:], y[600:]),
                    len(model.formulas()),
                    " | ".join(model.formulas()),
                    " ".join(map(str, product_sines(model.features_))),
                    round(seconds, 6),
                ]
            )
            sys.stdout.flush()


if __name__ == "__main__":
    main()
