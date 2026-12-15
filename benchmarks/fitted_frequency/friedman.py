"""Friedman #1 with and without frequency fitting on identical rows."""
import csv
import sys

import numpy as np

from beamfeat import BeamFeatRegressor
from beamfeat.search import DEFAULT_FITTED


def main():
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["seed", "setting", "test_r2", "terms", "formula"])
    for seed in range(20):
        rng = np.random.default_rng(seed)
        X = rng.uniform(0, 1, (800, 10))
        y = (10 * np.sin(np.pi * X[:, 0] * X[:, 1])
             + 20 * (X[:, 2] - 0.5) ** 2
             + 10 * X[:, 3] + 5 * X[:, 4] + rng.normal(size=800))
        for name, extra in [("default", ()), ("scaled", ("sin_scaled", "cos_scaled"))]:
            model = BeamFeatRegressor(random_state=seed, fitted_ops=DEFAULT_FITTED + extra)
            model.fit(X[:600], y[:600])
            out.writerow([seed, name, model.score(X[600:], y[600:]), len(model.formulas()),
                          " | ".join(model.formulas())])
            sys.stdout.flush()


if __name__ == "__main__":
    main()
