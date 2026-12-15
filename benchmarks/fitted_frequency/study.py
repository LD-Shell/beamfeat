"""Paired held-out tests for an unknown frequency on a product of two inputs."""
import csv
import sys

import numpy as np

from beamfeat import BeamFeatRegressor
from beamfeat.search import DEFAULT_FITTED


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["law", "frequency", "seed", "setting", "test_r2", "terms", "equation"])
    for name, frequency in [("sin", np.pi), ("cos", 4.7), ("sin", 1.0), ("cos", 18.0)]:
        for seed in range(5):
            rng = np.random.default_rng(seed)
            X = rng.uniform(0, 1, (1500, 5))
            y = getattr(np, name)(frequency * X[:, 0] * X[:, 1])
            for setting, extra in [
                ("default", {}),
                ("plain", {"unary_ops": BeamFeatRegressor().unary_ops + ("sin", "cos")}),
                ("scaled", {"fitted_ops": DEFAULT_FITTED + ("sin_scaled", "cos_scaled")}),
            ]:
                model = BeamFeatRegressor(random_state=seed, **extra).fit(X[:1000], y[:1000])
                writer.writerow([name, frequency, seed, setting, model.score(X[1000:], y[1000:]),
                                 len(model.formulas()), model.equation()])
                sys.stdout.flush()


if __name__ == "__main__":
    main()
