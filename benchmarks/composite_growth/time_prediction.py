"""Compare ordinary calls and sparse overflows on the same fixed regression."""

import argparse
import csv
import hashlib
import sys
import warnings
from time import process_time_ns

import numpy as np

from beamfeat import BeamFeatRegressor, combine, leaf, transform


class Example(BeamFeatRegressor):
    def _search(self, *args):
        x, y, z = [leaf(f"x{i}") for i in range(3)]
        return [transform("exp", combine("div", x, y)), z, transform("square", y)]


def measure(model, batch, repeats):
    try:
        pred = model.predict(batch)
    except ValueError as e:
        if "infinity" not in str(e):
            raise
        return "ValueError", ""
    assert np.all(np.isfinite(pred))
    elapsed = []
    for _ in range(15):
        start = process_time_ns()
        for _ in range(repeats):
            model.predict(batch)
        elapsed.append((process_time_ns() - start) / repeats / 1e3)
    return hashlib.sha256(pred.tobytes()).hexdigest()[:24], round(float(np.median(elapsed)), 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", choices=["previous", "repair"])
    args = parser.parse_args()
    rng = np.random.default_rng(33591)
    X = rng.uniform(0.5, 1.5, (4096, 3))
    X[:, 0] *= 0.001
    x, y, z = X.T
    model = Example(selector=None, alpha=0, random_state=119).fit(X, np.exp(x / y) + z + y**2)
    assert len(model.features_) == 3
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if args.version == "previous":
        writer.writerow(["version", "rows", "overflows", "digest", "median_cpu_us"])
    for size, count in [(1, 0), (128, 0), (4096, 0), (4096, 1), (4096, 32), (4096, 4096)]:
        batch = X[:size].copy()
        batch[:count, :2] = [0.709, 0.001]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            key, micros = measure(model, batch, 2 if count > 32 else 40)
        assert (key == "ValueError") == (args.version == "previous" and count > 0)
        writer.writerow([args.version, size, count, key, micros])


if __name__ == "__main__":
    main()
