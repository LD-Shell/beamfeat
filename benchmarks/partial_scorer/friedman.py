"""Friedman #1 on the 20 seeds of ../fitted_frequency/friedman.py, with the default scorer and the partial one.

Each seed draws 800 rows of ten uniform inputs and Gaussian noise of standard
deviation 1, fits on the first 600 and scores on the last 200, with the
estimator's seed the data's.

Usage: python -I friedman.py [--out results/friedman.jsonl]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from beamfeat import BeamFeatRegressor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from partial_scorer import PartialCorrelationScorer  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE / "results" / "friedman.jsonl")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as handle:
        for seed in range(20):
            rng = np.random.default_rng(seed)
            X = rng.uniform(0, 1, (800, 10))
            y = (10 * np.sin(np.pi * X[:, 0] * X[:, 1]) + 20 * (X[:, 2] - 0.5) ** 2 + 10 * X[:, 3] + 5 * X[:, 4]
                 + rng.normal(size=800))
            for scorer in ("default", "partial"):
                kwargs = {"scorer": PartialCorrelationScorer()} if scorer == "partial" else {}
                model = BeamFeatRegressor(random_state=seed, **kwargs)
                cpu = time.process_time()
                model.fit(X[:600], y[:600])
                cpu = time.process_time() - cpu
                formulas = list(model.formulas())
                record = {"seed": seed, "scorer": scorer, "r2": model.score(X[600:], y[600:]),
                          "terms": len(formulas), "cpu": cpu, "formulas": formulas}
                handle.write(json.dumps(record) + "\n")
                handle.flush()
                print(f"seed {seed:2d} {scorer:7s} R2={record['r2']:.4f} terms {len(formulas)}", flush=True)


if __name__ == "__main__":
    main()
