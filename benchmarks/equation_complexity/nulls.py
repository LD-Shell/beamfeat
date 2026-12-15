"""Global null control with independent Gaussian features and target."""

import csv
import os
import warnings
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from settings import OPTIONS

from beamfeat import BeamFeatRegressor, NoDiscoveriesWarning


def run(seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(300, 5))
    y = rng.normal(size=300)
    result = {"seed": seed}
    for name, options in OPTIONS.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", NoDiscoveriesWarning)
            model = BeamFeatRegressor(random_state=seed, **options).fit(X, y)
        report = model.selection_report_
        assert all(row["screened"] for row in report if row["kept"])
        assert sorted(model.formulas()) == sorted(row["formula"] for row in report if row["kept"])
        result[name] = model.selection_result_.n_selected
        result[name + "_printed"] = model.n_features_out_
    return result


if __name__ == "__main__":
    with get_context("spawn").Pool(int(os.environ.get("PROCESSES", 2))) as pool:
        rows = pool.map(run, range(100))
    with Path(__file__).with_name("nulls.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for method in OPTIONS:
        print(method, sum(r[method] > 0 for r in rows), sum(r[method + "_printed"] > 0 for r in rows))
