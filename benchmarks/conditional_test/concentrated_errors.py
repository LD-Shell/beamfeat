"""The test of fit_report(X_new, y_new) when the errors, not the term, sit on few rows.

    python concentrated_errors.py    # about half a minute on four cores; writes concentrated_errors.csv

The tested column is uniform on (-1, 1) and the target is noise of mean zero, twenty times larger on
the 5% of rows where the column is above 0.9. Every rejection is false: a test at 10% should reject
in 10% of samples. "flagged" is the share of samples in which the term was marked few_rows.
"""
import csv
import os
import warnings
from multiprocessing import Pool
from pathlib import Path

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402

from beamfeat import BeamFeatRegressor  # noqa: E402

SAMPLES = 2000
MODEL = None


def fixed_term():
    """Fit, in each worker, a model whose one term is x0, so that every sample tests the same equation."""
    global MODEL
    warnings.simplefilter("ignore")
    x = np.random.default_rng(0).uniform(-1, 1, (100, 1))
    model = BeamFeatRegressor(max_depth=0, selector=None, exact_form=False, random_state=0).fit(x, x[:, 0])
    assert model.formulas() == ["x0"]
    MODEL = model


def tested(task):
    noise, rows, seed = task
    rng = np.random.default_rng([5, seed])
    x, z = rng.uniform(-1, 1, rows), rng.normal(size=rows)
    y = np.where(x > 0.9, 1, 0.05) * (np.exp(z - 0.5) - 1 if noise == "lognormal" else z)
    term = MODEL.fit_report(x[:, None], y).terms[0]
    return term.new_p_value <= 0.1, term.few_rows


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    with Pool(4, initializer=fixed_term) as pool, open(Path(__file__).parent / "concentrated_errors.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["noise", "rows", "samples", "rejected_at_0.1", "standard_error", "flagged"])
        for noise in ("normal", "lognormal"):
            for rows in (200, 500):
                rate, flagged = np.mean(pool.map(tested, [(noise, rows, s) for s in range(SAMPLES)], chunksize=50), axis=0)
                writer.writerow([noise, rows, SAMPLES, f"{rate:.4f}", f"{(rate * (1 - rate) / SAMPLES) ** 0.5:.4f}", f"{flagged:.4f}"])
