"""The default screen on an outcome that hangs on a rare event.

    python rare_outcome.py    # about half a minute on four cores; writes rare_outcome.csv

x is 0 or 1 with equal chance, b is 1 on a share p of the rows, and y = x*(p - b) plus uniform
noise of size 0.0004. The mean of y is zero whatever x is, so no term in x adds anything linear:
every rejection by the test of a term given the others is a false discovery. y does depend on x,
through its spread, so a rejection by the test of a formula on its own is a true one. The table
gives the mean over fits of the share of false discoveries among the rejections, at a nominal 10%.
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

FITS = 400


def false_share(task):
    rows, p, exact_form, seed = task
    warnings.simplefilter("ignore")
    rng = np.random.default_rng([77, seed])
    x = rng.integers(0, 2, rows).astype(float)
    y = x * (p - rng.binomial(1, p, rows)) + 0.0004 * rng.uniform(-1, 1, rows)
    model = BeamFeatRegressor(random_state=seed, exact_form=exact_form).fit(x[:, None], y)
    rejected = [r["test"] for r in model.selection_report_ if r["screened"]]
    return rejected.count("conditional") / len(rejected) if rejected and model.fdr_controlled_ else 0.0


if __name__ == "__main__":
    cells = [(200, 0.01, "auto"), (200, 0.01, False), (1000, 0.01, "auto"), (200, 0.5, "auto")]
    with Pool(4) as pool, open(Path(__file__).parent / "rare_outcome.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["rows", "p", "exact_form", "fits", "mean_false_share", "standard_error"])
        for rows, p, exact_form in cells:
            shares = np.array(pool.map(false_share, [(rows, p, exact_form, s) for s in range(FITS)], chunksize=10))
            writer.writerow([rows, p, exact_form, FITS, f"{shares.mean():.4f}", f"{shares.std() / FITS**0.5:.4f}"])
            file.flush()
