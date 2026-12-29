"""How often the test of a term given the others rejects a true null, on few rows.

    python run.py            # about six minutes on five cores; writes results.csv

The target is twice one column plus noise, and the other column, whose coefficient is zero, is
tested given the first. The share of its p-values at most 0.05 should be 5%. "permutations" is the
test the fit uses; "floored", that of fit_report() and screen_equation(), is never below Student's
p-value on the rows the coefficient rests on.
"""
import csv
import logging
import os
from multiprocessing import Pool
from pathlib import Path

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402

from beamfeat.selection import _ConditionalPermutationSelector  # noqa: E402

SEEDS, ROWS = 4000, (50, 100, 200, 500, 1000)
DESIGNS = {
    "even": "normal noise of constant size",
    "growing": "normal noise that grows with the tested column",
    "rare": "a tested column that is 1 on a tenth of the rows and 0 elsewhere, normal noise five times larger there",
    "rare, skewed": "the same column, exponential noise five times larger there",
    "heavy tail": "a lognormal tested column, normal noise that grows with it",
}


def sample(design, n, seed):
    rng = np.random.default_rng([41, seed, n])
    first, z = rng.normal(size=n), rng.uniform(-1, 1, n)
    if design.startswith("rare"):
        tested = (z > 0.8).astype(float)
        noise = (0.25 + tested) * (rng.exponential(size=n) - 1 if "skewed" in design else rng.normal(size=n))
    elif design == "heavy tail":
        tested = np.exp(rng.normal(size=n))
        noise = tested * rng.normal(size=n)
    else:
        tested = 0.6 * first + z
        noise = (0.2 + np.abs(tested) if design == "growing" else 1.0) * rng.normal(size=n)
    return np.column_stack([first, tested]), 2 * first + noise


def rejections(task):
    design, n, start = task
    logging.disable(logging.WARNING)
    counts = np.zeros(2, dtype=int)
    for seed in range(start, start + 100):
        X, y = sample(design, n, seed)
        test = _ConditionalPermutationSelector(n_permutations=499, auto_permutations=False, random_state=seed)
        for k, test.student in enumerate((False, True)):
            counts[k] += test.select(X, y).p_values[1] <= 0.05
    return counts


if __name__ == "__main__":
    with Pool(5) as pool, open(Path(__file__).parent / "results.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["design", "rows", "test", "seeds", "share_at_most_0.05", "standard_error"])
        for design in DESIGNS:
            for n in ROWS:
                counts = sum(pool.map(rejections, [(design, n, s) for s in range(0, SEEDS, 100)]))
                for test, share in zip(("permutations", "floored"), counts / SEEDS, strict=True):
                    writer.writerow([design, n, test, SEEDS, f"{share:.4f}", f"{(share * (1 - share) / SEEDS) ** 0.5:.4f}"])
