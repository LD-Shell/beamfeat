"""screen_equation's two tests of a term, on equations whose answer is known.

    python run.py            # about a minute on 6 cores; writes results/screen.csv

Each row of the table is 300 data sets: inputs uniform (x0 and x2 on 0 to 2, x1 on 0 to 1), noise at
half the signal's standard deviation. A term is right when the law contains it.
"""
import csv
import logging
import os
from multiprocessing import Pool
from pathlib import Path

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402

from beamfeat import screen_equation  # noqa: E402

RUNS, ROWS, TESTS = 300, (50, 100, 200, 500), ("marginal", "conditional")
# name: the equation screened, the law, and the terms of the first that belong to the second
CASES = {
    "terms that cancel": ("3*x0 - x0**2 - 2*x0*x1", lambda a, b, c: 3 * a - a**2 - 2 * a * b,
                          {"3*x0", "-x0**2", "-2*x0*x1"}),
    "terms that cancel, one false": ("3*x0 - x0**2 - 2*x0*x1 + 0.3*x2", lambda a, b, c: 3 * a - a**2 - 2 * a * b,
                                     {"3*x0", "-x0**2", "-2*x0*x1"}),
    "a plain sum, one false": ("x0 + x1**2 + x2", lambda a, b, c: a + b**2, {"x0", "x1**2"}),
    "a redundant term": ("x0 + x1 + 0.1*x0**3", lambda a, b, c: a + b, {"x0", "x1"}),
    "noise only": ("x0 + x1**2 + x0*x2", None, set()),
}


def one(task):
    case, n, seed = task
    equation, law, true = CASES[case]
    rng = np.random.default_rng([n, seed])
    X = np.column_stack([rng.uniform(0, 2, n), rng.uniform(0, 1, n), rng.uniform(0, 2, n)])
    y = law(*X.T) if law else np.zeros(n)
    y = y + (0.5 * y.std() if law else 1.0) * rng.standard_normal(n)
    out = []
    for test in TESTS:
        kept = {str(term) for term in screen_equation(equation, X, y, test=test, random_state=seed).kept_terms}
        out += [len(kept & true) / max(1, len(true)), kept == true, len(kept - true) / max(1, len(kept))]
    return out


if __name__ == "__main__":
    logging.disable(logging.WARNING)
    with Pool(6) as pool, open(Path(__file__).parent / "results" / "screen.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["case", "rows", "runs", "test", "true_terms_kept", "exactly_the_law", "fdr"])
        for case in CASES:
            for n in ROWS:
                means = np.mean(pool.map(one, [(case, n, seed) for seed in range(RUNS)]), axis=0)
                for k, test in enumerate(TESTS):
                    writer.writerow([case, n, RUNS, test, *(f"{v:.4f}" for v in means[3 * k : 3 * k + 3])])
