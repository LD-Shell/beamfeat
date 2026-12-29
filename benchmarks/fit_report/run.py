"""Does fit_report() keep its word on new rows? Coverage of its 95% intervals and errors of its tests.

    python run.py --fits 60 --workers 5

Each fit's equation is checked on 10 fresh samples of 50, 200 and 1,000 rows. The true coefficients are
those of the least-squares fit of the noiseless signal on the equation's terms, on 200,000 rows; a term's null
is true when that coefficient is 0, which happens when the other terms hold the whole signal.

`level.csv` holds the errors on one fixed term that does nothing: how often its null is rejected at
q = 0.1 and how often its interval covers 0, on columns whose effect rests on many rows or on few.
"""
import argparse
import logging
import os
import warnings
from multiprocessing import get_context
from pathlib import Path

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from beamfeat import BeamFeatRegressor  # noqa: E402

SIZES, SAMPLES = (50, 200, 1000), 10
DESIGNS = {  # columns, signal, noise
    "product": (12, lambda X: X[:, 0] * X[:, 1], lambda X, g: 4 * g.standard_normal(len(X))),
    "growing noise": (12, lambda X: X[:, 0] * X[:, 1], lambda X, g: 0.4 * X[:, 0] * X[:, 1] * g.standard_normal(len(X))),
    "skewed noise": (12, lambda X: X[:, 0] * X[:, 1], lambda X, g: 4 * (g.exponential(1, len(X)) - 1)),
    "cancelling": (5, lambda X: 3 * X[:, 0] - X[:, 0] ** 2 - 2 * X[:, 0] * X[:, 1],
                   lambda X, g: 3 * g.standard_normal(len(X))),
    "outside the search": (6, lambda X: np.sin(2 * X[:, 0]) * X[:, 1] + np.sqrt(X[:, 2] + X[:, 3]),
                           lambda X, g: g.standard_normal(len(X))),
}


NULLS = {  # a column that does nothing, and the noise
    "uniform column, normal noise": lambda g, n: (g.uniform(1, 6, n), lambda x: g.standard_normal(n)),
    "lognormal column, noise growing with it": lambda g, n: (g.lognormal(size=n), lambda x: x * g.standard_normal(n)),
    "1 on a tenth of the rows, normal noise": lambda g, n: ((g.random(n) < 0.1) * 1.0, lambda x: g.standard_normal(n)),
    "1 on a tenth of the rows, skewed noise, larger there":
        lambda g, n: ((g.random(n) < 0.1) * 1.0, lambda x: (0.25 + x) * (g.exponential(1, n) - 1)),
}
TRIALS = 2000


def level(task):
    """Samples of new rows on which the equation's one term, x0, does nothing."""
    logging.disable(logging.CRITICAL)
    warnings.simplefilter("ignore")
    design, n, start = task
    rng = np.random.default_rng([713, n, start, list(NULLS).index(design)])
    X = rng.standard_normal((600, 1))
    model = BeamFeatRegressor(random_state=0, max_depth=0).fit(X, 2 * X[:, 0] + rng.standard_normal(600))
    assert model.formulas() == ["x0"]
    rows = []
    for _ in range(100):
        x, noise = NULLS[design](rng, n)
        term = model.fit_report(x[:, None], noise(x)).terms[0]
        if term.new_interval is None:  # too few ones to test at all
            continue
        rows.append({"design": design, "n": n, "rejected": term.new_rejected, "effective": term.effective_rows,
                     "covered": term.new_interval[0] <= 0 <= term.new_interval[1], "flagged": term.few_rows})
    return rows


def job(task):
    logging.disable(logging.CRITICAL)
    warnings.simplefilter("ignore")
    design, seed = task
    columns, signal, noise = DESIGNS[design]
    rng = np.random.default_rng([seed, list(DESIGNS).index(design)])

    def draw(n):
        X = rng.uniform(1, 6, (n, columns))
        return X, signal(X) + noise(X, rng)

    model = BeamFeatRegressor(random_state=seed).fit(*draw(500))
    if not model.features_:
        return []
    X = rng.uniform(1, 6, (200_000, columns))
    F = model._apply(X, warn=False)
    if not np.isfinite(F).all():
        return []
    scale = F.std(axis=0)
    design_matrix = np.column_stack([np.ones(len(F)), (F - F.mean(axis=0)) / scale])
    true = np.linalg.lstsq(design_matrix, signal(X), rcond=None)[0][1:]
    null, true = np.abs(true) < 1e-6 * signal(X).std(), true / scale
    rows = []
    for n in SIZES:
        for sample in range(SAMPLES):
            report = model.fit_report(*draw(n))
            if report.new_rows.n_tested == 0:
                continue
            terms = report.terms
            covered = [t.new_interval[0] <= b <= t.new_interval[1] for t, b in zip(terms, true, strict=True)]
            rejected = np.array([t.new_rejected for t in terms])
            rows.append({"design": design, "seed": seed, "n": n, "sample": sample, "terms": len(terms),
                         "covered": np.mean(covered), "false_nulls": int((~null).sum()), "true_nulls": int(null.sum()),
                         "power": rejected[~null].mean() if (~null).any() else np.nan,
                         "fdp": rejected[null].sum() / max(1, rejected.sum())})
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fits", type=int, default=100)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    with get_context("fork").Pool(args.workers) as pool:
        tasks = [(d, n, s) for d in NULLS for n in SIZES for s in range(TRIALS // 100)]
        errors = pd.DataFrame([r for part in pool.imap(level, tasks) for r in part])
        errors = errors.groupby(["design", "n"], sort=False).mean().join(errors.groupby(["design", "n"]).size().rename("samples"))
        errors.round(4).to_csv(here / "level.csv")
        print(errors.round(3).to_string())
        rows = [r for part in pool.imap_unordered(job, [(d, s) for s in range(args.fits) for d in DESIGNS]) for r in part]
    data = pd.DataFrame(rows).sort_values(["design", "seed", "n", "sample"])
    out = here / "results.csv.gz"
    data.to_csv(out, index=False, float_format="%.6g")
    fits = data.groupby(["design", "n", "seed"])[["terms", "covered", "true_nulls", "power", "fdp"]].mean()
    table = fits.groupby(["design", "n"]).mean()
    table["covered_se"] = fits["covered"].groupby(["design", "n"]).sem()
    print((table * [1, 100, 1, 100, 100, 100]).round(2).to_string())
