"""Would the floor of run.py change the default fit? python in_the_fit.py laws; python in_the_fit.py tail

"laws" fits those of ../exact_form/new_laws with and without the floor on the whole equation's test.
"tail" fits three lognormal inputs, the first of which does nothing to the mean while the noise may
grow with it, and counts the printed whole equations that read it. Each takes a few minutes on seven
cores and writes in_the_fit_<name>.csv.
"""
import logging
import os
import sys
import warnings
import zlib
from multiprocessing import get_context
from pathlib import Path

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exact_form/new_laws"))
import run  # noqa: E402
from laws import sample  # noqa: E402

from beamfeat import BeamFeatRegressor  # noqa: E402
from beamfeat import _base as base  # noqa: E402
from beamfeat.selection import _ConditionalPermutationSelector  # noqa: E402

base.BeamSearch.run = run._search  # new_laws' run.py shares one search between settings; here every fit has its own


def law(name, noise, rows, seed):
    text, ranges = run.LAWS[name]["text"], run.LAWS[name]["ranges"]
    X, y = sample(text, ranges, rows + 1000, [zlib.crc32(name.encode()), seed])
    a, b, q, e = X[:rows], y[:rows], X[rows:], y[rows:]
    b = b + noise * run.size(b) * np.random.default_rng([zlib.crc32(name.encode()), seed, 1]).standard_normal(rows)
    for floor in (False, True):
        _ConditionalPermutationSelector.student = floor
        model = BeamFeatRegressor(random_state=seed).fit(a, b)
        yield {"law": name, "noise": noise, "rows": rows, "seed": seed, "floor": floor, "used": model.whole_equation_used_,
               "exact": run.exact(text, model.sympy_equation(simplify=False), q[:400]), "r2": run.r2(e, run.predict(model, q, b.mean()))}


def tail(design, rows, seed):
    rng = np.random.default_rng([seed, rows])
    X = np.exp(rng.normal(0, 0.7, (rows, 3)))
    signal = 3 * X[:, 1] - (X[:, 1] ** 2 + 2 * X[:, 1] * X[:, 2] if design == "cancelling" else 0)
    y = signal + (1 if design == "constant noise" else X[:, 0]) * rng.normal(size=rows)
    for floor in (False, True):
        _ConditionalPermutationSelector.student = floor
        model = BeamFeatRegressor(random_state=seed).fit(X, y)
        reads = any("x0" in formula for formula in model.formulas())
        yield {"design": design, "rows": rows, "seed": seed, "floor": floor, "used": model.whole_equation_used_,
               "whole_equation_reads_x0": model.whole_equation_used_ and reads}


def job(task):
    warnings.simplefilter("ignore")
    logging.disable(logging.CRITICAL)
    return list({"laws": law, "tail": tail}[task[0]](*task[1:]))


if __name__ == "__main__":
    study = sys.argv[1]
    if study == "laws":
        tasks = [("laws", name, *cell) for name in run.LAWS for cell in ((0.01, 200, 0), (0.1, 200, 0), (0.1, 200, 1), (0.1, 1000, 0))]
    else:
        tasks = [("tail", d, n, s) for d in ("linear", "cancelling", "constant noise") for n in (120, 500) for s in range(150)]
    with get_context("fork").Pool(7) as pool:
        data = pd.DataFrame([row for part in pool.imap(job, tasks, chunksize=4) for row in part])
    data.to_csv(HERE / f"in_the_fit_{study}.csv", index=False, float_format="%.6g")
    if study == "laws":
        data["exact"] = data["exact"].eq(True)
        print(data.groupby(["rows", "noise", "floor"])[["exact", "used"]].sum())
        r2 = data.pivot(index=["law", "noise", "rows", "seed"], columns="floor", values="r2")
        change = r2[True] - r2[False]
        print("test R2 up / down by 0.005:", (change > 0.005).sum(), "/", (change < -0.005).sum(), "of", len(change))
    else:
        print(data.groupby(["design", "rows", "floor"])[["used", "whole_equation_reads_x0"]].sum())
