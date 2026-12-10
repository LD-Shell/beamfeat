"""Which held-out rows should ExtrapolationWarning flag?

The rows are the held-out rows of the release comparison's suite (its 24
regression datasets) and its five high-dimensional datasets, on the same five
70/30 splits, fitted at the default and at parsimony_alpha=0.05. For every
fit this records, per held-out row, what the candidate rules look at and the
row's error:

- beyond: the largest distance by which a term lies beyond its training
  range, in widths of that range (0.8.3 warns above 1.0);
- beyond_div: the same over the terms that divide by an input column, a
  reciprocal of a column or a quotient with a column as its denominator,
  the denominators 0.8.3's narrower guard admits;
- pole_ratio: over the columns such a term divides by, the smallest ratio of
  the row's distance from zero to the smallest distance of the training
  rows, on their side of zero (0 when the row is at zero or past it);
- error: prediction less target.

The rules compared, and the choice, fixed before the fits were run:

- now: beyond > 1.0 (0.8.3);
- (a) beyond > 0.5;
- (b) beyond_div > 0.5, or beyond > 1.0;
- (c) pole_ratio < 2/3, or beyond > 1.0. A reciprocal 1/x of a column whose
  training values reach well above their smallest reaches 0.5 widths beyond
  its range near where x is two thirds of its smallest training value, so
  (c) is (b)'s threshold measured on the column, whatever the term does with
  the reciprocal.

A flagged row has an ordinary error when its absolute error is at most twice
s, the fit's root mean squared error on its held-out rows with every term
inside its training range. The rule chosen is the one that flags the tips
row (split 1, a bill of 3.07, below the training bills of 5.75 to 48.33) at
parsimony_alpha=0.05, with the fewest flags on rows of ordinary error; ties go
to the rule with fewer flags.

Usage: python -I -B study.py --out results/fits_0.8.3.jsonl [--workers 8]
(the repository keeps that file gzipped, as results/fits_0.8.3.jsonl.gz)
"""

import argparse
import json
import os
import re
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "release_comparison"))
sys.path.insert(0, str(HERE.parent))

SETTINGS = {"default": {}, "parsimony_alpha": {"parsimony_alpha": 0.05}}
COLUMN = re.compile(r"x(\d+)")


def items():
    import harness as h

    suite = [("suite", name) for _, name in h.suite_items() if not name.startswith("breast_cancer:")]
    return suite + list(h.highdim_items())


def denominators(node):
    """Input columns that ``node`` divides by, anywhere in it."""
    from beamfeat.expression import OPERATORS

    found, stack = set(), [node]
    while stack:
        current = stack.pop()
        spec = OPERATORS.get(current.op)
        if spec is not None and spec.input_domain is not None and current.children[spec.denominator].is_leaf:
            found.add(int(COLUMN.fullmatch(str(current.children[spec.denominator].column)).group(1)))
        stack.extend(current.children)
    return sorted(found)


def compact(values):
    return [None if not np.isfinite(v) else float(f"{v:.6g}") for v in values]


def fit_one(study, name, setting):
    import harness as h

    import beamfeat
    from beamfeat import BeamFeatRegressor

    warnings.simplefilter("ignore")
    X, y, Xt, yt, _, base, _ = h.load_item(study, name)
    started = time.perf_counter()
    model = BeamFeatRegressor(**base, **SETTINGS[setting]).fit(X, y)
    seconds = time.perf_counter() - started
    record = {"version": beamfeat.__version__, "study": study, "item": name, "setting": setting,
              "seconds": round(seconds, 2), "formulas": list(model.feature_formulas_)}
    if not len(model.feature_formulas_):
        record["empty"] = True
        return record
    terms = model._apply(Xt)
    prediction = model.predict(Xt)
    low, high = model.feature_ranges_[:, 0], model.feature_ranges_[:, 1]
    width = np.where(high > low, high - low, np.inf)
    with np.errstate(invalid="ignore"):
        beyond_terms = np.nan_to_num(np.maximum(terms - high, low - terms) / width, nan=-np.inf)
    divides = [denominators(node) for node in model.features_]
    div_terms = np.array([bool(d) for d in divides])
    beyond = beyond_terms.max(axis=1)
    beyond_div = beyond_terms[:, div_terms].max(axis=1) if div_terms.any() else np.full(len(Xt), -np.inf)
    pole_ratio = np.full(len(Xt), np.inf)
    distances = {}
    for column in sorted({c for d in divides for c in d}):
        train = X[:, column]
        if train.min() > 0:
            side, distance = 1.0, float(train.min())
        elif train.max() < 0:
            side, distance = -1.0, float(-train.max())
        else:
            distances[column] = None  # the training rows reach zero: no side to measure from
            continue
        distances[column] = distance
        new = side * Xt[:, column]
        pole_ratio = np.minimum(pole_ratio, np.where(new > 0, new / distance, 0.0))
    record.update({
        "denominators": divides, "training_distance": {str(k): v for k, v in distances.items()},
        "beyond": compact(beyond), "beyond_div": compact(beyond_div), "pole_ratio": compact(pole_ratio),
        "error": compact(prediction - yt),
        "undefined": int(np.count_nonzero(np.isnan(terms).any(axis=1))),
    })
    if name.startswith("tips:"):
        record["x0"] = compact(Xt[:, 0])
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.out.exists():
        done = {(r["item"], r["setting"]) for r in map(json.loads, args.out.open())}
    tasks = [(study, name, setting) for study, name in items() for setting in SETTINGS
             if (name, setting) not in done]
    print(f"{len(tasks)} fits to run, {len(done)} already done", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool, args.out.open("a") as handle:
        futures = {pool.submit(fit_one, *task): task for task in tasks}
        for future in as_completed(futures):
            study, name, setting = futures[future]
            try:
                record = future.result()
            except Exception as exc:  # noqa: BLE001
                record = {"study": study, "item": name, "setting": setting,
                          "error_message": f"{type(exc).__name__}: {exc}"[:300]}
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            print(f"{name} {setting} done", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
