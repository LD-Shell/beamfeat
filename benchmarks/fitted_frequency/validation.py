"""Paired SRBench comparison with new outer splits and inner model selection.

Run with SRBENCH pointing to the wrapper checkout and PANEL to the directory
containing 25 dataset folders. Each worker fits one split at a time.
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from collections import Counter
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from residual import OPS, ResidualProbe
from sklearn.base import clone
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, train_test_split

from beamfeat import BeamSearch
from beamfeat._rendering import _tree_size
from beamfeat.search import DEFAULT_FITTED

sys.path.insert(0, str(Path(os.environ["SRBENCH"]) / "experiment"))
from methods.beamfeat import regressor as wrapper
from read_file import read_file
from seeds import SEEDS
from symbolic_utils import complexity, get_sympy_model

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("OUT", HERE / "validation"))
SEEDS = SEEDS[5:10]


BASE = [{k: v[0] for k, v in entry.items()} for entry in wrapper.hyper_params] + [{}]
GRID = (
    BASE
    + [{"fitted_ops": DEFAULT_FITTED + OPS, "max_depth": d} for d in (2, 3)]
    + [{"probe": True, "max_depth": d} for d in (2, 3)]
)
GRIDS = {"base": list(range(6)), "frequency": list(range(8)), "probe": [*range(6), 8, 9]}


def evaluate(index, seed, X, y, Xv, yv, columns=None, path=None):
    options = GRID[index].copy()
    method = ResidualProbe if options.pop("probe", False) else BeamSearch
    estimator = clone(wrapper.est).set_params(**options, random_state=seed)
    with warnings.catch_warnings(record=True) as notices, patch("beamfeat._base.BeamSearch", method):
        warnings.simplefilter("always")
        estimator.fit(X, y)
        prediction = estimator.predict(Xv)
    row = {
        "r2": float(r2_score(yv, prediction)),
        "size": sum(_tree_size(node) for node in estimator.features_),
        "warnings": dict(Counter(w.category.__name__ for w in notices)),
    }
    if path is not None:
        formula = wrapper.model(estimator, pd.DataFrame(X[:1], columns=columns))
        row.update(
            formula=formula,
            nodes=int(complexity(get_sympy_model(formula, str(path)))),
            mse=float(np.mean((yv - prediction) ** 2)),
        )
    return row


def record_fit(*args):
    """Keep failures beside the other candidates, without ranking failed fits."""
    try:
        result = evaluate(*args)
        if not np.isfinite(result["r2"]):
            raise ValueError("Nonfinite R²")
        return result
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def choose(folds, indices):
    scores = np.array([[f[i]["r2"] for f in folds] for i in indices])
    mean = scores.mean(axis=1)
    best = int(mean.argmax())
    cutoff = mean[best] - scores[best].std(ddof=1) / np.sqrt(len(folds))
    eligible = np.flatnonzero(mean >= cutoff)
    shortest = min(eligible, key=lambda j: (sum(f[indices[j]]["size"] for f in folds), -mean[j]))
    return indices[best], indices[shortest]


def fit_split(task):
    path, seed = task
    name = path.parent.name
    out = OUT / f"{name}_{seed}.json"
    if out.exists():
        return "cached " + out.name
    X, y, names = read_file(str(path), use_dataframe=False)
    X, Xt, y, yt = train_test_split(X, y, random_state=seed, test_size=0.25)
    fits = []
    # R² needs at least two validation rows, including on tiny datasets.
    for tr, va in KFold(n_splits=min(3, len(X) // 2)).split(X):
        rows = []
        for i, entry in enumerate(GRID):
            if entry.get("categorical_columns") == "auto" and not wrapper.category_columns(X[tr]):
                plain = {k: v for k, v in entry.items() if k != "categorical_columns"}
                match = BASE.index(plain)
                if match < i:
                    rows.append(rows[match])
                    continue
            rows.append(record_fit(i, seed, X[tr], y[tr], X[va], y[va]))
        fits.append(rows)
    choices = {}
    if not any("error" in row for fold in fits for row in fold):
        for grid, indices in GRIDS.items():
            choices[grid], choices[grid + "_1se"] = choose(fits, indices)
    test = {i: record_fit(i, seed, X, y, Xt, yt, names, path) for i in sorted(set(choices.values()))}
    record = dict(dataset=name, seed=seed, folds=fits, choices=choices, test=test, test_var=float(np.var(yt)))
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, allow_nan=False))
    failed = out.with_suffix(".failed")
    if not choices or any("error" in row for row in test.values()):
        tmp.replace(failed)
        return "failed " + failed.name
    tmp.replace(out)
    failed.unlink(missing_ok=True)
    return "ok " + out.name


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    paths = sorted(Path(os.environ["PANEL"]).glob("*/*.tsv.gz"), key=lambda p: (-p.stat().st_size, p.name))
    assert len(paths) == 25 and len(GRID) == 10
    tasks = [(p, seed) for p in paths for seed in SEEDS]
    failures = 0
    with get_context("spawn").Pool(int(os.environ.get("PROCESSES", 8))) as pool:
        for result in pool.imap_unordered(fit_split, tasks):
            print(result, flush=True)
            failures += result.startswith("failed ")
    if failures:
        raise SystemExit(f"{failures} incomplete splits. See *.failed in {OUT}")
