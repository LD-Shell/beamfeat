"""Refit the paired benchmark to verify both public SymPy exports on every test row."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from multiprocessing import get_context
from pathlib import Path
from time import process_time

import numpy as np
import sympy as sp
from checks import nodes, verify

from beamfeat import BeamFeatRegressor

HERE = Path(__file__).resolve().parent
OUT = HERE / "raw"
sys.path.insert(0, str(HERE.parent / "backward_elimination"))
from run import STUDIES, data, tasks  # noqa: E402

REFERENCE = {}


def evaluate(expr, X):
    symbols = sorted(expr.free_symbols, key=str)
    values = [X[:, int(s.name[1:])] for s in symbols]
    with np.errstate(all="ignore"):
        result = sp.lambdify(symbols, expr, modules="numpy", docstring_limit=0)(*values)
    return np.broadcast_to(result, (len(X),))


def difference(expected, actual):
    finite = np.isfinite(expected)
    assert np.array_equal(finite, np.isfinite(actual))
    return float(np.max(np.abs(actual[finite] - expected[finite]) / (1 + np.abs(expected[finite]))))


def audit(model, Xt, reference):
    before = model.predict(Xt)
    assert model.formulas() == reference["features"]
    assert np.sum(~np.isfinite(before)) == reference["undefined"]
    start = process_time()
    expr = model.sympy_equation()
    raw_cpu = process_time() - start
    start = process_time()
    short = model.sympy_equation(simplify=True)
    short_cpu = process_time() - start
    verify(expr, short)
    assert model.sympy_equation(simplify=True) == short
    assert np.array_equal(before, model.predict(Xt), equal_nan=True)
    raw_values, short_values = evaluate(expr, Xt), evaluate(short, Xt)
    return dict(
        raw=nodes(expr),
        short=nodes(short),
        raw_cpu=raw_cpu,
        short_cpu=short_cpu,
        raw_error=difference(before, raw_values),
        short_error=difference(before, short_values),
        change=difference(raw_values, short_values),
    )


def refit(task):
    study, item = task
    out = OUT / f"{study}_{item.replace(':', '_')}.json"
    if out.exists():
        return "cached " + out.name
    X, y, Xt, _, kwargs, _ = data(study, item)
    result = dict(study=study, item=item)
    for name, method in (("default", None), ("backward", "backward")):
        model = BeamFeatRegressor(**kwargs, equation_selection=method).fit(X, y)
        try:
            result[name] = audit(model, Xt, REFERENCE[task][name])
        except Exception as exc:
            raise RuntimeError(f"Failed on {task}, {name}") from exc
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False))
    tmp.replace(out)
    return "ok " + out.name


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", nargs="+", choices=STUDIES)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with gzip.open(HERE.parent / "backward_elimination/paired.jsonl.gz", "rt") as f:
        REFERENCE.update({(r["study"], r["item"]): r for r in map(json.loads, f)})
    jobs = [job for study in args.study for job in tasks(study)]
    with get_context("fork").Pool(args.workers) as pool:
        for status in pool.imap_unordered(refit, jobs):
            print(status, flush=True)
