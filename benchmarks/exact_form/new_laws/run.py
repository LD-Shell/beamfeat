"""exact_form against exact_form=False on laws that played no part in choosing its lists. See PLAN.md.

    python run.py laws --out default
    python run.py laws --rows 200 --seeds 0,1,2 --out 200
    python run.py laws --search srbench --seeds 0,1,2 --out srbench
    python run.py tables --out tables        # PMLB tables, <name>.tsv.gz in $PMLB_CACHE

"default" is the package's default search with exact_form=False; "whole" and "round" are one
step of exact_form without the other, and "exact" is both. A split's settings share one search.
"""
import argparse
import json
import logging
import os
import signal
import sys
import time
import warnings
import zlib
from multiprocessing import get_context
from pathlib import Path

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sympy as sp  # noqa: E402
from laws import parse, sample  # noqa: E402
from sklearn.metrics import r2_score  # noqa: E402

import beamfeat._base as base  # noqa: E402
import beamfeat.estimators as estimators  # noqa: E402
from beamfeat import BeamFeatRegressor  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "srbench_2021_gt"))
LAWS = json.loads((HERE / "laws.json").read_text())
STEPS = {"default": (False, False), "whole": (True, False), "round": (False, True), "exact": (True, True)}
_whole, _round = base.whole_equation, estimators.round_constants
_search, _shared = base.BeamSearch.run, {}


def _run_once(self, data, target, **kwargs):
    if "result" not in _shared:
        start = time.process_time()
        _shared["result"] = _search(self, data, target, **kwargs)
        _shared["seconds"] = time.process_time() - start
    return _shared["result"]


base.BeamSearch.run = _run_once


def fits(X, y, seed, settings, **common):
    """Each setting's model and its CPU seconds, the shared search counted in every one."""
    _shared.clear()
    for k, name in enumerate(settings):
        whole, rounding = STEPS[name]
        base.whole_equation = _whole if whole else lambda *args: []
        estimators.round_constants = _round if rounding else lambda *args: None
        start = time.process_time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = BeamFeatRegressor(random_state=seed, exact_form=name != "default", **common).fit(X, y)
        yield name, model, time.process_time() - start + (_shared["seconds"] if k else 0.0)


def size(y):
    """The root mean square, which the plain formula loses where a square leaves float64's range."""
    plain = np.sqrt(np.mean(y**2))
    if np.isfinite(plain) and plain > 0:
        return plain
    peak = np.abs(y).max()
    return peak * np.sqrt(np.mean((y / peak) ** 2)) if peak else 0.0


def r2(truth, guess):
    """The test R^2; of both over the largest target where its squares leave float64's range."""
    if not np.isfinite(np.sum(truth**2)):
        truth, guess = truth / np.abs(truth).max(), guess / np.abs(truth).max()
    return r2_score(truth, guess)


def predict(model, X, fill):
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        values = model.predict(X)
    return np.where(np.isfinite(values), values, fill)


def rounded(expression):
    """Constants to three decimals, or three significant digits below 1."""
    expression = expression.xreplace({c: sp.Float(c) for c in expression.atoms(sp.NumberSymbol, sp.Rational)
                                      if not c.is_Integer}).evalf()

    def short(f):
        value = float(f)
        value = round(value, 3 if abs(value) >= 1 or value == 0 else 2 - int(np.floor(np.log10(abs(value)))))
        return sp.Integer(int(value)) if value == int(value) else sp.Float(value)
    return expression.xreplace({f: short(f) for f in expression.atoms(sp.Float)})


def values(expression, points):
    symbols = [sp.Symbol(f"x{i}") for i in range(points.shape[1])]
    with np.errstate(all="ignore"):
        got = np.asarray(sp.lambdify(symbols, expression, "numpy")(*points.T))
    got = np.where(np.abs(got.imag) < 1e-12, got.real, np.nan) if np.iscomplexobj(got) else got
    return np.broadcast_to(got.astype(float), (len(points),))


def _timeout(*_):
    raise TimeoutError


def exact(law, model, points):
    """The model is the law, up to a constant or a factor, once both have their constants rounded alike.

    A model whose values do not vary is never the law, and a factor is read from at least 5% of the points.
    """
    signal.signal(signal.SIGALRM, _timeout)
    signal.alarm(30)
    try:
        model = model.xreplace({s: sp.Symbol(s.name) for s in model.free_symbols})
        true = parse(law)
        targets = [values(e, points) for e in (rounded(true), rounded(sp.expand(true)))]
        for form in (rounded(model), rounded(sp.expand(model))):
            p = values(form, points)
            for t in targets:
                ok = np.isfinite(p) & np.isfinite(t)
                if ok.mean() < 0.95 or np.ptp(p[ok]) == 0:
                    continue
                sizes = np.abs(p[ok]).max(), np.abs(t[ok]).max()
                a, b = p[ok] / sizes[0], t[ok] / sizes[1]  # at most 1, so that no square overflows
                keep = np.abs(b) > 1e-9
                ratio = a[keep] / b[keep]
                if np.std(a * (sizes[0] / sizes[1]) - b) < 1e-7 * np.std(b) or (
                    keep.mean() >= 0.05 and np.std(ratio) < 1e-7 * abs(np.mean(ratio))
                ):
                    return True
        return False
    except TimeoutError:
        return None
    finally:
        signal.alarm(0)


def terms(model):
    """The printed terms as sympy expressions, without their coefficients."""
    return [node.to_sympy() for node in model.features_]


def right_terms(model, X, y):
    """The noise-free law is a combination of the printed terms and a constant, every term needed."""
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        columns = [values(sp.sympify(t).xreplace({x: sp.Symbol(x.name) for x in sp.sympify(t).free_symbols}), X)
                   for t in terms(model)]
    if not columns:
        return False
    F = np.column_stack(columns)
    ok = np.isfinite(F).all(axis=1)
    if ok.mean() < 0.95:
        return False
    F, y = F[ok], y[ok]
    if not np.isfinite(np.sum(y**2)):
        y = y / np.abs(y).max()
    if not np.isfinite(np.sum(F**2)):
        F = F / np.maximum(np.abs(F).max(axis=0), np.finfo(float).tiny)
    scale = F.std(axis=0)
    if np.any(scale == 0):
        return False
    Z = np.column_stack([(F - F.mean(axis=0)) / scale, np.ones(len(F))])
    w = np.linalg.lstsq(Z, y, rcond=None)[0]
    return bool(np.std(y - Z @ w) < 1e-6 * np.std(y) and np.all(np.abs(w[:-1]) > 1e-5 * np.std(y)))


def one_law(name, seed, noise, rows, search):
    law = LAWS[name]
    X, y = sample(law["text"], law["ranges"], rows + 1000, [zlib.crc32(name.encode()), seed])
    rng = np.random.default_rng([zlib.crc32(name.encode()), seed, 1])
    a, b, q, e = X[:rows], y[:rows], X[rows:], y[rows:]
    b = b + noise * size(b) * rng.standard_normal(rows)
    common = {}
    if search == "srbench":
        from run_srbench import TRIG_OPS
        common = {"max_depth": 3, "fitted_ops": TRIG_OPS}
    record = {"law": name, "source": law["source"], "columns": X.shape[1], "seed": seed, "noise": noise,
              "rows": rows, "search": search}
    try:
        for setting, model, cpu in fits(a, b, seed, tuple(STEPS), **common):
            p = predict(model, q, b.mean())
            formula = model.sympy_equation(simplify=False)
            yield {**record, "setting": setting, "r2": r2(e, p), "cpu": cpu, "terms": len(model.features_),
                   "used": getattr(model, "whole_equation_used_", False), "exact": exact(law["text"], formula, q[:400]),
                   "right_terms": right_terms(model, q, e), "model": str(formula)[:300]}
    except Exception as error:  # noqa: BLE001
        yield {**record, "setting": "error", "model": f"{type(error).__name__}: {error}"[:300]}


def one_table(name, seed):
    data = pd.read_csv(Path(os.environ["PMLB_CACHE"]) / f"{name}.tsv.gz", sep="\t").dropna()
    y = data.pop("target").to_numpy(float)
    X = data.to_numpy(float)
    order = np.random.default_rng(1000 + seed).permutation(len(y))[:10000]
    cut = round(0.75 * len(order))
    a, q = order[:cut], order[cut:]
    for setting, model, cpu in fits(X[a], y[a], seed, ("default", "exact")):
        yield {"table": name, "seed": seed, "n": len(y), "columns": X.shape[1], "setting": setting, "cpu": cpu,
               "r2": r2_score(y[q], predict(model, X[q], y[a].mean())), "terms": len(model.features_),
               "used": getattr(model, "whole_equation_used_", False)}


def job(task):
    logging.disable(logging.WARNING)
    kind, *args = task
    return list({"laws": one_law, "tables": one_table}[kind](*args))


def wide_tables():
    names = []
    for path in sorted(Path(os.environ["PMLB_CACHE"]).glob("*.tsv.gz")):
        if path.name.startswith(("feynman", "strogatz")):
            continue
        data = pd.read_csv(path, sep="\t", nrows=5000)
        if "target" in data and data.shape[1] > 8 and data["target"].nunique() > 10 and len(data) >= 40:
            names.append(path.name[:-7])
    return names


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study", choices=("laws", "tables"))
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--noise", default="0,0.01,0.1")
    parser.add_argument("--rows", type=int, default=1000)
    parser.add_argument("--search", default="default", choices=("default", "srbench"))
    parser.add_argument("--only", help="names, comma separated")
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    if args.study == "laws":
        names = args.only.split(",") if args.only else list(LAWS)
        tasks = [("laws", n, s, float(z), args.rows, args.search)
                 for s in seeds for z in args.noise.split(",") for n in names]
    else:
        names = args.only.split(",") if args.only else wide_tables()
        tasks = [("tables", n, s) for s in seeds for n in names]
    path, rows, start = HERE / "results" / f"{args.out}.csv.gz", [], time.time()
    with get_context("fork").Pool(args.workers, maxtasksperchild=20) as pool:
        for got in pool.imap_unordered(job, tasks):
            rows += got
    pd.DataFrame(rows).to_csv(path, index=False)
    bad = [r for r in rows if r["setting"] == "error"]
    print(f"{args.out}: {len(tasks)} splits, {len(rows)} fits, {len(bad)} errors, {time.time() - start:.0f} s")
    for r in bad[:5]:
        print("  ", r["law"], r["seed"], r["noise"], r["model"][:160])
