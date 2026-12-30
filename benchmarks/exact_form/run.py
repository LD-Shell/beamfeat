"""exact_form, each of its two steps, and input_test="equation", against exact_form=False.

    python run.py laws 860,4426 0.0,0.1 --only strogatz   # SRBench's ground-truth problems
    python run.py junk 1,2,3 0.01,0.1,1.0                 # the same laws with three junk inputs
    python run.py real 0,1,2                              # PMLB regression tables, at most 7 inputs
    python run.py null 0-599                              # false discoveries on simulated data

Each study writes results/<study>_<part>.csv (--part, default "new"). Every setting
of a split shares one beam search, which none of these options changes, so a split
costs little more than one fit. "default" is the default without exact_form; "whole" and "round" are exact_form with
only one of its steps, and "tested" is the input test with the rounding alone; the
other step is replaced here by one that does nothing. The data, splits, noise and symbolic rule
of `laws` are ../srbench_2021_gt/'s; run its fetch_data.py first. `real` reads PMLB's
<name>.tsv.gz files from $PMLB_CACHE.
"""
import argparse
import importlib.util
import json
import logging
import os
import re
import sys
import time
import warnings
from multiprocessing import get_context
from pathlib import Path

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sympy as sp  # noqa: E402
from sklearn.metrics import r2_score  # noqa: E402

import beamfeat._base as base  # noqa: E402
import beamfeat.estimators as estimators  # noqa: E402
from beamfeat import BeamFeatRegressor  # noqa: E402

HERE = Path(__file__).resolve().parent
GT = HERE.parent / "srbench_2021_gt"
EXACT, TESTED = {"exact_form": True}, {"input_test": "equation"}
SETTINGS = {
    "default": {"exact_form": False}, "round": EXACT, "whole": EXACT, "exact": EXACT,
    "tested": {**EXACT, **TESTED}, "exact_tested": {**EXACT, **TESTED},
    "exact_tested_alpha": {**EXACT, **TESTED, "parsimony_alpha": 0.05},
}
STEPS = {"round": (False, True), "tested": (False, True), "whole": (True, False)}  # else both steps
_whole, _round = base.whole_equation, estimators.round_constants
STUDIES = {
    "laws": ("default", "round", "whole", "exact"),
    "junk": ("default", "exact", "tested", "exact_tested", "exact_tested_alpha"),
    "real": ("default", "exact", "tested", "exact_tested", "exact_tested_alpha"),
    "null": ("default", "whole", "exact_tested"),
}


def load(name):
    spec = importlib.util.spec_from_file_location(name, GT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


sr, analysis = load("run_srbench"), load("analyze_srbench")
LAWS = {d: m["true_model"] for d, m in json.loads((GT / "gt2021_true_models.json").read_text()).items()}

_search, _shared = base.BeamSearch.run, {}


def _run_once(self, data, target, **kwargs):
    if "result" not in _shared:
        _shared["result"] = _search(self, data, target, **kwargs)
    return _shared["result"]


base.BeamSearch.run = _run_once


def fits(study, X, y, seed, **common):
    """Each setting's fitted model and CPU seconds; the first carries the shared search."""
    _shared.clear()
    for name in STUDIES[study]:
        whole, rounding = STEPS.get(name, (True, True))
        base.whole_equation = _whole if whole else lambda *args: []
        estimators.round_constants = _round if rounding else lambda *args: None
        start = time.process_time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = BeamFeatRegressor(random_state=seed, **SETTINGS[name], **common).fit(X, y)
        yield name, model, time.process_time() - start


def predict(model, X, fill):
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        values = model.predict(X)
    return np.where(np.isfinite(values), values, fill)


def rounded(expression):
    """SRBench's rounding of a model: floats to three decimals."""
    return expression.xreplace({
        f: sp.Float(round(float(f), 3)) if abs(round(float(f), 3) - round(float(f))) > 0 else sp.Integer(round(float(f)))
        for f in expression.atoms(sp.Float)
    })


def exact(law, model, columns, rows):
    """SRBench's symbolic rule. Models that do not follow the law on ``rows`` skip the slow check.

    The rule rounds constants again after subtracting or dividing by the law, so an offset that is small
    beside the law's factor vanishes. The shortcut therefore asks only for a squared correlation above 0.99.
    """
    symbols = [sp.Symbol(c) for c in columns]
    names = {str(s): s for s in symbols}
    model = sp.sympify(model, locals=names) if isinstance(model, str) else model
    true = sp.sympify(LAWS[law], locals=names)
    points, near = rows[:400].T, False

    def values(expression):
        with np.errstate(all="ignore"):
            got = sp.lambdify(symbols, expression, "numpy")(*points)
        return np.broadcast_to(np.asarray(got, float), (points.shape[1],))

    for form in (model, rounded(model)):
        try:
            p, t = values(form), values(true)
        except Exception:  # noqa: BLE001
            continue
        if np.isfinite(p).all() and np.ptp(p) > 0:
            near |= bool(np.corrcoef(p, t)[0, 1] ** 2 > 0.99)
    if not near:
        return False
    text = re.sub(r"\bpi\b", "3.1415926535", str(model))
    return bool(analysis._sym_check_one(text, LAWS[law], 1.0, columns)[0])


def add_junk(X, seed, n_junk=3):
    """X beside n_junk columns, each an independent permutation of one of its own."""
    rng = np.random.default_rng([99, seed])
    picked = rng.integers(0, X.shape[1], n_junk)
    return np.column_stack([X, *(rng.permutation(X[:, j]) for j in picked)])


def inputs_of(model):
    return {int(c[1:]) for node in model.features_ for c in node.columns()}


def one_law(law, seed, noise):
    X, y, columns = sr.load_dataset("2021_gt", law)
    a, b, q, e = sr.make_split("2021_gt", X, y, seed, noise)
    for name, model, cpu in fits("laws", a, b, seed, max_depth=3, fitted_ops=sr.TRIG_OPS):
        r2 = r2_score(e, predict(model, q, b.mean()))
        export = str(sr.rename_symbols(model.sympy_equation(simplify=True), columns))
        yield {"law": law, "seed": seed, "noise": noise, "setting": name, "r2": r2, "cpu": cpu,
               "used": getattr(model, "whole_equation_used_", False),
               "exact": r2 > 0.5 and exact(law, export, columns, q), "model": export[:200]}


def one_junk(law, seed, noise):
    X, y, columns = sr.load_dataset("2021_gt", law)
    rng = np.random.default_rng([3, seed])
    order = rng.permutation(len(y))[:4000]
    X, y = add_junk(X[order], seed), y[order]
    n = min(1000, round(0.75 * len(y)))
    b = y[:n] + noise * np.sqrt(np.mean(y[:n] ** 2)) * rng.standard_normal(n)
    q, e, real = X[n:], y[n:], len(columns)
    truth = {columns.index(s.name) for s in
             sp.sympify(LAWS[law], locals={c: sp.Symbol(c) for c in columns}).free_symbols}
    names = [f"x{i}" for i in range(X.shape[1])]
    for name, model, cpu in fits("junk", X[:n], b, seed, max_depth=3, fitted_ops=sr.TRIG_OPS):
        used, r2 = inputs_of(model), r2_score(e, predict(model, q, b.mean()))
        clean = max(used, default=0) < real
        found = False
        if clean and r2 > 0.5:
            found = exact(law, sr.rename_symbols(model.sympy_equation(simplify=False), columns + names[real:]),
                          columns, q[:, :real])
        yield {"law": law, "seed": seed, "noise": noise, "setting": name, "r2": r2, "cpu": cpu,
               "junk": not clean, "found": len(used & truth) / len(truth), "exact": found, "inputs": len(used),
               "model": str(model.sympy_equation(simplify=False)) if clean else ""}


def one_real(dataset, seed):
    data = pd.read_csv(Path(os.environ["PMLB_CACHE"]) / f"{dataset}.tsv.gz", sep="\t")
    y = data.pop("target").to_numpy(float)
    order, cut = np.random.default_rng(1000 + seed).permutation(len(y)), round(0.75 * len(y))
    a, q = order[:cut], order[cut:]
    for junk in (0, 3):
        X = data.to_numpy(float)
        real = X.shape[1]
        X = add_junk(X, seed) if junk else X
        for name, model, cpu in fits("real", X[a], y[a], seed):
            yield {"dataset": dataset, "seed": seed, "junk_columns": junk, "setting": name, "n": len(y),
                   "r2": r2_score(y[q], predict(model, X[q], y[a].mean())), "cpu": cpu,
                   "junk": max(inputs_of(model), default=0) >= real, "terms": len(model.features_), "splits": "new",
                   "used": getattr(model, "whole_equation_used_", False)}


NULLS = {
    "none": (lambda x, g, n: g.standard_normal(n), set()),
    "linear": (lambda x, g, n: x + g.standard_normal(n), {"x0"}),
    "skewed": (lambda x, g, n: x + (0.3 + x) * (g.exponential(1, n) - 1), {"x0"}),
    "curved": (lambda x, g, n: 3 * x - x * x + 0.7 * g.standard_normal(n), {"x0", "(x0)^2"}),
}


def one_null(design, seed, n=300):
    rng = np.random.default_rng([7, seed, list(NULLS).index(design)])
    X = rng.uniform(0, 3, (n, 2))
    law, truth = NULLS[design]
    y = law(X[:, 0], rng, n)
    for name, model, _ in fits("null", X, y, seed, max_depth=1):
        report = model.selection_report_ or []
        searched = len(model.search_result_.nodes)
        ours, whole = report[:searched], report[searched:]
        # A searched term is false when it reads only x1, and on pure noise whatever it
        # reads. A whole-equation term is false when its equation holds every true term
        # and it is not one of them; in an equation that misses one it is not judged.
        complete = truth <= {row["formula"] for row in whole}
        false = sum(row["screened"] and (not truth or "x0" not in row["formula"]) for row in ours)
        false_whole = sum(row["screened"] and complete and row["formula"] not in truth for row in whole)
        yield {"design": design, "seed": seed, "setting": name, "false": false, "false_whole": false_whole,
               "certified": sum(row["screened"] for row in report), "junk": 1 in inputs_of(model),
               "used": getattr(model, "whole_equation_used_", False)}


def real_tables():
    names = []
    for path in sorted(Path(os.environ["PMLB_CACHE"]).glob("*.tsv.gz")):
        if path.name.startswith(("feynman", "strogatz")):
            continue
        data = pd.read_csv(path, sep="\t", nrows=5000)
        if "target" in data and data.shape[1] <= 8 and data["target"].nunique() > 10 and len(data) >= 40:
            names.append(path.name[:-7])
    return names


def run(task):
    logging.disable(logging.CRITICAL)
    warnings.filterwarnings("ignore")
    return list({"laws": one_law, "junk": one_junk, "real": one_real, "null": one_null}[task[0]](*task[1:]))


def numbers(text, kind):
    if "-" in text:
        low, high = map(int, text.split("-"))
        return list(range(low, high + 1))
    return [kind(v) for v in text.split(",")]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study", choices=STUDIES)
    parser.add_argument("seeds")
    parser.add_argument("noises", nargs="?", default="0.0")
    parser.add_argument("--only", default="", help="names that start with one of these, comma separated")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--part", default="new")
    parser.add_argument("--settings", default="", help="comma separated, instead of the study's; the first is timed with the search")
    parser.add_argument("--replayed", action="store_true", help="only the splits whose rows in laws.csv.gz are not fits")
    args = parser.parse_args()
    if args.settings:
        STUDIES[args.study] = tuple(args.settings.split(","))
    seeds = numbers(args.seeds, int)
    if args.study in ("laws", "junk"):
        tasks = [(args.study, d, s, v) for d in sorted(LAWS) for s in seeds for v in numbers(args.noises, float)]
    else:
        tasks = [(args.study, d, s) for d in (real_tables() if args.study == "real" else NULLS) for s in seeds]
    tasks = [t for t in tasks if t[1].startswith(tuple(args.only.split(",")))]
    if args.replayed:
        stored = pd.read_csv(HERE / "results" / "laws.csv.gz").query("source == 'replayed'")
        tasks = sorted({("laws", *row) for row in stored[["law", "seed", "noise"]].itertuples(index=False)} & set(tasks))
    with get_context("fork").Pool(args.workers, maxtasksperchild=20) as pool:
        rows = [row for part in pool.imap_unordered(run, tasks) for row in part]
    table = pd.DataFrame(rows)
    table = table.sort_values([c for c in table.columns[:4] if c != "setting"], kind="stable")
    (HERE / "results").mkdir(exist_ok=True)
    table.to_csv(HERE / "results" / f"{args.study}_{args.part}.csv", index=False, float_format="%.6g")
    print(len(tasks), "splits")
