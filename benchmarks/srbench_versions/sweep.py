"""Training-fold fits for the SRBench version comparison. Use one import path per version."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import resource
import sys
import warnings
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import sympy as sp
from sklearn.base import clone
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, train_test_split

import beamfeat
from beamfeat.search import DEFAULT_FITTED

sys.path.insert(0, str(Path(os.environ["SRBENCH"]) / "experiment"))
from methods.beamfeat import regressor as wrapper  # noqa: E402
from read_file import read_file  # noqa: E402
from seeds import SEEDS  # noqa: E402

HERE = Path(__file__).resolve().parent
VERSION = {"0.9.0": "090", "0.9.1.dev0": "091"}[beamfeat.__version__]
ROOT = Path(os.environ.get("RUNS", HERE / "runs")) / VERSION
SPLITS = SEEDS[10:15]
COMMON = [{k: v[0] for k, v in entry.items()} for entry in wrapper.hyper_params] + [{}]
EXTRA = [
    {"max_depth": d, **options}
    for options in [
        {"preset": "compact"},
        {"preset": "minimal"},
        {"fitted_ops": DEFAULT_FITTED + ("sin_scaled", "cos_scaled")},
    ]
    for d in (2, 3)
]
GRID = COMMON + (EXTRA if VERSION == "091" else [])
DATA, PARTS = {}, {}


def digest(values):
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()[:24]


def dump(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, allow_nan=False, sort_keys=True))
    tmp.replace(path)


def read_panel():
    assert len(COMMON) == 6 and COMMON[-1] == {}
    assert not any(wrapper.eval_kwargs.values())
    logging.getLogger("beamfeat").setLevel(logging.ERROR)
    sources = {}
    for path in sorted(Path(os.environ["PANEL"]).glob("*/*.tsv.gz")):
        name = path.parent.name
        with redirect_stdout(StringIO()):
            X, y, names = read_file(str(path), use_dataframe=False)
        DATA[name] = X, y, names
        sources[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        for seed in SPLITS:
            train, test = train_test_split(np.arange(len(y)), random_state=seed, test_size=0.25)
            kfold = KFold(n_splits=min(3, len(train) // 2))
            folds = [(train[a], train[b]) for a, b in kfold.split(train)]
            assert len(test) >= 2 and all(len(b) >= 2 for _, b in folds)
            PARTS[name, seed] = [*folds, (train, test)]
    assert len(DATA) == 25 and len(PARTS) == 125
    return sources


def aliases(X):
    """Only reuse an automatic category fit if it reduces to the same parameters on these rows."""
    has_categories = bool(wrapper.category_columns(X))
    result = []
    for config in GRID:
        if not has_categories and config.get("categorical_columns") == "auto":
            config = {k: v for k, v in config.items() if k != "categorical_columns"}
        result.append(GRID.index(config))
    return result


def path_for(task):
    name, seed, fold, index = task
    folder = "cv" if fold >= 0 else "test"
    return ROOT / folder / f"{name}_{seed}_{fold}_{index}.json"


def plan():
    sources = read_panel()
    partitions = []
    tasks = []
    for (name, seed), parts in PARTS.items():
        X, y, names = DATA[name]
        tr, te = parts[-1]
        folds = []
        for f, (train, valid) in enumerate(parts[:-1]):
            alias = aliases(X[train])
            tasks.extend((name, seed, f, i) for i in sorted(set(alias)))
            folds.append(dict(train=digest(train), valid=digest(valid), alias=alias))
        partitions.append(
            dict(
                dataset=name,
                seed=seed,
                n=len(tr),
                test_n=len(te),
                p=len(names),
                train=digest(tr),
                test=digest(te),
                folds=folds,
            )
        )
    metadata = dict(version=beamfeat.__version__, grid=GRID, hashes=sources, partitions=partitions)
    path = ROOT / "plan.json"
    if path.exists():
        assert json.loads(path.read_text()) == json.loads(json.dumps(metadata))
    else:
        dump(path, metadata)
    rng = np.random.default_rng(13267)
    rng.shuffle(tasks)
    # Start with large tables. Scheduling has no role in selection.
    return sorted(tasks, key=lambda t: -DATA[t[0]][0].size)


def equation(est):
    """Reproduce the wrapper's unrounded equation before renaming the symbols."""
    offset = float(est.intercept_)
    if est.model_ is None:
        return sp.Float(offset, 17)
    scale = np.where(est.scaler_.scale_ == 0, 1.0, est.scaler_.scale_)
    weights = np.asarray(est.coef_, dtype=float).ravel() / scale
    expr = sp.Float(offset - float(np.sum(weights * est.scaler_.mean_)), 17)
    for weight, feature in zip(weights, est.to_sympy(), strict=True):
        if weight != 0:
            expr += sp.Float(float(weight), 17) * feature
    return expr


def nodes(expr):
    return sum(1 for _ in sp.preorder_traversal(expr))


def measure(task, *, estimator_seed=None, audit=None):
    name, seed, fold, index = task
    X, y, columns = DATA[name]
    train, valid = PARTS[name, seed][fold]
    A, b, B, c = X[train], y[train], X[valid], y[valid]
    state = seed if estimator_seed is None else estimator_seed
    est = clone(wrapper.est).set_params(**GRID[index], random_state=state)
    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter("always")
        cpu, wall = process_time(), perf_counter()
        est.fit(A, b)
        fit, elapsed = process_time() - cpu, perf_counter() - wall
        cpu = process_time()
        raw = beamfeat.BeamFeatRegressor.predict(est, B)
        pred = np.where(np.isfinite(raw), raw, est.y_mean_)
        r2 = float(r2_score(c, pred))
        score = process_time() - cpu
        cpu = process_time()
        expr = equation(est)
        size = nodes(expr)
        export = process_time() - cpu
        if not np.isfinite(r2):
            raise ValueError(f"Non-finite score on {task}")
        row = dict(
            dataset=name,
            seed=seed,
            fold=fold,
            index=index,
            r2=r2,
            nodes=size,
            terms=len(est.features_),
            undefined=int((~np.isfinite(raw)).sum()),
            fit=fit,
            wall=elapsed,
            score=score,
            export=export,
            prediction=digest(pred),
            warnings=dict(Counter(w.category.__name__ for w in notes)),
        )
        if fold == -1:
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
            times = []
            for _ in range(5):
                start = process_time()
                check = est.predict(B)
                times.append(process_time() - start)
                np.testing.assert_array_equal(pred, check)
            rename = {s: sp.Symbol(s.name) for s in expr.free_symbols}
            assert str(expr.xreplace(rename)) == wrapper.model(est)
            row.update(
                peak_mib=peak,
                predict=float(np.median(times)),
                formula=str(expr),
                columns=list(map(str, columns)),
                rmse=float(np.sqrt(np.mean((c - pred) ** 2))),
                mae=float(np.mean(np.abs(c - pred))),
                test_sd=float(np.std(c)),
                controlled=None if est.fdr_controlled_ is None else bool(est.fdr_controlled_),
                scope=est.fdr_scope_,
                selected=est.formulas(),
            )
            if VERSION == "091":
                row.update(
                    native=nodes(est.sympy_equation()), factored=nodes(est.sympy_equation(simplify=True))
                )
            if audit is not None:
                row.update(audit(est))
    dump(path_for(task), row)
    return task, fit


def run(tasks, workers, *, per_child=60):
    pending = [t for t in tasks if not path_for(t).exists()]
    print(VERSION, len(pending), "of", len(tasks), "fits pending", flush=True)
    if not pending:
        return
    with get_context("fork").Pool(workers, maxtasksperchild=per_child) as pool:
        for i, (task, cpu) in enumerate(pool.imap_unordered(measure, pending), 1):
            if i <= 5 or i % 20 == 0:
                print(i, "of", len(pending), task, round(cpu, 3), flush=True)
    print("Finished", VERSION, len(tasks), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    (ROOT / "cv").mkdir(parents=True, exist_ok=True)
    run(plan(), args.workers)
