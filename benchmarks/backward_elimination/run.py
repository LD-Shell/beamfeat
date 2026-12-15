"""Paired backward elimination and default fits on the reference benchmark splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import warnings
from collections import Counter
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import sympy as sp
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

from beamfeat import BeamFeatRegressor
from beamfeat._rendering import _linear_terms

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "additional_experiments"))
sys.path.insert(0, str(HERE.parent / "release_comparison"))
import bench  # noqa: E402
import harness  # noqa: E402
from independent import bench as independent  # noqa: E402

OUT = HERE / "raw"
STUDIES = ("wide", "independent", "highdim", "suite", "designs", "stress", "junk", "feynman")
WIDE = {}
INDEPENDENT = {}


def load_wide():
    directory = Path(os.environ.get("HIGHDIM_DATA", bench.DATA))
    for line in (bench.DATA / "CHECKSUMS.md5").read_text().splitlines():
        digest, filename = line.split()
        source = directory / Path(filename).name
        with source.open("rb") as f:
            h = hashlib.md5(usedforsecurity=False)
            for block in iter(lambda: f.read(1024**2), b""):
                h.update(block)
        if h.hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {source.name}")
    bench.DATA = directory
    if os.environ.get("FULL_N") == "1":
        raise ValueError("Unset FULL_N to reproduce the reference row caps")
    WIDE.update(bench.get_datasets("highdim"))
    assert len(WIDE) == 9


def equation(model):
    if not model.features_:
        return str(float(model.intercept_)), 1
    weights, offset = _linear_terms(model.coef_, model.intercept_, model.scaler_, None)
    features = model.to_sympy()
    expr = sp.Float(offset, 17)
    for i, coefficient in weights:
        expr += sp.Float(coefficient, 17) * features[i]
    return str(expr), sum(1 for _ in sp.preorder_traversal(expr))


def data(study, item):
    if study in ("wide", "independent"):
        name, seed = item.split(":")
        X, y, tokens = (WIDE if study == "wide" else INDEPENDENT)[name]
        X, Xt, y, yt = train_test_split(X, y, test_size=0.25, random_state=int(seed))

        def measure(model):
            return {"columns_recovered": independent.recovered(model.formulas(), tokens)}

        return X, y, Xt, yt, {"random_state": 0}, measure if study == "independent" else None
    X, y, Xt, yt, kind, kwargs, measure = harness.load_item(study, item)
    assert kind == "regression"
    return X, y, Xt, yt, kwargs, measure


def fit_pair(task):
    study, item = task
    out = OUT / f"{study}_{item.replace(':', '_')}.json"
    if out.exists():
        return "cached " + out.name
    X, y, Xt, yt, kwargs, measure = data(study, item)
    results = {}
    predictions = {}
    sequence = ["default", "backward"]
    if int(item.split(":")[-1]) % 2:
        sequence.reverse()
    for name in sequence:
        method = "backward" if name == "backward" else None
        model = BeamFeatRegressor(**kwargs, equation_selection=method)
        with warnings.catch_warnings(record=True) as notices:
            warnings.simplefilter("always")
            start, cpu = perf_counter(), process_time()
            model.fit(X, y)
            elapsed, cpu = perf_counter() - start, process_time() - cpu
            predictions[name] = model.predict(Xt)
        metrics = {} if measure is None else measure(model)
        for key in ("score", "printed"):
            metrics.pop(key, None)
        formula, nodes = equation(model)
        validation = model.equation_validation_
        result = dict(
            formula=formula,
            nodes=nodes,
            terms=len(model.features_),
            features=model.formulas(),
            screen=int(model.selection_result_.n_selected),
            scope=model.fdr_scope_,
            validation_rows=len(model.validation_indices_),
            choice=None if validation is None else validation["choice"],
            fit_cpu=cpu,
            fit_seconds=elapsed,
            warnings=dict(Counter(w.category.__name__ for w in notices)),
            **metrics,
        )
        assert all(not row["kept"] or row["screened"] for row in model.selection_report_)
        if result["terms"] < result["screen"]:
            assert result["scope"] != "printed equation"
        results[name] = result
    common = np.isfinite(predictions["default"]) & np.isfinite(predictions["backward"])
    if common.sum() < 2:
        raise ValueError(f"Insufficient common test coverage for {task}")
    for name, pred in predictions.items():
        good = np.isfinite(pred)
        results[name].update(
            undefined=int((~good).sum()),
            r2_common=float(r2_score(yt[common], pred[common])),
            r2=float(r2_score(yt, pred)) if good.all() else None,
            r2_fallback=float(r2_score(yt, np.where(good, pred, np.mean(y)))),
            mse_common=float(np.mean((yt[common] - pred[common]) ** 2)),
        )
    record = dict(
        study=study,
        item=item,
        train=len(y),
        test=len(yt),
        p=X.shape[1],
        common=int(common.sum()),
        variance=float(np.var(yt[common])),
        **results,
    )
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, allow_nan=False, default=lambda v: v.item()))
    tmp.replace(out)
    return "ok " + out.name


def tasks(study):
    if study == "independent":
        for key, values in independent.get_datasets("all").items():
            INDEPENDENT[key.partition(":")[0]] = values
        return [(study, f"{name}:{seed}") for name in INDEPENDENT for seed in range(5)]
    if study == "wide":
        load_wide()
        # Largest jobs first. Workers share the read-only arrays on Linux.
        names = sorted(WIDE, key=lambda k: -WIDE[k][0].size)
        return [(study, f"{name}:{seed}") for name in names for seed in range(5)]
    return [(s, i) for s, i in harness.items_of(study) if not i.startswith("breast_cancer:")]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", nargs="+", choices=STUDIES)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    jobs = [job for s in args.study for job in tasks(s)]
    with get_context("fork").Pool(args.workers) as pool:
        for status in pool.imap_unordered(fit_pair, jobs):
            print(status, flush=True)
