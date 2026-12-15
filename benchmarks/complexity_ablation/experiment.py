"""Paired fits. Only the training partition and a random seed enter fit_arm."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import resource
import warnings
from collections import Counter
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import sympy as sp
from design import FAMILIES, NOISE, SIZES, data, jobs, key
from methods import ARMS, fit_arm

HERE = Path(__file__).resolve().parent


def digest(items):
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()[:24]


def shape(expr):
    """Match exact additive bases after removing a free intercept and scalar factors."""
    symbols = expr.free_symbols
    rest = expr.as_independent(*symbols, as_Add=True)[1]
    return rest.as_independent(*symbols, as_Add=False)[1]


def signature(expressions):
    return Counter(shape(e) for e in expressions)


def nodes(expr):
    return sum(1 for _ in sp.preorder_traversal(expr))


def outcomes(model, Xt, yt, mean, truth, proxies):
    pred = model.predict(Xt)
    valid = np.isfinite(pred)
    filled = np.where(valid, pred, mean)
    error = filled - yt
    mse = float(np.mean(error**2))
    raw, short = model.sympy_equation(), model.sympy_equation(simplify=True)
    assert nodes(short) <= nodes(raw)
    features = model.formulas()
    records = model.selection_report_ or []
    screen = [r["formula"] for r in records if r["screened"]]
    assert set(features) <= set(screen)
    if len(features) < len(screen):
        assert model.fdr_scope_ != "printed equation"
    truth_columns = {int(x.name[1:]) for expr in truth for x in expr.free_symbols}
    possible = truth_columns | proxies
    screen_inputs = [set(map(int, re.findall(r"\bx(\d+)\b", name))) for name in screen]
    used = {int(col[1:]) for f in model.features_ for col in f.columns()}
    rejected_nulls = sum(cols.isdisjoint(possible) for cols in screen_inputs)
    reference = sum(truth)
    exact = None
    literal = None
    if truth:
        expressions = model.to_sympy()
        exact = signature(expressions) == signature(truth) or (
            len(expressions) == 1 and shape(expressions[0]) == shape(reference)
        )
        # Compare exact expressions without display rounding or tolerance.
        literal = bool(sp.expand(raw - reference) == 0) if exact else False
    rows = model.partition
    reserved = model.validation_indices_
    assert len(np.unique(np.r_[rows.search, rows.selection, reserved])) == (
        len(rows.search) + len(rows.selection) + len(reserved)
    )
    validation = model.equation_validation_
    return dict(
        r2=1 - mse / np.var(yt),
        rmse=np.sqrt(mse),
        nrmse=np.sqrt(mse / np.var(yt)),
        mae=np.mean(abs(error)),
        undefined=int((~valid).sum()),
        prediction=digest(filled.tolist()),
        terms=len(features),
        features=features,
        nodes=nodes(raw),
        simplified=nodes(short),
        structure=exact,
        literal=literal,
        extra=bool(used - truth_columns),
        screen=digest(screen),
        rejected=len(screen),
        false=rejected_nulls,
        fdp=rejected_nulls / max(1, len(screen)),
        scope=model.fdr_scope_,
        search_rows=len(rows.search),
        screen_rows=len(rows.selection),
        reserved=len(reserved),
        allocation=digest([rows.search.tolist(), rows.selection.tolist()]),
        stop=model._forward_stop_,
        cap=model.cap,
        choice=None if validation is None else validation["choice"]["positions"],
    )


def run(job, profile_arm=None):
    out = HERE / ("profile" if profile_arm else "raw") / (key(job) + (profile_arm or "") + ".json")
    if out.exists():
        return "cached " + out.name
    X, y, Xt, yt, seed, truth, proxies = data(job)
    result = dict(**job, seed=seed, truth=str(sum(truth)), true_nodes=nodes(sum(truth)) if truth else None)
    cache = None if profile_arm else {}
    order = [profile_arm] if profile_arm else np.random.default_rng(seed).permutation(ARMS).tolist()
    for name in order:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            start, cpu = perf_counter(), process_time()
            model = fit_arm(name, X, y, seed, cache)
            cpu, wall = process_time() - cpu, perf_counter() - start
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
            record = outcomes(model, Xt, yt, y.mean(), truth, proxies)
        record["cpu"] = cpu + model.saved_cpu
        if profile_arm:
            record.update(peak_mib=peak, seconds=wall)
        result[name] = record
    if not profile_arm:
        for same in ("AEF", ("A", "NP", "XF"), ("B", "C", "D", "K", "SE", "PF"), "GJ", "HL"):
            assert len({result[m]["screen"] for m in same}) == 1
            assert len({result[m]["allocation"] for m in same}) == 1
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False, default=lambda v: v.item(), separators=(",", ":")))
    tmp.replace(out)
    return "ok " + out.name


def one(task):
    try:
        return run(*task)
    except Exception as exc:
        raise RuntimeError(f"Failure on {task}") from exc


def profile_cell(job):
    if job["stage"] == "control":
        return job["rep"] == 0
    index = FAMILIES[job["stage"]].index(job["family"]) + SIZES.index(job["n"])
    return job["split"] == job["rep"] == 0 and job["noise"] == NOISE[index % 3]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="+", choices=FAMILIES)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--profile", action="store_true", help="fresh process per arm, uncached")
    args = parser.parse_args()
    logging.getLogger("beamfeat").setLevel(logging.ERROR)
    (HERE / ("profile" if args.profile else "raw")).mkdir(exist_ok=True)
    tasks = [(job, None) for stage in args.stage for job in jobs(stage)]
    if args.profile:
        tasks = [(job, arm) for job, _ in tasks if profile_cell(job) for arm in ARMS]
    np.random.default_rng(5737).shuffle(tasks)
    tasks.sort(key=lambda task: -task[0]["p"] * task[0]["n"])
    with get_context("fork").Pool(args.workers, maxtasksperchild=1 if args.profile else 25) as pool:
        for status in pool.imap_unordered(one, tasks):
            print(status, flush=True)
