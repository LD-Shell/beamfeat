"""Run every fixed setting on the 395 previously examined splits."""

from __future__ import annotations

import argparse
import resource
import warnings
from collections import Counter
from multiprocessing import get_context
from time import perf_counter, process_time

import numpy as np
from settings import SETTINGS, params
from sklearn.base import clone

import run_refits as harness  # isort: skip

sweep = harness.sweep
ROOT = sweep.ROOT / "single_fit"


def fit(X, y, state, config):
    model = clone(sweep.wrapper.est).set_params(**config, random_state=state)
    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter("always")
        cpu, wall = process_time(), perf_counter()
        model.fit(X, y)
        seconds, elapsed = process_time() - cpu, perf_counter() - wall
        cpu = process_time()
        expr = sweep.equation(model)
        size = sweep.nodes(expr)
        export = process_time() - cpu
    assert all(not row["kept"] or row["screened"] for row in model.selection_report_)
    return model, dict(
        fit=seconds,
        wall=elapsed,
        export=export,
        nodes=size,
        terms=len(model.features_),
        formula=str(expr),
        screened=int(model.selection_result_.n_selected),
        fit_warnings=dict(Counter(w.category.__name__ for w in notes)),
    )


def target(job):
    study, key, rep, _, label = job
    return ROOT / study / f"{key}_{rep}_{label}.json"


def run(job):
    study, key, rep, state, label = job
    X, y, _ = sweep.DATA[key]
    tr, te = sweep.PARTS[key, rep][-1]
    assert not np.intersect1d(tr, te).size
    model, data = fit(X[tr], y[tr], state, params(label))
    data.update(harness.evaluate(study, key, model, X[te], y[te]))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    sweep.dump(
        target(job),
        dict(study=study, dataset=key, seed=rep, state=state, method=label, peak_mib=peak, **data),
    )
    return key, rep, label, round(data["fit"], 3)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("studies", nargs="+", choices=harness.STUDIES)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    jobs = []
    for study in sorted(set(args.studies), key=lambda s: (s != "srbench", s)):
        (ROOT / study).mkdir(parents=True, exist_ok=True)
        for _, key, rep, state, _ in harness.prepare(study):
            jobs.extend((study, key, rep, state, label) for label in SETTINGS)
    pending = [j for j in jobs if not target(j).exists()]
    np.random.default_rng(842711).shuffle(pending)
    pending.sort(key=lambda j: -sweep.DATA[j[1]][0].size)
    print(len(pending), "of", len(jobs), "pending", flush=True)
    with get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
        for i, result in enumerate(pool.imap_unordered(run, pending), 1):
            print(i, "of", len(pending), *result, flush=True)


if __name__ == "__main__":
    main()
