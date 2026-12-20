"""Refit the reference implementation in a separate Python process."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import warnings
from multiprocessing import get_context
from pathlib import Path
from time import process_time

import numpy as np
from design import HERE, null, synthetic, tasks

from beamfeat import BeamFeatRegressor
from beamfeat.search import DEFAULT_FITTED

sys.path.insert(0, str(HERE.parent / "composite_growth"))
from samples import load_real, real_split  # noqa: E402

ROOT = Path(os.environ.get("RUNS", HERE / "runs")) / "previous"
DATA = {}


def signature(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:24]


def path(job):
    return ROOT / ("_".join(map(str, job)) + ".json")


def run(job):
    panel, name, seed, setting = job
    if panel == "real":
        train, tests, _ = real_split(DATA, name, seed)
    elif panel == "null":
        train, tests, _, _ = null(seed)
    else:
        train, tests, _, _ = synthetic(name, seed)
    params = dict(random_state=41381 + seed)
    if setting == "trig3":
        params.update(max_depth=3, beam_width=50, fitted_ops=DEFAULT_FITTED + ("sin_scaled", "cos_scaled"))
    elif setting != "balanced":
        params.update(preset=setting)
    model = BeamFeatRegressor(**params)
    assert "growth_penalty" not in model.get_params(), "Use the 6993b8d source for reference fits"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        start = process_time()
        model.fit(*train)
        seconds = process_time() - start
        screen = [{k: v for k, v in rec.items() if k != "kept"} for rec in model.selection_report_ or []]
        result = dict(
            task=job,
            train=list(map(signature, train)),
            tests={k: list(map(signature, v)) for k, v in tests.items()},
            fit=seconds,
            nodes=model.equation_nodes_,
            scope=model.fdr_scope_,
            formula=model.formulas(),
            screen=signature(json.dumps(screen, sort_keys=True, default=float).encode()),
            predictions={k: signature(model.predict(x)) for k, (x, _) in tests.items()},
        )
    tmp = path(job).with_suffix(".tmp")
    tmp.write_text(json.dumps(result, sort_keys=True))
    tmp.replace(path(job))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    DATA.update(load_real())
    jobs = [t for t in tasks() if not path(t).exists()]
    np.random.default_rng(483944).shuffle(jobs)
    with get_context("fork").Pool(args.workers, maxtasksperchild=12) as pool:
        for i, _ in enumerate(pool.imap_unordered(run, jobs), 1):
            if i % 100 == 0 or i == len(jobs):
                print(i, "of", len(jobs), flush=True)
