"""Run independent, paired fits and retain the split-level records."""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import resource
import sys
import warnings
from multiprocessing import get_context
from time import perf_counter, process_time

import numpy as np
import sympy as sp
from panels import HERE, data, jobs, pool_id, real_data
from search_space import settings

from beamfeat import BeamFeatRegressor
from beamfeat._rendering import _linear_terms

sys.path.insert(0, str(HERE.parent / "complexity_ablation"))
from experiment import outcomes  # noqa: E402

sys.path.insert(0, str(HERE.parent / "penalized_path"))
from recovery_check import relation  # noqa: E402

FRAMES = {}
OUT = HERE / "runs"


def options(stage):
    if stage == "development":
        return settings()
    if stage == "validation":
        return json.loads((HERE / "shortlist.json").read_text())
    frozen = json.loads((HERE / "frozen.json").read_text())
    return {"baseline": {}, **{name: dict(preset=name) for name in frozen}}


def basis_check(model, truth):
    """Independent, sufficient identity check for the final synthetic panel."""
    inputs = {col for feature in model.features_ for col in feature.columns()}
    reference = {str(symbol) for term in truth for symbol in term.free_symbols}
    if not 1 <= len(model.features_) <= len(truth) or inputs != reference:
        return None, None
    weights = relation(model.to_sympy(), sum(truth))
    if weights is None:
        return False, False
    coefficients, offset = _linear_terms(
        model.coef_, model.intercept_, model.scaler_, None, include_zeros=True
    )
    actual = [offset, *(value for _, value in sorted(coefficients))]
    return True, list(map(sp.Rational, actual)) == list(map(sp.Rational, weights))


def measure(X, y, Xt, yt, seed, truth, proxies, params, *, audit=False):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = BeamFeatRegressor(random_state=seed, **params)
        start, wall = process_time(), perf_counter()
        model.fit(X, y)
        cpu, seconds = process_time() - start, perf_counter() - wall
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        assert model.target_fdr == 0.10 and model.selection_correction == "by"
        assert model.fdr_controlled_ or not model.selection_result_.n_selected
        # The common outcome recorder expects the training partition. Rebuild
        # it on a separate instance so the fitted model is never resplit.
        model.partition = BeamFeatRegressor(random_state=seed, **params)._split_rows(len(y))
        model.cap = None
        result = outcomes(model, Xt, yt, y.mean(), truth, proxies)
        if audit:
            result["basis"], result["identity"] = basis_check(model, truth)
    if not truth:
        result.update(false=None, fdp=None, extra=None)
    return dict(**result, cpu=cpu, seconds=seconds, peak_mib=rss)


def tasks(stage):
    params = options(stage)
    group = "final" if stage == "repeat" else stage
    for job in jobs(group, FRAMES):
        trials = [0]
        if stage == "repeat":
            if job["panel"] != "synthetic" or job["noise"] != 0.15 or job["rep"] or job["split"]:
                continue
            trials = [1, 2]
        for trial in trials:
            for name, params_one in params.items():
                yield stage, job, name, params_one, trial


def path(task):
    stage, job, name, _, trial = task
    return OUT / stage / f"{pool_id(job)}_{job['split']}_{trial}_{name}.json"


def run(task):
    stage, job, name, params, trial = task
    file = path(task)
    try:
        X, y, Xt, yt, seed, terms, proxies = data(job, FRAMES)
        if trial:
            seed = int(np.random.SeedSequence([12419, trial, seed]).generate_state(1)[0])
        result = measure(X, y, Xt, yt, seed, terms, proxies, params, audit=stage == "final")
        record = dict(
            **job, pool=pool_id(job), id=name, trial=trial, seed=seed, test=len(yt), settings=params, **result
        )
        tmp = file.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, allow_nan=False, default=lambda v: v.item()))
        tmp.replace(file)
    except Exception as e:
        raise RuntimeError(f"fit failed for {task}") from e
    return file.name


def pack(stage, planned):
    rows = []
    allocation = {}
    for task in planned:
        _, job, name, params, trial = task
        row = json.loads(path(task).read_text())
        assert all(row[k] == v for k, v in job.items())
        assert row["settings"] == params and name == row["id"] and row["trial"] == trial
        key = (row["pool"], row["split"], trial, row["reserved"])
        signature = (row["seed"], row["allocation"])
        assert allocation.setdefault(key, signature) == signature
        rows.append(row)
    write(stage, rows)


def write(stage, rows):
    text = "".join(json.dumps(r, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n" for r in rows)
    (HERE / f"{stage}.jsonl.gz").write_bytes(gzip.compress(text.encode(), mtime=0))


def read(stage):
    with gzip.open(HERE / f"{stage}.jsonl.gz", "rt") as f:
        return list(map(json.loads, f))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["development", "validation", "final", "control", "repeat"])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    logging.getLogger("beamfeat").setLevel(logging.ERROR)
    stage = args.stage
    (OUT / stage).mkdir(parents=True, exist_ok=True)
    if stage not in {"control", "repeat"}:
        FRAMES.update(real_data(stage))
    planned = list(tasks(stage))
    assert len(set(map(path, planned))) == len(planned)
    pending = [t for t in planned if not path(t).exists()]
    np.random.default_rng(65342).shuffle(pending)
    pending.sort(key=lambda t: -t[1]["n"] * t[1]["p"])
    print(stage, len(pending), "pending of", len(planned), flush=True)
    recycle = 1 if stage in {"final", "control"} else 30
    if pending:
        with get_context("fork").Pool(args.workers, maxtasksperchild=recycle) as pool:
            for i, jobname in enumerate(pool.imap_unordered(run, pending), 1):
                if i % 50 == 0:
                    print(i, jobname, flush=True)
    pack(stage, planned)
    print("wrote", stage, len(planned), flush=True)
