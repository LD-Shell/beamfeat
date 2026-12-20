"""Paired penalized path comparison. Only training rows reach the estimator."""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import resource
import sys
import warnings
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from fresh_laws import data, jobs, profile_cell

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "complexity_ablation"
sys.path.insert(0, str(PREVIOUS))
from design import key  # noqa: E402
from experiment import digest, nodes, outcomes  # noqa: E402
from methods import StudyRegressor, settings  # noqa: E402

ARMS = "ABCDJQPH"
BASE = {"P": "C", "Q": "B"}
STAGES = ("fresh", "control")


def fit(arm, X, y, seed, cache=None, **params):
    base = BASE.get(arm, arm)
    options = settings(base, len(y))
    if arm in BASE:
        options.update(settings("J", len(y)))
    reg = StudyRegressor(**params, random_state=seed, **options)
    reg.arm = base
    reg.cache = cache
    reg.fit(X, y)
    reg.cache = None
    return reg


def validation(model):
    report = model.equation_validation_
    if not report:
        return None
    prefixes = report["prefixes"]
    last = prefixes[-1]["r2"]
    return dict(
        trials=len(report["trials"]),
        chosen=report["choice"]["r2"],
        last=last if len(prefixes) == model._forward_stop_ and np.isfinite(last) else None,
        path=digest([(r["nodes"], float(r["r2"])) for r in prefixes]),
    )


def check(row):
    for m in ARMS:
        result = row[m]
        assert 0 < result["simplified"] <= result["nodes"]
        assert result["terms"] <= result["rejected"]
        assert result["controlled"] or not result["rejected"]
        assert result["reserved"] == (0 if m in "AJ" else round(0.2 * row["n"]))
        assert result["search_rows"] + result["screen_rows"] + result["reserved"] == row["n"]
        assert np.isfinite(result["r2"])
    for group in ("AJ", "BCDQPH"):
        assert len({row[m]["allocation"] for m in group}) == 1
    for group in ("BCD", "QPH"):
        for field in ("screen", "stop", "rejected", "false", "path"):
            assert len({row[m][field] for m in group}) == 1, (key(row), group, field)
        reserve, prefix, deletion = (row[m] for m in group)
        assert prefix["terms"] <= reserve["terms"]
        p, d = prefix["inner"], deletion["inner"]
        if p is None:
            assert d is None and reserve["prediction"] == prefix["prediction"] == deletion["prediction"]
        else:
            assert d["path"] == p["path"] and d["trials"] >= p["trials"]


def target(job, mode, label):
    return HERE / mode / (key(job) + str(label) + ".json")


def run(task):
    job, mode, label = task
    file = target(*task)
    if file.exists():
        return "cached " + file.name
    X, y, Xt, yt, seed, truth, proxies = data(job)
    if mode == "repeat":
        seed = int(np.random.SeedSequence([751730, seed, label]).generate_state(1)[0])
    row = dict(**job, seed=seed, truth=str(sum(truth)), true_nodes=nodes(sum(truth)) if truth else None)
    profile = mode == "profile"
    order = [label] if profile else np.random.default_rng(seed).permutation(list(ARMS))
    cache = None if profile else {}
    for m in order:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clock, start = perf_counter(), process_time()
            model = fit(m, X, y, seed, cache)
            cpu, seconds = process_time() - start, perf_counter() - clock
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
            result = outcomes(model, Xt, yt, y.mean(), truth, proxies)
        result.update(
            cpu=cpu + model.saved_cpu,
            inner=validation(model),
            controlled=bool(model.fdr_controlled_),
            path=digest([str(r["features"][-1]) for r in model.equations_ or [] if r["features"]]),
        )
        if profile:
            result.update(seconds=seconds, peak_mib=peak)
        row[str(m)] = result
    if not profile:
        check(row)
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, allow_nan=False, separators=(",", ":"), default=lambda v: v.item()))
    tmp.replace(file)
    return file.name


def tasks(mode):
    for stage in STAGES:
        for job in jobs(stage):
            if mode == "raw":
                yield job, mode, ""
            elif profile_cell(job):
                if mode == "profile":
                    for m in ARMS:
                        yield job, mode, m
                elif stage == "fresh":
                    for trial in (1, 2):
                        yield job, mode, trial


def worker(task):
    try:
        return run(task)
    except Exception as error:
        raise RuntimeError(task) from error


def archive(stage, pack=False):
    planned = sorted(jobs(stage), key=key)
    path = HERE / f"{stage}.jsonl.gz"
    if pack:
        rows = []
        for job in planned:
            row = json.loads(target(job, "raw", "").read_text())
            if profile_cell(job):
                row["profile"] = {}
                for m in ARMS:
                    other = json.loads(target(job, "profile", m).read_text())[m]
                    row["profile"][m] = {k: other.pop(k) for k in ("seconds", "peak_mib", "cpu")}
                    assert other == {k: v for k, v in row[m].items() if k != "cpu"}, (key(job), m)
                if stage == "fresh":
                    row["repeat"] = []
                    for trial in (1, 2):
                        sample = json.loads(target(job, "repeat", trial).read_text())
                        check(sample)
                        assert key(sample) == key(row)
                        row["repeat"].append(sample)
                    assert len({r["seed"] for r in [row, *row["repeat"]]}) == 3
            rows.append(row)
    else:
        with gzip.open(path, "rt") as f:
            rows = list(map(json.loads, f))
    assert len(planned) == len(rows) == len({key(r) for r in rows})
    for job, row in zip(planned, rows):
        assert all(job[k] == row[k] for k in job)
        assert ("profile" in row) == profile_cell(job)
        check(row)
    if pack:
        raw = "".join(json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n" for r in rows)
        path.write_bytes(gzip.compress(raw.encode(), mtime=0))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["raw", "profile", "repeat", "pack"])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.mode == "pack":
        for stage in STAGES:
            print(stage, len(archive(stage, True)))
    else:
        logging.getLogger("beamfeat").setLevel(logging.ERROR)
        (HERE / args.mode).mkdir(exist_ok=True)
        planned = list(tasks(args.mode))
        np.random.default_rng(307911).shuffle(planned)
        planned.sort(key=lambda t: -t[0]["n"] * t[0]["p"])
        limit = 1 if args.mode == "profile" else 25
        with get_context("fork").Pool(args.workers, maxtasksperchild=limit) as pool:
            for result in pool.imap_unordered(worker, planned):
                print(result, flush=True)
