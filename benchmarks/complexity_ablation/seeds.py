"""Supplementary stability check holding both the training and test rows fixed."""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import warnings
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path
from statistics import mean, median, stdev

import numpy as np
from design import data, jobs, key
from experiment import outcomes, profile_cell
from methods import ARMS, fit_arm
from report import write

HERE = Path(__file__).resolve().parent
RAW = HERE / "seeds"
ARCHIVE = HERE / "seeds.jsonl.gz"
FIELDS = ("r2", "features", "nodes", "structure", "screen")


def repeat(task):
    job, trial = task
    output = RAW / f"{key(job)}_{trial}.json"
    if output.exists():
        return output.name
    X, y, Xt, yt, original, truth, proxies = data(job)
    seed = int(np.random.SeedSequence([31507, original, trial]).generate_state(1)[0])
    result = {"case": key(job), "trial": trial, "seed": seed}
    cache = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for arm in ARMS:
            model = fit_arm(arm, X, y, seed, cache)
            record = outcomes(model, Xt, yt, y.mean(), truth, proxies)
            result[arm] = {k: record[k] for k in FIELDS}
    tmp = output.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False, default=lambda x: x.item()))
    tmp.replace(output)
    return output.name


def jaccard(left, right):
    x, y = set(left), set(right)
    return len(x & y) / len(x | y) if x or y else 1


def compare(triples):
    for arm in ARMS:
        gaps, common, equal, screens, sizes, recovered = [], [], [], [], [], []
        for triple in triples:
            a, b, c = fits = [row[arm] for row in triple]
            gaps.append(stdev(r["r2"] for r in fits))
            common.append(mean(jaccard(r["features"], s["features"]) for r, s in combinations(fits, 2)))
            equal.append(a["features"] == b["features"] == c["features"])
            screens.append(a["screen"] == b["screen"] == c["screen"])
            sizes.append(stdev(r["nodes"] for r in fits))
            recovered.append(a["structure"] == b["structure"] == c["structure"])
        yield dict(
            arm=arm,
            pools=len(triples),
            mean_r2_sd=mean(gaps),
            median_r2_sd=median(gaps),
            maximum_r2_sd=max(gaps),
            mean_node_sd=mean(sizes),
            mean_jaccard=mean(common),
            identical_features=sum(equal),
            identical_screen=sum(screens),
            same_recovery=sum(recovered),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    cases = [j for j in jobs("development") if profile_cell(j)]
    assert len(cases) == 36
    if args.run:
        logging.getLogger("beamfeat").setLevel(logging.ERROR)
        RAW.mkdir(exist_ok=True)
        tasks = [(j, trial) for j in cases for trial in (1, 2)]
        tasks.sort(key=lambda t: -t[0]["n"] * t[0]["p"])
        with get_context("fork").Pool(args.workers) as pool:
            for path in pool.imap_unordered(repeat, tasks):
                print(path, flush=True)
        text = "".join(p.read_text() + "\n" for p in sorted(RAW.glob("*.json")))
        ARCHIVE.write_bytes(gzip.compress(text.encode(), mtime=0))
    with gzip.open(HERE / "development.jsonl.gz", "rt") as f:
        base = {key(r): r for r in map(json.loads, f)}
    with gzip.open(ARCHIVE, "rt") as f:
        repeats = {(r["case"], r["trial"]): r for r in map(json.loads, f)}
    assert len(repeats) == 72
    triples = [(base[key(j)], repeats[key(j), 1], repeats[key(j), 2]) for j in cases]
    assert all(len({r["seed"] for r in triple}) == 3 for triple in triples)
    write(HERE / "seeds.csv", list(compare(triples)))
