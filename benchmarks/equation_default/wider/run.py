"""Parts 1 and 2 of README.md: PMLB black-box and ground-truth sets, default against input_test="equation".

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PROCESSES=14 \
        <venv>/bin/python -I run.py            # appends to results.jsonl, resumes

One JSON line per fit in results.jsonl. Datasets come from pmlb_cache/ (fetched by fetch.sh).
"""
import json
import os
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = HERE / "pmlb_cache"
OUT = HERE / os.environ.get("OUT", "results.jsonl")  # OUT=results_gaps.jsonl for another rule
ONLY = os.environ.get("ONLY", "default,equation").split(",")
CONFIGS = {"default": {}, "equation": {"input_test": "equation"}}
BLACKBOX_SEEDS = [0, 1, 2, 3, 4]
TRUTH_SEEDS = [0, 1, 2]
NOISES = [0.0, 0.1]
CAP = 10_000


def names():
    rows = [line.rstrip("\n").split("\t") for line in (HERE / "pmlb_meta" / "all_summary_stats.tsv").open()][1:]
    regression = [r[0] for r in rows if r[9] == "regression"]
    truth = [n for n in regression if n.startswith(("feynman_", "strogatz_"))]
    return [n for n in regression if n not in truth], truth


def tasks():
    blackbox, truth = names()
    out = [("blackbox", n, s, 0.0, c) for n in blackbox for s in BLACKBOX_SEEDS for c in CONFIGS if c in ONLY]
    out += [("truth", n, s, noise, c) for n in truth for noise in NOISES for s in TRUTH_SEEDS for c in CONFIGS
            if c in ONLY]
    return out


def run(task):
    kind, name, seed, noise, config = task
    record = {"kind": kind, "name": name, "seed": seed, "noise": noise, "config": config}
    try:
        return record | fit(kind, name, seed, noise, config)
    except Exception as error:  # noqa: BLE001
        return record | {"error": repr(error)[:300]}


def fit(kind, name, seed, noise, config):
    warnings.simplefilter("ignore")
    import pandas as pd
    from sklearn.model_selection import train_test_split

    from beamfeat import BeamFeatRegressor

    frame = pd.read_csv(CACHE / f"{name}.tsv.gz", sep="\t")
    missing = frame.drop(columns="target").isna().mean()
    frame = frame.drop(columns=missing[missing > 0.1].index).dropna()
    X, y = frame.drop(columns="target").to_numpy(float), frame["target"].to_numpy(float)
    rng = np.random.default_rng(seed)
    if kind == "truth" and len(y) > CAP:  # a seeded sample of the law's rows, then 75/25
        keep = rng.choice(len(y), CAP, replace=False)
        X, y = X[keep], y[keep]
    Xt, Xs, yt, ys = train_test_split(X, y, train_size=0.75, test_size=0.25, random_state=seed)
    if kind == "blackbox" and len(yt) > CAP:  # at most 10,000 training rows
        keep = rng.choice(len(yt), CAP, replace=False)
        Xt, yt = Xt[keep], yt[keep]
    if noise:
        yt = yt + rng.normal(0.0, noise * np.sqrt(np.mean(yt**2)), len(yt))
    start = time.time()
    model = BeamFeatRegressor(random_state=seed, **CONFIGS[config]).fit(Xt, yt)
    seconds = time.time() - start
    p = model.predict(Xs)
    p = np.where(np.isfinite(p), p, np.mean(yt))
    r2 = float(1 - np.mean((p - ys) ** 2) / np.var(ys))
    out = {"seconds": seconds, "rows": len(yt), "inputs": X.shape[1], "terms": len(model.feature_formulas_),
           "formulas": list(model.feature_formulas_)[:20], "r2": r2,
           "undefined": int(np.count_nonzero(~np.isfinite(model.predict(Xs))))}
    if kind == "truth":
        out["solved"] = r2 > 0.999
    return out


if __name__ == "__main__":
    done = set()
    if OUT.exists():
        for line in OUT.open():
            r = json.loads(line)
            done.add((r["kind"], r["name"], r["seed"], r["noise"], r["config"]))
    todo = [t for t in tasks() if t not in done]
    # The largest sets first, so they do not finish last.
    sizes = {r[0]: int(r[1]) * int(r[2]) for r in
             (line.split("\t") for line in list((HERE / "pmlb_meta" / "all_summary_stats.tsv").open())[1:])}
    todo.sort(key=lambda t: -min(sizes.get(t[1], 0), CAP * 200))
    print(f"{len(todo)} fits to run", flush=True)
    with Pool(int(os.environ.get("PROCESSES", 14)), maxtasksperchild=20) as pool, OUT.open("a") as handle:
        for i, record in enumerate(pool.imap_unordered(run, todo), 1):
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            if i % 100 == 0 or "error" in record:
                print(i, record["name"], record["config"], record.get("error", ""), flush=True)
    print("ALLDONE", flush=True)
