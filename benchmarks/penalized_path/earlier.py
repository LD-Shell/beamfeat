"""Supplement the archived real-data comparisons with Q, P and H."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import warnings
from multiprocessing import get_context

import numpy as np
from run_path import HERE, PREVIOUS, digest, fit, validation
from sklearn.metrics import r2_score

from historical import PRIOR, equation, load, load_reference  # isort: skip

OUT = HERE / "real"


def identifier(row):
    return row["study"], row["dataset"], int(row["split"])


def output(row):
    return OUT / ("_".join(map(str, identifier(row))) + ".json")


def one(row):
    out = output(row)
    if out.exists():
        return out.name
    study, name, split = identifier(row)
    X, y, Xt, yt, params = load(study, name, split)
    seed = params.pop("random_state")
    cache = {}
    result = dict(row)
    screens, paths = set(), set()
    # Check the archived allocation and scoring convention on the first
    # split of every dataset using an independent refit of C.
    for m in "QPHC" if split == 0 else "QPH":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = fit(m, X, y, seed, cache, **params)
            pred = model.predict(Xt)
        good = np.isfinite(pred)
        filled = np.where(good, pred, np.mean(y))
        score = float(r2_score(yt, filled))
        size = equation(model)[1]
        if m == "C":
            assert np.isclose(score, float(row["C"]), rtol=1e-9, atol=1e-9), identifier(row)
            assert size == int(row["C_nodes"])
            continue
        records = model.selection_report_ or []
        screens.add(digest([r["formula"] for r in records if r["screened"]]))
        paths.add(digest([str(r["features"][-1]) for r in model.equations_ or [] if r["features"]]))
        result[m] = score
        result[m + "_nodes"] = size
        result[m + "_terms"] = len(model.features_)
        result[m + "_undefined"] = int((~good).sum())
        result[m + "_prediction"] = digest(filled.tolist())
        inner = validation(model)
        result[m + "_inner"] = inner["chosen"] if inner else None
    assert len(screens) == len(paths) == 1
    assert len(cache) == (2 if split == 0 else 1)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False))
    tmp.replace(out)
    return out.name


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    logging.getLogger("beamfeat").setLevel(logging.ERROR)
    OUT.mkdir(exist_ok=True)
    load_reference("real")
    with (PREVIOUS / "real.csv").open() as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == 120 and set(map(identifier, rows)) == PRIOR.keys()
    # Start the widest datasets early, before small jobs fill the queue.
    tasks = sorted(rows, key=lambda r: (r["study"] != "wide", r["dataset"], r["split"]))
    with get_context("fork").Pool(args.workers) as pool:
        for file in pool.imap_unordered(one, tasks):
            print(file, flush=True)
    records = [json.loads(output(row).read_text()) for row in rows]
    with (HERE / "earlier.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
