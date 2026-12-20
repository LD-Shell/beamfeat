"""Add the reserve-only control to earlier comparisons. Never choose settings here."""

from __future__ import annotations

import argparse
import csv
import gzip
import importlib.util
import json
import os
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from methods import StudyRegressor, settings
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "backward_elimination"))
from run import data, equation, load_wide  # noqa: E402

PRIOR = {}
OUT = HERE / "historical"
WRAPPER = None


def load(study, name, split, *, reserve=True):
    if study == "panel":
        frame = pd.read_csv(Path(os.environ["PANEL"]) / name / f"{name}.tsv.gz", sep="\t")
        X, Xt, y, yt = train_test_split(
            frame.drop(columns="target").values, frame["target"].values, test_size=0.25, random_state=split
        )
        grid = [{k: v[0] for k, v in row.items()} for row in WRAPPER.hyper_params] + [{}]
        params = grid[PRIOR[study, name, split]["grid"]] | {"random_state": split}
        if params.get("categorical_columns") == "auto":
            available = np.arange(len(X))
            if reserve:
                rows = StudyRegressor(**params, equation_selection="path")._split_rows(len(X))
                available = np.union1d(rows.search, rows.selection)
            params["categorical_columns"] = WRAPPER.category_columns(X[available]) or None
        return X, y, Xt, yt, params
    return data(study, f"{name}:{split}")[:5]


def run_candidate(task):
    """Revisit historical splits with the frozen candidate and A's category detection."""
    from beamfeat import BeamFeatRegressor

    study, name, seed = task
    file = OUT / f"{study}_{name}_{seed}_J.json"
    if file.exists():
        return file.name
    X, y, Xt, yt, params = load(*task, reserve=False)
    model = BeamFeatRegressor(**params, **settings("J", len(X))).fit(X, y)
    pred = model.predict(Xt)
    good = np.isfinite(pred)
    result = dict(
        study=study,
        dataset=name,
        split=seed,
        J=float(r2_score(yt, np.where(good, pred, np.mean(y)))),
        J_nodes=equation(model)[1],
        J_undefined=int((~good).sum()),
    )
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False))
    tmp.replace(file)
    return file.name


def run_one(task):
    study, name, seed = task
    file = OUT / f"{study}_{name}_{seed}.json"
    if file.exists():
        return file.name
    X, y, Xt, yt, params = load(*task)
    previous = PRIOR[task]
    result = dict(study=study, dataset=name, split=seed, A=previous["A"], A_nodes=previous["A_nodes"])
    cache = {}
    for arm in ("B", "C", "D"):
        model = StudyRegressor(**params, **settings(arm, len(X)))
        model.arm = arm
        model.cache = cache
        model.fit(X, y)
        pred = model.predict(Xt)
        good = np.isfinite(pred)
        result[arm] = float(r2_score(yt, np.where(good, pred, np.mean(y))))
        result[arm + "_nodes"] = equation(model)[1]
        result[arm + "_undefined"] = int((~good).sum())
        if arm == "B":
            screen = [r["formula"] for r in model.selection_report_ or [] if r["screened"]]
        else:
            assert screen == [r["formula"] for r in model.selection_report_ or [] if r["screened"]]
        if arm in ("C", "D") and arm in previous:
            assert np.isclose(result[arm], previous[arm], rtol=1e-9, atol=1e-9), (task, arm, result, previous)
    assert len(cache) == 1
    for a, b in zip("ABCD", "BCD"):
        result[b + "_minus_" + a] = result[b] - result[a]
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False))
    tmp.replace(file)
    return file.name


def load_reference(kind):
    global WRAPPER
    if kind == "panel":
        wrapper = Path(os.environ["SRBENCH"]) / "experiment/methods/beamfeat/regressor.py"
        spec = importlib.util.spec_from_file_location("wrapper", wrapper)
        WRAPPER = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(WRAPPER)
        with gzip.open(HERE.parent / "equation_complexity/panel.jsonl.gz", "rt") as f:
            for r in map(json.loads, f):
                ref = PRIOR.setdefault(("panel", r["dataset"], r["seed"]), {"grid": r["grid"]})
                if r["option"] == "base":
                    ref.update(A=r["r2"], A_nodes=r["full_nodes"])
                if r["option"] in {"path", "backward"}:
                    ref["C" if r["option"] == "path" else "D"] = r["r2"]
    else:
        load_wide()
        from run import INDEPENDENT, tasks

        tasks("independent")
        real = {
            "concrete",
            "wine_red",
            "boston",
            "diabetes",
            "california_housing",
            "mpg",
            "diamonds",
            "penguins",
            "tips",
        }
        assert INDEPENDENT
        with gzip.open(HERE.parent / "backward_elimination/paired.jsonl.gz", "rt") as f:
            for r in map(json.loads, f):
                name, rep = r["item"].split(":")
                if r["study"] in {"wide", "highdim"} or (
                    r["study"] in {"suite", "independent"} and name in real
                ):
                    PRIOR[r["study"], name, int(rep)] = dict(
                        A=r["default"]["r2_fallback"],
                        A_nodes=r["default"]["nodes"],
                        D=r["backward"]["r2_fallback"],
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("panel", "real"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--candidate", action="store_true", help="add the frozen J arm")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    load_reference(args.kind)
    assert len(PRIOR) == (125 if args.kind == "panel" else 120)
    with get_context("fork").Pool(args.workers) as pool:
        for status in pool.imap_unordered(run_candidate if args.candidate else run_one, sorted(PRIOR)):
            print(status, flush=True)
    records = [json.loads((OUT / f"{s}_{name}_{seed}.json").read_text()) for s, name, seed in sorted(PRIOR)]
    if args.candidate:
        for record, (s, name, seed) in zip(records, sorted(PRIOR)):
            outcome = json.loads((OUT / f"{s}_{name}_{seed}_J.json").read_text())
            assert (outcome["study"], outcome["dataset"], outcome["split"]) == (s, name, seed)
            record.update(outcome)
    with (HERE / f"{args.kind}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
