"""Secondary regression checks. Use only after freezing the three settings."""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import warnings
from multiprocessing import get_context
from time import perf_counter, process_time

import numpy as np
from evaluate import HERE, OUT, write
from sklearn.metrics import r2_score

from beamfeat import BeamFeatRegressor

import historical  # isort: skip
from experiment import digest, nodes
from run import data, tasks

REAL = {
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
STUDIES = ("designs", "stress", "junk", "feynman", "suite", "independent", "highdim", "wide")


def references(panel):
    if panel:
        historical.load_reference("panel")
        assert len(historical.PRIOR) == 125
        return {(s, f"{name}:{split}"): v["A"] for (s, name, split), v in historical.PRIOR.items()}
    expected = {t for s in STUDIES for t in tasks(s)}
    with gzip.open(HERE.parent / "backward_elimination" / "paired.jsonl.gz", "rt") as f:
        prior = {(r["study"], r["item"]): r["default"]["r2_fallback"] for r in map(json.loads, f)}
    assert expected == set(prior)
    return prior


def fit(preset, params, X, y, Xt, yt, measure):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = BeamFeatRegressor(preset=preset, **params)
        start, wall = process_time(), perf_counter()
        model.fit(X, y)
        cpu, seconds = process_time() - start, perf_counter() - wall
        pred = model.predict(Xt)
        good = np.isfinite(pred)
        filled = np.where(good, pred, np.mean(y))
        result = measure(model) if measure else {}
    return dict(
        id=preset,
        r2=r2_score(yt, filled),
        rmse=np.sqrt(np.mean((yt - filled) ** 2)),
        undefined=int((~good).sum()),
        terms=len(model.features_),
        nodes=nodes(model.sympy_equation()),
        exact=result.get("exact"),
        rejected=int(model.selection_result_.n_selected),
        screen=digest([r["formula"] for r in model.selection_report_ or [] if r["screened"]]),
        prediction=digest(filled.tolist()),
        cpu=cpu,
        seconds=seconds,
    )


def destination(study, item):
    return OUT / "history" / f"{study}_{item.replace(':', '_')}.json"


def one(task):
    (study, item), score = task
    name, split = item.split(":")
    split = int(split)
    out = destination(study, item)
    group = study
    if study == "panel":
        X, y, Xt, yt, params = historical.load(study, name, split, reserve=False)
        measure = None
        group = "first_principles" if name.startswith("first_principles_") else "black_box"
    else:
        X, y, Xt, yt, params, measure = data(study, item)
        if study in {"suite", "independent"}:
            group += "_real" if name in REAL else "_synthetic"
    result = []
    order = np.random.default_rng(split).permutation(["default", "compact", "minimal"])
    for preset in order:
        fit_result = fit(str(preset), params, X, y, Xt, yt, measure)
        if preset == "default":
            assert np.isclose(fit_result["r2"], score, atol=1e-8, rtol=1e-8), (task, fit_result["r2"])
        result.append(
            dict(
                **fit_result,
                study=group,
                family=name,
                split=split,
                n=len(y),
                p=X.shape[1],
                seed=params["random_state"],
                test=len(yt),
                pool=group + "_" + name,
                trial=0,
            )
        )
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False, default=lambda v: v.item()))
    tmp.replace(out)
    return out.name


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=[*STUDIES, "panel", "release"])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    logging.getLogger("beamfeat").setLevel(logging.ERROR)
    (OUT / "history").mkdir(parents=True, exist_ok=True)
    frozen = json.loads((HERE / "frozen.json").read_text())
    assert not frozen["default"] and all(not c.get("equation_selection") for c in frozen.values())
    refs = references(args.name == "panel")
    if args.name not in {"panel", "release"}:
        refs = {k: v for k, v in refs.items() if k[0] == args.name}
    remaining = [pair for pair in refs.items() if not destination(*pair[0]).exists()]
    np.random.default_rng(8123).shuffle(remaining)
    print(args.name, len(remaining), "pending of", len(refs), flush=True)
    if remaining:
        with get_context("fork").Pool(args.workers, maxtasksperchild=20) as pool:
            for i, filename in enumerate(pool.imap_unordered(one, remaining), 1):
                if i % 10 == 0:
                    print(i, filename, flush=True)
    if args.name in {"panel", "release"}:
        records = [r for key in sorted(refs) for r in json.loads(destination(*key).read_text())]
        assert len(records) == 3 * len(refs)
        write(args.name, records)
    print("finished", args.name)
