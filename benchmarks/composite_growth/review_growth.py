"""Post hoc attribution of the independent panel's largest errors."""

import argparse
import gzip
import json
import warnings

import numpy as np
import pandas as pd
from growth import _columns, _trace, alarms, evaluate, inspect_box
from panels import inputs, prepare
from run_growth import digest, make_fit
from samples import HERE


def audit(task, record, views):
    (X, y), tests, state, _, _ = inputs(task)
    assert [digest(X), digest(y)] == record["train"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model, _ = make_fit(task, state, X, y)
    assert model.formulas() == record["features"]
    for view in views:
        Xt, yt = tests[view]
        Z = evaluate(model, Xt)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw = model.predict(Xt)
        pred = np.where(np.isfinite(raw), raw, y.mean())
        prior = record["views"][view]["measures"]["original"]
        assert digest(pred) == prior["digest"]
        warn, alarm, growth = alarms(model, Z, raw, y.min(), y.max(), y.std())
        e = np.square((pred.astype(np.longdouble) - yt) / y.std())
        i = int(np.argmax(e))
        row = dict(
            panel=task[0],
            dataset=task[1],
            seed=task[2],
            setting=task[3],
            view=view,
            r2=prior["r2"],
            worst_row=i,
            truth=yt[i],
            prediction=pred[i],
            error_sd=prior["max_sd"],
            fraction=float(e[i] / np.sum(e)),
            feature_warning=bool(warn[i]),
            output_alarm=bool(alarm[i]),
            undefined=not np.isfinite(raw[i]),
        )
        if model.features_ and np.isfinite(raw[i]):
            effects = model.coef_ * model.scaler_.transform(Z[i : i + 1])[0]
            j = int(np.argmax(np.abs(effects)))
            term = model.features_[j]
            row.update(feature=term.name, contribution=effects[j], excursion_sd=growth[i, j])
            row.update(_trace(term, _columns(X), _columns(Xt), i))
        yield row


def reviews(records):
    by_id = {(r["panel"], r["dataset"], r["seed"], r["setting"]): r for r in records}
    frame = pd.read_csv(HERE / "scores.csv", keep_default_na=False)
    selected = frame[(frame.rule == "original") & frame.panel.isin(["synthetic", "real"])]
    requested = {}
    for _, g in selected.groupby(["panel", "setting", "view"]):
        for i in {g.r2.idxmin(), g.severe.idxmax()}:
            r = g.loc[i]
            task = (r.panel, r.dataset, int(r.seed), r.setting)
            requested.setdefault(task, set()).add(r.view)
    prepare("real")
    for task in sorted(requested):
        yield from audit(task, by_id[task], sorted(requested[task]))


def boxes():
    for name in ("strong", "weak", "decaying", "difference", "oscillation"):
        task = ("mechanism", name, 0, "fixed")
        (X, y), _, state, _, _ = inputs(task)
        model, _ = make_fit(task, state, X, y)
        bounds = {"x0": (0.5, 1.5), "x1": (0.014, 1.5), "x2": (0.2, 3), "x3": (-3, 3)}
        yield dict(name=name, bounds=bounds, **inspect_box(model, X, y, bounds))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boxes-only", action="store_true")
    args = parser.parse_args()
    (HERE / "boxes.json").write_text(json.dumps(list(boxes()), allow_nan=False, indent=2) + "\n")
    if not args.boxes_only:
        records = json.loads(gzip.decompress((HERE / "results.json.gz").read_bytes()))
        pd.DataFrame(reviews(records)).to_csv(HERE / "worst.csv", index=False, float_format="%.13g")
