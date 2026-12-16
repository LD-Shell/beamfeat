"""Post hoc partition of severe errors by the *true* response on new panels.

Labels enter only after predicting. Refit splits with events under any rule
and check every prediction digest. Other splits contribute denominators.
"""

import argparse
import gzip
import json
import warnings
from collections import Counter
from multiprocessing import get_context

import numpy as np
import pandas as pd
from growth import LIMIT, _columns, _trace, evaluate, excess, nested_ratio
from panels import inputs, prepare
from policies import POLICIES, Trial
from report_growth import ARCHIVE, ID, RULES, selective
from run_growth import ROOT, digest, make_fit
from samples import HERE

DETAILS = ("overshoot", "exp_ratio", "small_divisor", "higher_argument", "over_50")


def split_record(r):
    task = tuple(r[k] for k in ID)
    (X, y), views, state, _, _ = inputs(task)
    assert [digest(X), digest(y)] == r["train"]
    assert state == r["state"]
    train, trial = _columns(X), None
    mean, sd = y.mean(), y.std()
    for view, (Xt, yt) in views.items():
        part = r["views"][view]
        assert [digest(Xt), digest(yt)] == part["tests"]
        saved = part["measures"]
        events = any(v["severe"] or v["undefined"] for v in saved.values())
        if events:
            if trial is None:
                model, _ = make_fit(task, state, X, y)
                assert model.formulas() == r["features"]
                trial = Trial(model, X, y)
            predictions = trial.predict(Xt)[0]
            assert set(predictions) == set(POLICIES)
            Z, test, cache = evaluate(model, Xt), _columns(Xt), {}
        else:
            predictions = {}
        # Stratify the reported errors, never the fitted or routed predictions.
        outside = excess(yt, y.min(), y.max()) > LIMIT * sd
        severe = {k: np.zeros(len(yt), bool) for k in RULES}
        for rule, raw in predictions.items():
            pred = np.where(np.isfinite(raw), raw, mean)
            assert digest(pred) == saved[rule]["digest"]
            severe[rule] = np.abs(pred.astype(np.longdouble) - yt) > 10 * sd
            assert sum(severe[rule]) == saved[rule]["severe"]
        severe["selective"] = severe[selective(r)]
        for name, mask in [("within", ~outside), ("beyond", outside)]:
            if not mask.any():
                continue
            counts = Counter()
            for i in np.flatnonzero(mask & severe["original"]):
                value = predictions["original"][i]
                if not np.isfinite(value):
                    continue
                counts["overshoot"] += int(abs(value - mean) > abs(yt[i] - mean))
                if not model.features_:
                    continue
                contribution = model.coef_ * model.scaler_.transform(Z[i : i + 1])[0]
                term = model.features_[int(np.argmax(np.abs(contribution)))]
                if nested_ratio(term):
                    counts["exp_ratio"] += 1
                    details = _trace(term, train, test, i, cache)
                    counts["small_divisor"] += int(details.get("ratio", np.inf) < 1)
                    counts["higher_argument"] += int(details.get("argument_increase", 0) > 0)
                    counts["over_50"] += int(details.get("argument", -np.inf) > 50)
            yield dict(
                **{k: r[k] for k in ID},
                view=view,
                truth_band=name,
                rows=int(mask.sum()),
                **{k: int((v & mask).sum()) for k, v in severe.items()},
                **{k: counts[k] for k in DETAILS},
            )


def path(r):
    return ROOT / "attribution" / ("_".join(str(r[k]) for k in ID) + ".json")


def run(r):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rows = list(split_record(r))
    dest = path(r)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, allow_nan=False))
    tmp.replace(dest)


def check_counts(table, scores):
    keys = ID + ["view"]
    totals = table.groupby(keys)[["rows", *RULES]].sum().sort_index()
    assert len(totals) == 1320
    expected = scores[scores.panel.isin(["synthetic", "real"])].set_index(keys)
    for rule in RULES:
        part = expected[expected.rule == rule].sort_index()
        assert totals.index.equals(part.index)
        np.testing.assert_array_equal(totals[rule], part.severe)
        np.testing.assert_array_equal(totals.rows, part.rows)
    assert (table.overshoot <= table.original).all()
    assert (table.exp_ratio <= table.original).all()
    for name in DETAILS[2:]:
        assert (table[name] <= table.exp_ratio).all()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    records = json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    records = [r for r in records if r["panel"] in ("real", "synthetic")]
    (ROOT / "attribution").mkdir(parents=True, exist_ok=True)
    prepare("real")
    pending = [r for r in records if not path(r).exists()]
    np.random.default_rng(9283).shuffle(pending)
    with get_context("fork").Pool(args.workers, maxtasksperchild=10) as pool:
        for j, _ in enumerate(pool.imap_unordered(run, pending), 1):
            if not j % 50:
                print(j, "of", len(pending), flush=True)
    data = pd.DataFrame([row for r in records for row in json.loads(path(r).read_bytes())])
    check_counts(data, pd.read_csv(HERE / "scores.csv", keep_default_na=False))
    data.to_csv(HERE / "attribution.csv", index=False)
