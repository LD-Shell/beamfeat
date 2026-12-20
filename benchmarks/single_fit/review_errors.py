"""Trace large finite errors and changes in screening after scoring."""

import csv
import warnings

import numpy as np
from historical import fit, harness, sweep
from panels_single import real_data, split
from settings import HERE, SETTINGS, params
from sklearn.base import clone
from sklearn.metrics import r2_score
from study_io import read_gz

from beamfeat import Evaluator


def denominators(node, evaluator):
    if node.op in ("div", "reciprocal", "inv_shift"):
        denominator = node.children[-1]
        values = evaluator.transform_values(denominator)
        if values is not None:
            if node.op == "inv_shift":
                yield f"({denominator}) + ({node.const})", values + node.const
            else:
                yield str(denominator), values
    for child in node.children:
        yield from denominators(child, evaluator)


def refit_without(model, X, y, Z, j):
    # Diagnostic only. Standardization of the surviving columns is unchanged.
    keep = ~np.isin(np.arange(len(model.features_)), j)
    result = np.full(len(Z), np.mean(y))
    if keep.any():
        train = model.scaler_.transform(model._apply(X))[:, keep]
        reg = clone(model.model_).fit(train, y)
        finite = np.isfinite(Z[:, keep]).all(axis=1)
        test = (Z[finite][:, keep] - model.scaler_.mean_[keep]) / model.scaler_.scale_[keep]
        if finite.any():
            result[finite] = reg.predict(test)
    return result


def inspect(r):
    key, rep = r["dataset"], r["seed"]
    X, y, _ = sweep.DATA[key]
    tr, te = sweep.PARTS[key, rep][-1]
    result = trace(r, X, y, tr, te)
    result["dataset"] = key.removeprefix(r["study"] + "_")
    return result


def trace(r, X, y, tr, te):
    key, rep, method = r["dataset"], r["seed"], r["method"]
    model, fit_record = fit(X[tr], y[tr], r["state"], params(method))
    assert fit_record["formula"] == r["formula"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pred = model.predict(X[te])
        Z = model._apply(X[te])
    assert sweep.digest(pred) == r["prediction"]
    error = np.square(pred - y[te])
    worst = int(np.argmax(error))
    row = dict(
        dataset=key,
        seed=rep,
        method=method,
        r2=r["r2"],
        test_n=len(te),
        test_pos=worst,
        actual=y[te[worst]],
        predicted=pred[worst],
        fraction=error[worst] / error.sum(),
        undefined=r["undefined"],
        warned="ExtrapolationWarning" in r["warnings"],
    )
    if model.features_ and np.isfinite(Z[worst]).all():
        effects = model.coef_ * model.scaler_.transform(Z[[worst]])[0]
        assert np.isclose(model.intercept_ + sum(effects), pred[worst])
        j = int(np.argmax(abs(effects)))
        after = refit_without(model, X[tr], y[tr], Z, j)
        row.update(
            feature=model.formulas()[j], contribution=effects[j], after_deletion=r2_score(y[te], after)
        )
        evaluator = Evaluator({f"x{k}": col for k, col in enumerate(X.T)})
        nearest = []
        for expr, values in denominators(model.features_[j], evaluator):
            train_min = float(np.min(abs(values[tr])))
            test = float(abs(values[te[worst]]))
            if train_min > 0:
                nearest.append((test / train_min, expr, train_min, test))
        if nearest:
            ratio, expr, minimum, test = min(nearest)
            row.update(divisor=expr, minimum_train=minimum, test_value=test, ratio=ratio)
            same = [
                i for i, node in enumerate(model.features_) if expr in dict(denominators(node, evaluator))
            ]
            assert j in same
            reduced = refit_without(model, X[tr], y[tr], Z, same)
            row.update(sharing_divisor=len(same), after_group_deletion=r2_score(y[te], reduced))
    return row


def final_errors(archive):
    data = real_data("final")
    for r in archive["final"]:
        if r["version"] != "091":
            continue
        name, seed = r["dataset"], r["seed"]
        models = r["models"]
        review = {k for k in SETTINGS if models[k]["r2"] < -1}
        for old, new in archive["nomination"]["choices"].items():
            if models[new]["r2"] < models[old]["r2"] - 0.05:
                review.update([old, new])
        if not review:
            continue
        X, y, Xt, yt, _, meta = split("final", name, seed, data)
        assert r["digests"] == [sweep.digest(v) for v in (X, y, Xt, yt)]
        assert meta["state"] == r["state"]
        inputs = np.vstack((X, Xt))
        targets = np.concatenate((y, yt))
        tr, te = np.split(np.arange(len(targets)), [len(y)])
        for k in sorted(review):
            record = dict(models[k], method=k, state=r["state"], dataset=name, seed=seed)
            yield trace(record, inputs, targets, tr, te)


def screening(r):
    key, rep, method = r["dataset"], r["seed"], r["method"]
    X, y, _ = sweep.DATA[key]
    tr, te = sweep.PARTS[key, rep][-1]
    model, record = fit(X[tr], y[tr], r["state"], params(method))
    assert record["formula"] == r["formula"] and record["screened"] == r["screened"]
    rows = model.selection_report_
    for term in rows:
        yield dict(
            dataset=key,
            seed=rep,
            test_indices=" ".join(map(str, sorted(te))),
            method=method,
            r2=r["r2"],
            candidates=len(rows),
            terms=r["terms"],
            **term,
        )


def write(name, results):
    with (HERE / name).open("w") as file:
        writer = csv.DictWriter(
            file, fieldnames=list(dict.fromkeys(k for r in results for k in r)), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    write("final_errors.csv", list(final_errors(read_gz(HERE / "independent.json.gz"))))
    harness.prepare("srbench")
    harness.prepare("wide")
    rows = read_gz(HERE / "historical.json.gz")
    cases = [r for r in rows if r["study"] == "wide" and r["r2"] < -1]
    write("wide_errors.csv", [inspect(r) for r in sorted(cases, key=lambda r: r["r2"])])
    small = [r for r in rows if r["dataset"] == "first_principles_kepler"]
    small.sort(key=lambda r: (r["seed"], r["method"]))
    write("kepler_screen.csv", [term for r in small for term in screening(r)])
