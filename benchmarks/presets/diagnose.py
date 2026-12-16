"""Post hoc checks of held-out errors. No coefficients or settings change."""

from __future__ import annotations

import argparse
import logging
import warnings

import numpy as np
from evaluate import read
from panels import data, jobs, pool_id, real_data
from report_presets import save
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score

from beamfeat import BeamFeatRegressor, Evaluator, ExtrapolationWarning, combine, leaf, transform

from experiment import digest  # isort: skip

PRESETS = {"s00": "default", "s32": "compact", "s42": "minimal"}


def cosine():
    """Illustrate a possible pole. This is a single term, not an estimated model."""
    frequency = 0.72
    root = np.pi / (2 * frequency)
    numerator = combine("add", leaf("x0"), leaf("x2"))
    denominator = transform("cos_scaled", leaf("x1"), frequency)
    quotient = combine("div", numerator, denominator)
    rng = np.random.default_rng(123)
    a, b = rng.uniform(0.1, 0.9, 500), rng.uniform(0.2, 0.8, 500)
    for end in [2.0, 2.12, 2.2]:
        ev = Evaluator({"x0": a, "x1": np.linspace(0.25, end, len(a)), "x2": b})
        print("end", end, "admissible on search rows", ev.evaluate(quotient) is not None)
    values = np.array([2.0, 2.17, 2.18, 2.181, 2.1816, 2.182, 2.2])
    half = np.full_like(values, 0.5)
    probe = Evaluator({"x0": half, "x1": values, "x2": half})
    effect = 0.04977 * probe.transform_values(quotient)
    np.testing.assert_allclose(effect, 0.04977 / np.cos(frequency * values))
    print("first positive pole", root)
    for x, v in zip(values, effect):
        print(x, v)


def denominators(node, ev):
    """Yield actual divisor values, including any nested in a larger feature."""
    if node.op in {"div", "reciprocal", "inv_shift"}:
        child = node.children[-1]
        value = ev.transform_values(child)
        if value is not None:
            if node.op == "inv_shift":
                yield f"{child} + {node.const}", value + node.const
            else:
                yield str(child), value
    for part in node.children:
        yield from denominators(part, ev)


def divisor_ratio(node, X, Xt, index):
    def values(table):
        ev = Evaluator({f"x{i}": col for i, col in enumerate(table.T)})
        return dict(denominators(node, ev))

    train = values(X)
    test = values(Xt)
    ratios = [
        (abs(test[k][index]) / np.min(abs(v)), k)
        for k, v in train.items()
        if k in test and np.min(abs(v)) > 0
    ]
    return min(ratios, default=(None, None))


def refit_without(model, X, y, test, drop):
    """Diagnostic deletion after seeing the errors. Never used to select a model."""
    cols = [i for i in range(len(model.features_)) if i != drop]
    out = np.full(len(test), y.mean())
    if not cols:
        return out
    # The remaining columns have exactly the same training means and scales.
    train = model.scaler_.transform(model._apply(X))[:, cols]
    fit = RidgeCV(alphas=np.logspace(-4, 4, 41)).fit(train, y)
    good = np.isfinite(test[:, cols]).all(axis=1)
    if good.any():
        matrix = (test[good][:, cols] - model.scaler_.mean_[cols]) / model.scaler_.scale_[cols]
        out[good] = fit.predict(matrix)
    return out


def inspect_one(stage, job, frames, record, name):
    X, y, Xt, yt, seed, _, _ = data(job, frames)
    return inspect_split(stage, job["family"], job["split"], record, name, X, y, Xt, yt, random_state=seed)


def inspect_split(stage, dataset, split, record, name, X, y, Xt, yt, **params):
    with warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter("always")
        model = BeamFeatRegressor(preset=name, **params).fit(X, y)
        pred = model.predict(Xt)
        flag = any(issubclass(w.category, ExtrapolationWarning) for w in notices)
        test_matrix = model._apply(Xt)
    finite = np.isfinite(pred)
    safe = np.where(finite, pred, np.mean(y))
    assert digest(safe.tolist()) == record["prediction"]
    error = (safe - yt) ** 2
    worst = int(np.argmax(error))
    result = dict(
        stage=stage,
        dataset=dataset,
        split=split,
        preset=name,
        r2=record["r2"],
        terms=record["terms"],
        warned=flag,
        worst=worst,
        finite=bool(finite[worst]),
        error_fraction=float(error[worst] / error.sum()) if error.sum() else 0.0,
        feature=None,
        contribution=None,
        divisor=None,
        relative_distance=None,
        r2_after_deletion=None,
        worst_error_ratio=None,
    )
    if model.features_ and finite[worst]:
        effects = model.scaler_.transform(test_matrix[[worst]])[0] * model.coef_
        assert np.isclose(model.intercept_ + effects.sum(), pred[worst])
        i = int(np.argmax(abs(effects)))
        ratio, divisor = divisor_ratio(model.features_[i], X, Xt, worst)
        after = refit_without(model, X, y, test_matrix, i)
        result.update(
            feature=model.formulas()[i],
            contribution=effects[i],
            divisor=divisor,
            relative_distance=ratio,
            r2_after_deletion=r2_score(yt, after),
            worst_error_ratio=(after[worst] - yt[worst]) ** 2 / error[worst] if error[worst] else None,
        )
    return result


def audit(stage):
    frames = real_data(stage)
    lookup = {(pool_id(j), j["split"]): j for j in jobs(stage, frames) if j["panel"] == "real"}
    subset = PRESETS if stage == "validation" else {v: v for v in PRESETS.values()}
    for r in read(stage):
        if r["panel"] == "real" and r["id"] in subset:
            job = lookup[r["pool"], r["split"]]
            yield inspect_one(stage, job, frames, r, subset[r["id"]])


def historical_audit(stage):
    """Replay extreme errors in earlier studies against the archived predictions."""
    from historical_checks import historical, references

    if stage == "panel":
        cases = [("panel", "first_principles_kepler", seed) for seed in (4426, 21962)]
    else:
        cases = [("highdim", "eyedata", 2)]
    references(stage == "panel")
    lookup = {(r["family"], r["split"], r["id"]): r for r in read(stage)}
    for study, dataset, split in cases:
        X, y, Xt, yt, params = historical.load(study, dataset, split, reserve=False)
        for name in PRESETS.values():
            record = lookup[dataset, split, name]
            yield inspect_split(study, dataset, split, record, name, X, y, Xt, yt, **params)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["validation", "final", "cosine", "panel", "release"])
    args = parser.parse_args()
    logging.getLogger("beamfeat").setLevel(logging.ERROR)
    if args.stage == "cosine":
        cosine()
    elif args.stage in {"panel", "release"}:
        save(f"{args.stage}_errors", historical_audit(args.stage))
    else:
        save(f"{args.stage}_errors", audit(args.stage))
