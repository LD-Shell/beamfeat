"""Fit each scheduled model once, then evaluate every frozen policy on matched rows."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import resource
import sys
import warnings
from multiprocessing import get_context
from pathlib import Path
from time import process_time

import numpy as np
import sympy as sp
from growth import diagnose
from panels import PANELS, inputs, params, prepare, tasks
from policies import POLICIES, Trial
from samples import HERE, fixed_terms, law

from beamfeat import BeamFeatRegressor, ExtrapolationWarning

sys.path.insert(0, str(HERE.parent))
with warnings.catch_warnings():
    from feynman_panel import _exact_form

ROOT = Path(os.environ.get("RUNS", HERE / "runs")) / "growth"


class Fixed(BeamFeatRegressor):
    def _search(self, *args):
        return self.shortlist


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()[:24]


def expression(eq):
    """Count nodes on the same unrounded wrapper expression as the earlier study."""
    offset = float(eq.intercept_)
    if eq.model_ is None:
        return sp.Float(offset, 17)
    weights = eq.coef_ / eq.scaler_.scale_
    expr = sp.Float(offset - float(np.sum(weights * eq.scaler_.mean_)), 17)
    for weight, feature in zip(weights, eq.to_sympy(), strict=True):
        if weight:
            expr += sp.Float(float(weight), 17) * feature
    return expr


def make_fit(task, state, X, y):
    _, name, _, setting = task
    if setting == "fixed":
        model = Fixed(selector=None, alpha=0, random_state=state)
        model.shortlist = fixed_terms(name)
    else:
        model = BeamFeatRegressor(random_state=state, **params(setting))
    start = process_time()
    model.fit(X, y)
    cpu = process_time() - start
    if setting != "fixed":
        assert all(not col["kept"] or col["screened"] for col in model.selection_report_)
    return model, cpu


def basis(trial, name, condition):
    records, cache = {}, {}
    for policy, drop in trial.drop.items():
        if drop not in cache:
            eq = trial.equations[drop]
            expr = expression(eq)
            exact = None
            if condition == "clean":
                expected = law(name, sp.symbols("x0:4"), sp)
                exact = bool(_exact_form(eq, [expected]))
            cache[drop] = dict(
                formula=str(expr),
                nodes=sum(1 for _ in sp.preorder_traversal(expr)),
                terms=len(eq.keep),
                exact=exact,
                removed=drop,
            )
        records[policy] = cache[drop]
    return records


def metrics(p, y, mean, sd):
    defined = np.isfinite(p)
    v = np.where(defined, p, mean)
    # Accumulate in extended precision before squaring extreme finite errors.
    residual = np.abs(np.longdouble(v) - y)
    sq = np.mean(residual**2)
    r2 = 1 - sq / np.var(np.longdouble(y))
    assert np.isfinite(float(r2)), "R² exceeds the report's float64 storage"
    severe = residual > 10 * sd
    material = severe & (residual > 0.01 * np.abs(y - mean))
    return dict(
        digest=digest(v),
        r2=float(r2),
        rmse=float(np.sqrt(sq)),
        nrmse=float(np.sqrt(sq) / sd),
        mae_sd=float(np.mean(residual) / sd),
        max_sd=float(residual.max() / sd),
        severe=int(sum(severe)),
        material=int(sum(material)),
        undefined=int(sum(~defined)),
    ), severe


def score(trial, X, y, train_mean, reference):
    pred, timing, route, warn, alarm = trial.predict(X)
    base = pred["original"]
    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter("always")
        ordinary = trial.model.predict(X)
    np.testing.assert_array_equal(base, ordinary)
    assert warn.any() == any(issubclass(w.category, ExtrapolationWarning) for w in notes)
    records = {}
    for k in POLICIES:
        values, severe = metrics(pred[k], y, train_mean, trial.sd)
        values.update(
            applied=int(route[k].sum()),
            predict=timing[k],
            changed=int(sum(~np.isclose(pred[k], base, rtol=1e-12, atol=0, equal_nan=True))),
        )
        if k == "original":
            cases = severe
            if reference:
                assert values["digest"] == reference["prediction"]
                assert np.isclose(values["r2"], reference["r2"])
        values.update(prevented=int(sum(cases & ~severe)), introduced=int(sum(~cases & severe)))
        records[k] = values
    masks = {"feature": warn, "alarm": alarm, "either": warn | alarm}
    detectors = {
        k: dict(flagged=int(mask.sum()), hits=int((mask & cases).sum())) for k, mask in masks.items()
    }
    return dict(n=len(y), tests=[digest(X), digest(y)], measures=records, detectors=detectors)


def evaluate(task):
    panel, name, rep, setting = task
    (X, y), views, state, condition, reference = inputs(task)
    model, cpu = make_fit(task, state, X, y)
    screen = repr(model.selection_report_)
    features = tuple(model.features_)
    trial = Trial(model, X, y)
    forms = basis(trial, name, condition)
    if reference:
        assert forms["original"]["formula"] == reference["formula"]
    result = dict(
        panel=panel,
        dataset=name,
        seed=rep,
        setting=setting,
        condition=condition,
        state=state,
        train=[digest(X), digest(y)],
        n=len(y),
        p=X.shape[1],
        sd=trial.sd,
        fit=cpu,
        scope=model.fdr_scope_,
        controlled=model.fdr_controlled_,
        screened=None if model.selection_result_ is None else int(model.selection_result_.n_selected),
        forms=forms,
        extra=trial.extra,
        features=model.formulas(),
        stress_sd=[float(v) if np.isfinite(v) else "overflow" for v in trial.stress_sd],
        losses=[dict(drop=d, loss=loss) for d, loss in trial.loss.items()],
        groups=trial.groups,
        views={},
    )
    for view, (Xt, yt) in views.items():
        if reference:
            # Compute the explanation from inputs alone, before using any test responses.
            result["trace"] = diagnose(model, X, y, Xt)
        result["views"][view] = score(trial, Xt, yt, float(y.mean()), reference)
    assert tuple(model.features_) == features and repr(model.selection_report_) == screen
    result["peak_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return result


def destination(job):
    return ROOT / job[0] / ("_".join(map(str, job[1:])) + ".json")


def run(job):
    logging.disable(logging.WARNING)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = evaluate(job)
    path = destination(job)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, sort_keys=True, allow_nan=False))
    tmp.replace(path)
    return job, round(result["fit"], 3)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panels", nargs="+", choices=PANELS)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    for panel in args.panels:
        (ROOT / panel).mkdir(exist_ok=True, parents=True)
        prepare(panel)
        pending = [job for job in tasks(panel) if not destination(job).exists()]
        np.random.default_rng(28721).shuffle(pending)
        print(panel, "pending", len(pending), flush=True)
        with get_context("fork").Pool(args.workers, maxtasksperchild=6) as pool:
            for j, result in enumerate(pool.imap_unordered(run, pending), 1):
                print(j, "of", len(pending), result, flush=True)


if __name__ == "__main__":
    main()
