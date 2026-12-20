"""Fit four paired models per split and verify the original screen each time."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sys
import warnings
from multiprocessing import get_context
from pathlib import Path
from time import process_time

import numpy as np
import sympy as sp
from design import CLIP, HERE, RULES, law, null, synthetic, tasks

from beamfeat import BeamFeatRegressor, ExtrapolationPolicy
from beamfeat.search import DEFAULT_FITTED

sys.path[:0] = [str(HERE.parent), str(HERE.parent / "composite_growth")]
from feynman_panel import _exact_form  # noqa: E402
from samples import load_real, real_split  # noqa: E402

ROOT = Path(os.environ.get("RUNS", HERE / "runs"))
REAL_DATA = {}
COST = 0.002


def signature(X):
    return hashlib.sha256(np.ascontiguousarray(X).tobytes()).hexdigest()[:24]


def prepare(task):
    panel, name, seed, setting = task
    state = 41381 + seed
    kwargs = dict(random_state=state)
    if setting == "trig3":
        kwargs.update(max_depth=3, beam_width=50, fitted_ops=DEFAULT_FITTED + ("sin_scaled", "cos_scaled"))
    elif setting == "compact":
        kwargs["beam_width"] = 25
    elif setting == "minimal":
        kwargs.update(node_penalty=0.0003, beam_penalty=0.005)
    elif setting != "balanced":
        raise ValueError(f"Unknown setting: {setting}")
    if panel == "synthetic":
        result = synthetic(name, seed)
    elif panel == "null":
        result = null(seed)
    else:
        train, tests, _ = real_split(REAL_DATA, name, seed)
        X = train[0]
        rows = BeamFeatRegressor(**kwargs)._split_rows(len(X))
        search = X[rows.search]
        pad = 0.1 * np.ptp(search, axis=0)
        bounds = {
            f"x{j}": v for j, v in enumerate(zip(search.min(0) - pad, search.max(0) + pad, strict=True))
        }
        result = train, tests, bounds, True
    return kwargs, *result


def penalty(rule, box):
    if rule == "original":
        return None
    try:
        from beamfeat import GrowthPenalty
    except ImportError as exc:
        raise RuntimeError(
            "Reproducing the growth_penalty arms requires source revision 28d876c "
            "(see benchmarks/operating_bounds/REPRODUCE.md)."
        ) from exc
    composition = COST if rule in ("composition", "combined") else 0.0
    interval = COST if rule in ("interval", "combined") else 0.0
    return GrowthPenalty(composition, interval, box if interval else None)


def stats(y, yq, raw):
    defined = np.isfinite(raw)
    scored = np.where(defined, raw, y.mean())
    error = np.abs(np.longdouble(scored) - yq)
    severe = error > 10 * y.std()
    mse = (error**2).mean()
    score = 1 - mse / np.var(np.longdouble(yq))
    return dict(
        prediction=signature(raw),
        undefined=int((~defined).sum()),
        severe=int(severe.sum()),
        r2=float(score),
        nrmse=float(np.sqrt(mse) / y.std()),
        mae_sd=float(error.mean() / y.std()),
        max_sd=float(error.max() / y.std()),
    ), severe


def audit(model, Xq, yq, raw, y, severe, box, limits):
    # Set prediction rules after fit. No held-out response enters a decision.
    controls = {
        "feature": ExtrapolationPolicy("mask"),
        "shift": ExtrapolationPolicy("mask", max_exponent_shift=5),
        "input": ExtrapolationPolicy("mask", input_bounds=box),
    }
    result = {}
    for k, control in controls.items():
        model.set_params(extrapolation=control)
        info = model.extrapolation_report(Xq)
        np.testing.assert_array_equal(info.raw, raw)
        masked = model.predict(Xq)
        keep = ~info.flagged
        np.testing.assert_array_equal(masked[keep], raw[keep])
        assert np.isnan(masked[~keep]).all()
        error = np.longdouble(raw[keep]) - yq[keep]
        result[k] = dict(
            accepted=int(keep.sum()),
            missed=int(severe[keep].sum()),
            sum_sq=float(np.sum((error / y.std()) ** 2)),
        )
    if limits is not None:
        model.set_params(extrapolation=ExtrapolationPolicy("clip", output_bounds=limits))
        pred = model.predict(Xq)
        np.testing.assert_array_equal(pred, np.clip(raw, *limits))
        result["clip"] = stats(y, yq, pred)[0]
    model.set_params(extrapolation="warn")
    return result


def fit(task, rule, data):
    panel, name, seed, setting = task
    kwargs, (X, y), views, box, noisy = data
    model = BeamFeatRegressor(**kwargs, growth_penalty=penalty(rule, box))
    start = process_time()
    model.fit(X, y)
    fit_time = process_time() - start
    screen = [{k: v for k, v in r.items() if k != "kept"} for r in model.selection_report_ or []]
    assert all(r["screened"] or not r["kept"] for r in model.selection_report_ or [])
    exact = None if noisy else bool(_exact_form(model, [law(name, sp.symbols("x0:4"), sp)]))
    record = dict(
        rule=rule,
        fit=fit_time,
        screen=signature(json.dumps(screen, sort_keys=True, default=float).encode()),
        screened=sum(int(r["screened"]) for r in screen),
        scope=model.fdr_scope_,
        controlled=model.fdr_controlled_,
        nodes=model.equation_nodes_,
        terms=len(model.features_),
        exact=exact,
        formula=model.formulas(),
        costs=len(model.growth_penalties_),
        positive=sum(int(row["cost"] > 0) for row in model.growth_penalties_),
        tests={},
    )
    if rule == "original":
        start = process_time()
        report = model.domain_report(X, bounds=box)
        record.update(
            report=process_time() - start,
            status=report.status,
            enclosed=report.growth.prediction_bounds is not None,
        )
    for view, (Xq, yq) in views.items():
        start = process_time()
        raw = model.predict(Xq)
        cpu = process_time() - start
        metrics, severe = stats(y, yq, raw)
        if rule == "original":
            metrics["policy"] = audit(model, Xq, yq, raw, y, severe, box, CLIP.get(name))
        record["tests"][view] = dict(**metrics, predict=cpu)
    record["rss"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return record


def evaluate(task):
    kwargs, train, views, box, noisy = data = prepare(task)
    # Rotate execution order to avoid systematically assigning warm-up to Original.
    order = list(RULES)
    np.random.default_rng([54123, task[2]]).shuffle(order)
    models = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for rule in order:
            models[rule] = fit(task, rule, data)
    assert len({r["screen"] for r in models.values()}) == 1
    return dict(
        task=task,
        state=kwargs["random_state"],
        train=list(map(signature, train)),
        tests={v: list(map(signature, d)) for v, d in views.items()},
        n=len(train[1]),
        noisy=noisy,
        rows={k: len(y) for k, (_, y) in views.items()},
        models=models,
    )


def destination(task):
    return ROOT / ("_".join(map(str, task)) + ".json")


def run(task):
    value = evaluate(task)
    dst = destination(task)
    tmp = dst.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False, sort_keys=True))
    tmp.replace(dst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    REAL_DATA.update(load_real())
    jobs = [t for t in tasks() if not destination(t).exists()]
    np.random.default_rng(483944).shuffle(jobs)
    with get_context("fork").Pool(args.workers, maxtasksperchild=12) as pool:
        for i, _ in enumerate(pool.imap_unordered(run, jobs), 1):
            if i % 25 == 0 or i == len(jobs):
                print(i, "of", len(jobs), flush=True)
