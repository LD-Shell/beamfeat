"""Fit eligible configurations once and lock each split's choices before testing."""

from __future__ import annotations

import argparse
import json
import resource
import warnings
from collections import Counter
from multiprocessing import get_context
from time import perf_counter, process_time

import numpy as np
from inputs import STUDIES, folds
from size_rules import candidates, select, summarize_folds
from sklearn.base import clone
from sklearn.metrics import r2_score

import paper_fits  # isort: skip
import sweep  # isort: skip
from paper_choices import locked  # isort: skip

ROOT = sweep.ROOT / "refits"


def prepare(study):
    if sweep.VERSION != "091":
        raise ValueError("Use the 0.9.1.dev0 source snapshot")
    if study == "srbench":
        sweep.plan()
        path = sweep.ROOT / "plan.json"
    else:
        paper_fits.plan(study)
        path = sweep.ROOT / f"{study}.json"
    plan = json.loads(path.read_bytes())
    metadata, training = folds(study)
    assert plan == dict(metadata, partitions=[part for part, _ in training])
    jobs = []
    for part, cv in training:
        summary = summarize_folds(part, cv)
        jobs.append((study, part["dataset"], part["seed"], part.get("state", part["seed"]), summary))
    return jobs


def fit_candidates(X, y, state, summary, order_seed):
    aliases = sweep.aliases(X)
    indices = candidates(summary, aliases)
    np.random.default_rng(order_seed).shuffle(indices)
    models, fits = {}, {}
    for i in indices:
        model = clone(sweep.wrapper.est).set_params(**sweep.GRID[i], random_state=state)
        with warnings.catch_warnings(record=True) as notes:
            warnings.simplefilter("always")
            start, wall = process_time(), perf_counter()
            model.fit(X, y)
            fit, elapsed = process_time() - start, perf_counter() - wall
            start = process_time()
            expr = sweep.equation(model)
            count = sweep.nodes(expr)
            export = process_time() - start
        assert all(not r["kept"] or r["screened"] for r in model.selection_report_)
        models[i] = model
        fits[i] = dict(
            index=i,
            fit=fit,
            wall=elapsed,
            export=export,
            nodes=count,
            terms=len(model.features_),
            formula=str(expr),
            warnings=dict(Counter(w.category.__name__ for w in notes)),
        )
    sizes = {i: fit["nodes"] for i, fit in fits.items()}
    picks = select(summary, aliases, sizes)
    return models, fits, dict(aliases=aliases, nodes={str(i): n for i, n in sizes.items()}, picks=picks)


def evaluate(study, key, model, X, y):
    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter("always")
        raw = sweep.beamfeat.BeamFeatRegressor.predict(model, X)
        pred = np.where(np.isfinite(raw), raw, model.y_mean_)
        times = []
        for _ in range(5):
            start = process_time()
            check = model.predict(X)
            times.append(process_time() - start)
            np.testing.assert_array_equal(pred, check)
        r2 = float(r2_score(y, pred))
        assert np.isfinite(r2)
    result = dict(
        prediction=sweep.digest(pred),
        r2=r2,
        rmse=float(np.sqrt(np.mean((pred - y) ** 2))),
        mae=float(np.mean(np.abs(pred - y))),
        test_sd=float(np.std(y)),
        predict_ms=float(np.median(times)) * 1000,
        undefined=int((~np.isfinite(raw)).sum()),
        warnings=dict(Counter(w.category.__name__ for w in notes)),
        selected=model.formulas(),
        scope=model.fdr_scope_,
        controlled=None if model.fdr_controlled_ is None else bool(model.fdr_controlled_),
    )
    if study != "srbench":
        result.update(paper_fits.diagnostics(key, model))
    return result


def path_for(task):
    study, name, rep, *_ = task
    return ROOT / study / f"{name}_{rep}.json"


def run_split(task):
    study, key, rep, state, summary = task
    dest = path_for(task)
    X, y, _ = sweep.DATA[key]
    train, test = sweep.PARTS[key, rep][-1]
    assert not np.intersect1d(train, test).size
    models, fits, decision = fit_candidates(X[train], y[train], state, summary, [7843, rep])
    locked(dest.with_suffix(".choices.json"), decision)
    winners = {decision["aliases"][i] for i in decision["picks"].values()}
    scored = {str(i): evaluate(study, key, models[i], X[test], y[test]) for i in sorted(winners)}
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    sweep.dump(
        dest,
        dict(
            study=study,
            dataset=key,
            seed=rep,
            state=state,
            decision=decision,
            refits=[fits[i] for i in sorted(fits)],
            results=scored,
            peak_mib=peak,
        ),
    )
    return key, rep, len(fits), len(scored), round(sum(r["fit"] for r in fits.values()), 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studies", nargs="+", choices=STUDIES)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    jobs = []
    # The SRBench loader checks the size of its dataset registry.
    for study in sorted(set(args.studies), key=lambda s: (s != "srbench", s)):
        (ROOT / study).mkdir(exist_ok=True, parents=True)
        jobs.extend(prepare(study))
    pending = [t for t in jobs if not path_for(t).exists()]
    pending.sort(key=lambda t: -sweep.DATA[t[1]][0].size)
    print(len(pending), "of", len(jobs), "splits pending", flush=True)
    with get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
        for i, outcome in enumerate(pool.imap_unordered(run_split, pending), 1):
            print(i, "of", len(pending), *outcome, flush=True)


if __name__ == "__main__":
    main()
