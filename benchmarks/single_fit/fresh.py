"""Train in isolation, save the decisions, then score one independent split."""

from __future__ import annotations

import argparse
import fcntl
import json
import resource
from multiprocessing import get_context
from time import process_time

import numpy as np
from historical import fit, harness, sweep
from panels_single import STAGES, cases, real_data, response, split
from settings import OLD_IDS, SETTINGS, params
from sklearn.metrics import r2_score

from paper_choices import TRIG, locked  # isort: skip
from selection import SHARED, select  # isort: skip

ROOT = sweep.ROOT / "fresh"
DATA = {}
RULES = {"shared": (SHARED, False), "trig": (TRIG, False), "fold": (TRIG, True)}


def train_folds(X, y, cv, state):
    """Keep the nominal grid order, independently aliasing each fit."""
    folds, rows = {}, {}
    for j, (a, b) in enumerate(cv):
        assert not np.intersect1d(a, b).size
        alias = sweep.aliases(X[a])[: 6 if sweep.VERSION == "090" else 12]
        folds[j] = dict(alias=alias, train=sweep.digest(a), valid=sweep.digest(b))
        ids = SHARED if sweep.VERSION == "090" else TRIG
        for i in sorted({alias[t] for t in ids}):
            model, m = fit(X[a], y[a], state, sweep.GRID[i])
            start = process_time()
            pred = model.predict(X[b])
            r2 = float(r2_score(y[b], pred))
            score = process_time() - start
            assert np.isfinite(r2)
            rows[j, i] = dict(
                fold=j,
                index=i,
                r2=r2,
                score=score,
                fit=m["fit"],
                export=m["export"],
                nodes=m["nodes"],
                terms=m["terms"],
                prediction=sweep.digest(pred),
            )
    picks = {}
    for label, (ids, small) in RULES.items():
        if sweep.VERSION == "090" and label != "shared":
            continue
        records = [{k: rows[j, f["alias"][k]] for k in ids} for j, f in folds.items()]
        index, score = select(records, ids, small)
        used = [rows[j, i] for j, f in folds.items() for i in sorted({f["alias"][k] for k in ids})]
        picks[label] = dict(
            index=index,
            cv_r2=score,
            fits=len(used),
            tune=sum(r["fit"] + r["score"] + (r["export"] if small else 0) for r in used),
        )
    return dict(folds=list(folds.values()), cv=list(rows.values()), picks=picks)


def train(stage, X, y, cv, state):
    new = sweep.VERSION == "091"
    decision = train_folds(X, y, cv, state) if stage in ("final", "controls") else {}
    aliases = sweep.aliases(X)
    config = {k: params(k) for k in SETTINGS} if new else {}
    labels = {}
    for method, pick in decision.get("picks", {}).items():
        i = aliases[pick["index"]]
        label = OLD_IDS[i] if new and i in OLD_IDS else "grid_" + str(i)
        labels[method] = label
        config.setdefault(label, sweep.GRID[i])
    order = sorted(config)
    np.random.default_rng(state + 1480).shuffle(order)
    models, details = {}, {}
    for label in order:
        models[label], details[label] = fit(X, y, state, config[label])
    if "trig" in labels:
        score, fold = labels["trig"], labels["fold"]
        labels["two"] = min((score, fold), key=lambda k: details[k]["nodes"])
    decision.update(labels=labels, aliases=aliases, nodes={k: d["nodes"] for k, d in details.items()})
    return models, details, decision


def result_path(stage, name, rep):
    return ROOT / stage / f"{name}_{rep}.json"


def run(job):
    stage, name, rep = job
    X, y, Xt, yt, cv, info = split(stage, name, rep, DATA)
    models, details, decision = train(stage, X, y, cv, info["state"])
    path = result_path(*job)
    # Neither scoring nor recovery has access to a choice until this file is locked.
    snapshot = {k: decision[k] for k in ("labels", "aliases", "nodes")}
    snapshot["indices"] = {k: v["index"] for k, v in decision.get("picks", {}).items()}
    locked(path.with_suffix(".choices.json"), snapshot)
    for label, model in models.items():
        test = harness.evaluate("srbench", name, model, Xt, yt)
        if info["condition"] == "clean":
            import feynman_panel
            import sympy as sp

            expected = response(name, sp.symbols("x0:4"), sp)
            test["exact"] = bool(feynman_panel._exact_form(model, [expected]))
        details[label].update(test)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    sweep.dump(
        path,
        dict(
            stage=stage,
            dataset=name,
            seed=rep,
            version=sweep.VERSION,
            **info,
            digests=[sweep.digest(x) for x in (X, y, Xt, yt)],
            decision=decision,
            models=details,
            peak_mib=peak,
        ),
    )
    return name, rep, len(details), round(sum(r["fit"] for r in details.values()), 2)


def resume(job):
    # Multiple Linux pools can finish the same stage as CPUs become available.
    path = result_path(*job)
    with path.with_suffix(".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if path.exists():
            return job[1], job[2], "saved"
        return run(job)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--small-first", action="store_true")
    args = p.parse_args()
    if args.stage in ("final", "controls"):
        nominations = json.loads((sweep.ROOT.parent / "nominations.json").read_bytes())
        assert set(nominations["choices"]) == {"balanced", "compact", "minimal"}
    elif sweep.VERSION != "091":
        raise ValueError("Run development and validation on 0.9.1")
    (ROOT / args.stage).mkdir(exist_ok=True, parents=True)
    DATA.update(real_data(args.stage))
    jobs = [
        (args.stage, name, rep)
        for name, rep in cases(args.stage)
        if not result_path(args.stage, name, rep).exists()
    ]
    jobs.sort(key=lambda j: -split(*j, DATA)[0].size)
    if args.small_first:
        jobs.reverse()
    print("pending", len(jobs), flush=True)
    with get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
        for i, result in enumerate(pool.imap_unordered(resume, jobs), 1):
            print(i, "of", len(jobs), *result, flush=True)


if __name__ == "__main__":
    main()
