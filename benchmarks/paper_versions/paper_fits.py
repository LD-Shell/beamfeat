"""Evaluate the release grids on the paper's regression datasets."""

from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold, train_test_split

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / p) for p in ("srbench_versions", "backward_elimination")]
import run as reference  # noqa: E402
import sweep  # noqa: E402

STUDIES = ("wide", "suite", "independent", "feynman")
SEEDS = {}
TOKENS = {}
EXPECTED = {}
H = reference.harness
ROOT = sweep.ROOT


def sources(study):
    if study == "suite":
        for name, (X, y, tokens, kind) in H.suite_datasets().items():
            if kind == "regression":
                yield name, X, y, tokens
    elif study == "feynman":
        import feynman_panel

        for name, *_ in feynman_panel.equations():
            draws = [H.feynman_data(name, rep) for rep in range(5)]
            EXPECTED["feynman_" + name] = draws[0][4]
            X = np.vstack([a for tr, _, te, _, _ in draws for a in (tr, te)])
            y = np.concatenate([a for _, tr, _, te, _ in draws for a in (tr, te)])
            yield name, X, y, None
    else:
        reference.tasks(study)
        data = reference.WIDE if study == "wide" else reference.INDEPENDENT
        for name, (X, y, tokens) in data.items():
            yield name, X, y, tokens


def rows(study, n, rep):
    if study == "feynman":
        return np.split(np.arange(rep * 1000, (rep + 1) * 1000), 2)
    fraction = 0.3 if study == "suite" else 0.25
    return train_test_split(np.arange(n), test_size=fraction, random_state=rep)


def plan(study):
    parts, tasks, hashes = [], [], {}
    for name, X, y, tokens in sources(study):
        key = study + "_" + name
        sweep.DATA[key] = X, y, [f"x{i}" for i in range(X.shape[1])]
        TOKENS[key] = tokens
        hashes[key] = [sweep.digest(X), sweep.digest(y)]
        for rep in range(5):
            train, test = rows(study, len(y), rep)
            SEEDS[key, rep] = state = rep if study == "suite" else 0
            folds = [(train[a], train[b]) for a, b in KFold(3).split(train)]
            sweep.PARTS[key, rep] = [*folds, (train, test)]
            inner = []
            for f, (tr, va) in enumerate(folds):
                aliases = sweep.aliases(X[tr])
                tasks.extend((key, rep, f, i) for i in sorted(set(aliases)))
                inner.append(dict(train=sweep.digest(tr), valid=sweep.digest(va), alias=aliases))
            parts.append(
                dict(
                    dataset=key,
                    seed=rep,
                    state=state,
                    n=len(train),
                    p=X.shape[1],
                    test_n=len(test),
                    train=sweep.digest(train),
                    test=sweep.digest(test),
                    folds=inner,
                )
            )
    assert len(hashes) == dict(suite=24, independent=9, wide=9, feynman=12)[study]
    meta = dict(version=sweep.beamfeat.__version__, grid=sweep.GRID, hashes=hashes, partitions=parts)
    path = ROOT / f"{study}.json"
    if path.exists():
        assert json.loads(path.read_bytes()) == json.loads(json.dumps(meta))
    else:
        sweep.dump(path, meta)
    return tasks


def diagnostics(key, model):
    import feynman_panel
    import run_benchmarks

    assert all(not r["kept"] or r["screened"] for r in model.selection_report_)
    terms = model.formulas()
    expected = EXPECTED.get(key)
    tokens = TOKENS[key]
    return dict(
        recovered=run_benchmarks._recovered(terms, tokens),
        false_rate=run_benchmarks._false_feature_rate(terms, tokens),
        exact=None if expected is None else bool(feynman_panel._exact_form(model, expected)),
        screened=int(model.selection_result_.n_selected),
    )


def fit(task):
    key, rep, _, _ = task
    return sweep.measure(task, estimator_seed=SEEDS[key, rep], audit=lambda model: diagnostics(key, model))


def refits(study):
    path = ROOT.parent / f"choices_{study}.json"
    decisions = json.loads(path.read_bytes())[sweep.VERSION]
    tasks = []
    for key, reps in decisions.items():
        for rep, choices in reps.items():
            indices = {c["index"] for c in choices.values()}
            tasks.extend((key, int(rep), -1, i) for i in sorted(indices))
    return tasks


def run(studies, workers, final=False, shard=None):
    (ROOT / ("test" if final else "cv")).mkdir(parents=True, exist_ok=True)
    tasks = []
    for study in studies:
        train = plan(study)
        tasks.extend(refits(study) if final else train)
    np.random.default_rng(5853).shuffle(tasks)
    tasks.sort(key=lambda t: -sweep.DATA[t[0]][0].size)
    if shard:
        k, n = map(int, shard.split("/"))
        assert 1 <= k <= n
        tasks = tasks[k - 1 :: n]
    pending = [task for task in tasks if not sweep.path_for(task).exists()]
    print(sweep.VERSION, len(pending), "of", len(tasks), "pending", flush=True)
    if not pending:
        return
    with get_context("fork").Pool(workers, maxtasksperchild=1 if final else 12) as pool:
        for i, (task, cpu) in enumerate(pool.imap_unordered(fit, pending), 1):
            if i < 10 or i % 10 == 0 or i == len(pending):
                print(i, "of", len(pending), task, round(cpu, 3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", nargs="+", choices=STUDIES)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--shard")
    args = parser.parse_args()
    run(args.study, args.workers, args.final, args.shard)
