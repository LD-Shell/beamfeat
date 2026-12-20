"""Paired accuracy for the paper's binary task, using only supported settings."""

from __future__ import annotations

import warnings
from time import process_time

import numpy as np
import sympy as sp
from paper_choices import ALL, ROOT, classifier_choices
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import KFold, train_test_split

import beamfeat

import sweep  # isort: skip

INDICES = ALL["trig" if sweep.VERSION == "091" else "shared"][0]


def logit(est):
    if est.model_ is None:
        return sp.Float(0 if not hasattr(est, "class_prior_") else est.class_prior_[1])
    coef = est.coef_.ravel() / est.scaler_.scale_
    offset = est.intercept_.item() - float(np.sum(coef * est.scaler_.mean_))
    expr = sp.Float(offset, 17)
    for c, term in zip(coef, est.to_sympy(), strict=True):
        if c != 0:
            expr += sp.Float(float(c), 17) * term
    return expr


def measure(X, y, train, valid, index, seed, final=False):
    params = sweep.GRID[index].copy()
    A, b, B, c = X[train], y[train], X[valid], y[valid]
    start = process_time()
    if params.get("categorical_columns") == "auto":
        params["categorical_columns"] = sweep.wrapper.category_columns(A) or None
    est = beamfeat.BeamFeatClassifier(**params, random_state=seed).fit(A, b)
    fit = process_time() - start
    start = process_time()
    pred = est.predict(B)
    accuracy = float(np.mean(pred == c))
    score = process_time() - start
    start = process_time()
    expr = logit(est)
    size = sweep.nodes(expr)
    export = process_time() - start
    row = dict(
        index=index,
        accuracy=accuracy,
        nodes=size,
        terms=len(est.features_),
        fit=fit,
        score=score,
        export=export,
        prediction=sweep.digest(pred),
    )
    if final:
        undefined = int((~np.isfinite(est.predict_proba(B)).all(axis=1)).sum())
        row.update(undefined=undefined, formula=str(expr))
    return row


def main():
    X, y = load_breast_cancer(return_X_y=True)
    path = ROOT / sweep.VERSION / "classification.json"
    path.parent.mkdir(exist_ok=True, parents=True)
    records = []
    partitions = [train_test_split(np.arange(len(y)), test_size=0.3, random_state=s) for s in range(5)]
    for seed, (train, test) in enumerate(partitions):
        folds = []
        for a, b in KFold(3).split(train):
            tr, va = train[a], train[b]
            aliases = sweep.aliases(X[tr])
            unique = sorted({aliases[i] for i in INDICES})
            fits = {str(i): measure(X, y, tr, va, i, seed) for i in unique}
            folds.append(dict(train=sweep.digest(tr), valid=sweep.digest(va), aliases=aliases, fits=fits))
        records.append(
            dict(
                seed=seed,
                train=sweep.digest(train),
                test=sweep.digest(test),
                cv=folds,
                choices=classifier_choices(folds, sweep.VERSION),
            )
        )
        print(sweep.VERSION, seed, "training complete", flush=True)
    sweep.dump(path.with_suffix(".choices.json"), records)
    for row, (train, test) in zip(records, partitions, strict=True):
        indices = sorted({r["index"] for r in row["choices"].values()})
        row["test_fits"] = [measure(X, y, train, test, i, row["seed"], True) for i in indices]
    sweep.dump(path, records)
    print(sweep.VERSION, "finished")


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()
