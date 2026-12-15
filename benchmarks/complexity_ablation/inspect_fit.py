"""Refit a historical split and show search, screening and test failures."""

from __future__ import annotations

import argparse
import csv

import numpy as np
from historical import HERE, load, load_reference
from methods import StudyRegressor, settings
from sklearn.metrics import r2_score


def inspect(study, dataset, split):
    kind = "panel" if study == "panel" else "real"
    load_reference(kind)
    with (HERE / f"{kind}.csv").open() as f:
        previous = next(
            r
            for r in csv.DictReader(f)
            if (r["study"], r["dataset"], int(r["split"])) == (study, dataset, split)
        )
    for reserve, arms in ((False, "AEGJ"), (True, "BCD")):
        X, y, Xt, yt, params = load(study, dataset, split, reserve=reserve)
        cache = {}
        for arm in arms:
            model = StudyRegressor(**params, **settings(arm, len(y)))
            model.arm, model.cache = arm, cache
            model.fit(X, y)
            pred = model.predict(Xt)
            filled = np.where(np.isfinite(pred), pred, y.mean())
            residual = (filled - yt) ** 2
            score = r2_score(yt, filled)
            if arm in previous:
                np.testing.assert_allclose(score, float(previous[arm]), atol=1e-9, rtol=1e-9)
            worst = int(np.argmax(residual))
            share = residual[worst] / residual.sum() if residual.sum() else 0
            print(
                arm,
                dict(
                    r2=float(score),
                    screened=sum(r["screened"] for r in model.selection_report_ or []),
                    worst_row=worst,
                    share_of_squared_error=float(share),
                    undefined=int((~np.isfinite(pred)).sum()),
                ),
            )
            print(model.formulas())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study")
    parser.add_argument("dataset")
    parser.add_argument("split", type=int)
    args = parser.parse_args()
    inspect(args.study, args.dataset, args.split)
