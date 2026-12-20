"""Replay earlier failures, ambiguity controls and the paired trigonometric check."""

import argparse
import gzip
import json
import sys
import warnings
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from beamfeat import ExtrapolationPolicy

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "composite_growth"
sys.path.insert(0, str(PRIOR))
from panels import inputs, prepare  # noqa: E402
from run_growth import digest, make_fit, metrics  # noqa: E402


def repeat(record):
    panel, name, seed, setting = task = tuple(record[k] for k in ["panel", "dataset", "seed", "setting"])
    (X, y), tests, state, _, _ = inputs(task)
    assert [digest(X), digest(y)] == record["train"]
    assert state == record["state"]
    comparisons = [setting]
    if panel in ("real", "synthetic"):
        comparisons.append("A")
    result = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for label in comparisons:
            m, _ = make_fit((*task[:3], label), state, X, y)
            m.set_params(extrapolation=ExtrapolationPolicy("mask", max_exponent_shift=5))
            for view, (Xt, yt) in tests.items():
                r = m.extrapolation_report(Xt)
                masked = m.predict(Xt)
                assert np.array_equal(np.isnan(masked), r.flagged)
                measured, severe = metrics(r.raw, yt, y.mean(), y.std())
                old = record["views"][view]
                assert old["tests"] == [digest(Xt), digest(yt)]
                if label == setting:
                    assert measured["digest"] == old["measures"]["original"]["digest"]
                active = r.above_budget & ~r.undefined
                row = dict(
                    panel=panel,
                    dataset=name,
                    seed=seed,
                    setting=label,
                    view=view,
                    n=len(yt),
                    feature_hits=int((r.feature_warning & severe).sum()),
                    budget=int(active.sum()),
                    hits=int((active & severe).sum()),
                    extra=int((active & ~r.feature_warning & severe).sum()),
                    **measured,
                )
                if name == "ratio_products" and seed == 10:
                    # Illustrative domain diagnosis after prediction. This
                    # box cannot be used for fitting or scoring a decision.
                    i = int(np.argmax(np.abs(r.raw - yt)))
                    box = {
                        f"x{j}": (min(z.min(), Xt[i, j]), max(z.max(), Xt[i, j])) for j, z in enumerate(X.T)
                    }
                    audit = m.domain_report(X, bounds=box)
                    exponent = next(
                        e for t in audit.growth.terms for e in t.exponents if "x6" in e.expression
                    )
                    row.update(
                        worst=i,
                        prediction=r.raw[i],
                        shift=r.exponent_shift[i],
                        train_max=exponent.training_max,
                        train_box=exponent.reference_box[1],
                        test_box=exponent.bounds[1],
                        x6_only=dict(exponent.upper_by_input)["x6"],
                    )
                result.append(row)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    records = json.loads(gzip.decompress((PRIOR / "results.json.gz").read_bytes()))
    all_rows = []
    for panel in ["prior", "wide", "mechanism", "real", "synthetic"]:
        prepare(panel)
        jobs = [
            r
            for r in records
            if r["panel"] == panel and (panel not in ("real", "synthetic") or r["setting"] == "C")
        ]
        with get_context("fork").Pool(args.workers, maxtasksperchild=12) as pool:
            rows = [item for block in pool.map(repeat, jobs, chunksize=1) for item in block]
        all_rows.extend(rows)
        print(panel, len(rows), flush=True)
    pd.DataFrame(all_rows).to_csv(HERE / "earlier.csv", index=False, float_format="%.13g")
