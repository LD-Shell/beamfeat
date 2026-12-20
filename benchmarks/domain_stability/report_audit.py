"""Compare predictions before and after reading reports on archived release splits."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import logging
import sys
import warnings
from multiprocessing import get_context
from pathlib import Path
from time import process_time

import numpy as np

from beamfeat import BeamFeatRegressor

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "presets"))
from evaluate import read  # noqa: E402
from historical_checks import data, digest, references  # noqa: E402


def run(job):
    (study, item), expected = job
    X, y, Xt, _, params, _ = data(study, item)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reg = BeamFeatRegressor(**params).fit(X, y)
        before = reg.predict(Xt)
        equation = reg.equation()
        assert digest(np.where(np.isfinite(before), before, y.mean()).tolist()) == expected
        names = reg._input_names(X, X.shape[1])
        # This is a sensitivity check. A rectangle can include infeasible inputs.
        box = dict(zip(names, zip(X.min(axis=0), X.max(axis=0))))
        start = process_time()
        plain = reg.domain_report(X)
        mid = process_time()
        checked = reg.domain_report(X, bounds=box)
        end = process_time()
        assert reg.equation() == equation == plain.equation == checked.equation
        assert np.array_equal(reg.predict(Xt), before, equal_nan=True)
        undefined_train = int(np.count_nonzero(~np.isfinite(reg.predict(X))))
        assert len(plain.restrictions) == len(checked.restrictions)
        assert all(r.observed_range is not None for r in plain.restrictions)
        assert all(r.status is None for r in plain.restrictions)
        assert all(r.n_violations is not None for r in plain.restrictions)
    return dict(
        study=study,
        item=item,
        predictions=expected,
        n=len(X),
        p=X.shape[1],
        restrictions=len(plain.restrictions),
        observed_violations=sum(r.n_violations for r in plain.restrictions),
        status=checked.status,
        box_violations=" | ".join(r.condition for r in checked.restrictions if r.status == "violation"),
        undefined_train=undefined_train,
        undefined_test=int(np.count_nonzero(~np.isfinite(before))),
        cpu=mid - start,
        box_cpu=end - mid,
    )


def pilot_replay():
    """Compare with A on both evaluation sets, retaining the original domain assumptions."""
    from pilot import LAWS, OPS, REAL, datasets, metrics, observed, simulated

    REAL.update(datasets())
    with gzip.open(ROOT / "paired.jsonl.gz", "rt") as source:
        for record in map(json.loads, source):
            family, seed = record["family"], record["seed"]
            samples, box = simulated(family, seed) if family in LAWS else observed(family, seed)
            (X, y), inside, outside = samples
            expected = record["fits"]["A"]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = BeamFeatRegressor(fitted_ops=OPS, random_state=seed).fit(X, y)
                rows = BeamFeatRegressor(random_state=seed)._split_rows(len(X)).search
                if box is None:
                    names = model._input_names(X, X.shape[1])
                    box = dict(zip(names, zip(X[rows].min(axis=0), X[rows].max(axis=0))))
                report = model.domain_report(X[rows], bounds=box)
                assert model.formulas() == expected["features"]
                for sample, part in [(inside, "inside"), (outside, "outside")]:
                    assert metrics(model, sample, y)["prediction"] == expected[part]["prediction"]
            yield dict(
                study=record["panel"],
                item=f"{family}:{seed}",
                restrictions=len(report.restrictions),
                status=report.status,
                observed_violations=sum(r.n_violations for r in report.restrictions),
            )


def write(name, rows):
    with (ROOT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r["study"], r["item"])))


def jobs():
    refs = references(False)
    archived = {
        (r["study"].split("_")[0], f"{r['family']}:{r['split']}"): r["prediction"]
        for r in read("release")
        if r["id"] == "default"
    }
    assert set(archived) == set(refs)
    queue = list(archived.items())
    np.random.default_rng(442187).shuffle(queue)
    return queue


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    logging.getLogger("beamfeat").setLevel(logging.ERROR)
    if args.pilot:
        write("report_pilot.csv", list(pilot_replay()))
        raise SystemExit
    tasks = jobs()
    with get_context("fork").Pool(args.workers, maxtasksperchild=35) as pool:
        result = []
        for i, row in enumerate(pool.imap_unordered(run, tasks), 1):
            result.append(row)
            if i % 50 == 0:
                print(i, "of", len(tasks), flush=True)
    write("report_audit.csv", result)
