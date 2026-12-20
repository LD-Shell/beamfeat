"""Replay training-only scores for B, C and D and compare their gains to test gains."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import warnings
from collections import defaultdict
from multiprocessing import get_context
from statistics import mean, median

import numpy as np
from design import data, jobs, key
from methods import fit_arm
from report import HERE, load_stage, write

STAGES = ("development", "validation", "final")
OUT = HERE / "scores"


def replay(job):
    file = OUT / f"{key(job)}.json"
    if file.exists():
        return file.name
    X, y, _, _, seed, _, _ = data(job)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = fit_arm("D", X, y, seed)
    report = fit.equation_validation_
    result = dict(features=fit.formulas(), choice=None, prefix=None, trials=0)
    if report:
        prefixes = report["prefixes"]
        best = max(r["r2"] for r in prefixes)
        prefix = min(
            (r for r in prefixes if r["r2"] >= best - fit.equation_tolerance),
            key=lambda r: (r["nodes"], -r["r2"], r["positions"]),
        )
        result.update(
            choice=report["choice"]["positions"],
            prefix=prefix["positions"],
            trials=len(report["trials"]),
            prefixes=len(prefixes),
            B=prefixes[-1]["r2"] if np.isfinite(prefixes[-1]["r2"]) else None,
            C=prefix["r2"],
            D=report["choice"]["r2"],
        )
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False, default=lambda x: x.item()))
    tmp.replace(file)
    return file.name


def scores():
    for stage in STAGES:
        for row in load_stage(stage, False):
            result = json.loads((OUT / f"{key(row)}.json").read_text())
            assert result["features"] == row["D"]["features"]
            assert result["choice"] == row["D"]["choice"]
            assert result["prefix"] == row["C"]["choice"]
            if not result["trials"]:
                assert row["C"]["prediction"] == row["D"]["prediction"]
                continue
            for before, after in ("BC", "CD"):
                if before == "B" and (result["prefixes"] != row["B"]["terms"] or result["B"] is None):
                    continue
                yield dict(
                    case=key(row),
                    stage=stage,
                    contrast=f"{after}-{before}",
                    validation_rows=row["D"]["reserved"],
                    trials=result["trials"] if after == "D" else result["prefixes"],
                    before=result[before],
                    after=result[after],
                    changed=row[after]["features"] != row[before]["features"],
                    inner_gain=result[after] - result[before],
                    test_gain=row[after]["r2"] - row[before]["r2"],
                )


def summary(rows):
    groups = defaultdict(list)
    for r in rows:
        if r["changed"] != "True":
            continue
        gain = float(r["inner_gain"])
        kind = "higher" if gain > 0 else "lower_or_equal"
        for group in ("changed", kind):
            groups[r["stage"], r["contrast"], group].append(r)
    for (stage, pair, group), subset in groups.items():
        test = [float(r["test_gain"]) for r in subset]
        yield dict(
            stage=stage,
            contrast=pair,
            validation=group,
            splits=len(subset),
            median_trials=median(int(r["trials"]) for r in subset),
            mean_inner_gain=mean(float(r["inner_gain"]) for r in subset),
            mean_test_gain=mean(test),
            median_test_gain=median(test),
            losses=sum(v < -0.005 for v in test),
            gains=sum(v > 0.005 for v in test),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    if args.run:
        logging.getLogger("beamfeat").setLevel(logging.ERROR)
        OUT.mkdir(exist_ok=True)
        cases = [j for stage in STAGES for j in jobs(stage)]
        cases.sort(key=lambda j: -j["n"] * j["p"])
        with get_context("fork").Pool(args.workers, maxtasksperchild=50) as pool:
            for file in pool.imap_unordered(replay, cases):
                print(file, flush=True)
    archive = HERE / "selection_scores.csv"
    if args.pack:
        write(archive, list(scores()))
    if args.pack or not args.run:
        with archive.open() as f:
            write(HERE / "selection_summary.csv", list(summary(csv.DictReader(f))))
