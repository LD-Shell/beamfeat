"""Verify paired fits and full equation sizes, then write dataset and track summaries."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean, median
from time import process_time

from settings import OPTIONS

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "panel.jsonl.gz"


def packed_records():
    from factoring import factor, nodes, parse_formula

    raw = sorted((HERE / "raw").glob("*.json"))
    if len(raw) != 125 * len(OPTIONS):
        raise ValueError(f"Expected {125 * len(OPTIONS)} records, found {len(raw)}")
    for file in raw:
        row = json.loads(file.read_text())
        expr = parse_formula(row["formula"])
        start = process_time()
        simplified = factor(expr)
        row["factor_cpu_s"] = process_time() - start
        row["full_nodes"] = nodes(expr)
        row["factored_nodes"] = nodes(simplified)
        if row["factored_nodes"] < row["full_nodes"]:
            row["factored"] = str(simplified)
        yield row


def audit_formulas(rows):
    from factoring import factor, nodes, parse_formula, verify_factorization

    for row in rows:
        expr = parse_formula(row["formula"])
        short = factor(expr)
        assert nodes(expr) == row["full_nodes"]
        assert nodes(short) == row["factored_nodes"]
        if short != expr:
            assert row["factored"] == str(short)
            verify_factorization(expr, short)


def check_panel(rows):
    with gzip.open(HERE.parent / "fitted_frequency/validation.jsonl.gz", "rt") as f:
        reference = {(r["dataset"], r["seed"]): r for r in map(json.loads, f)}
    seen = {(r["dataset"], r["seed"], r["option"]) for r in rows}
    assert len(rows) == len(seen) == 125 * len(OPTIONS)
    assert seen == {(*key, option) for key in reference for option in OPTIONS}
    for r in rows:
        ref = reference[r["dataset"], r["seed"]]
        assert r["grid"] == ref["choices"]["base"]
        assert math.isclose(r["variance"], ref["test_var"], rel_tol=1e-12)
        assert math.isfinite(r["r2"]) and math.isclose(1 - r["mse"] / r["variance"], r["r2"], abs_tol=1e-10)
        assert 0 < r["factored_nodes"] <= r["full_nodes"] and r["nodes"] > 0
        assert r["formula"] and r["cpu_s"] > 0 and r["fit_s"] > 0
        assert r["terms"] <= r["screened"]
        if r["terms"] < r["screened"]:
            assert r["scope"] != "printed equation"
        if r["option"] == "base":
            base = ref["test"][str(r["grid"])]
            assert math.isclose(base["r2"], r["r2"], abs_tol=1e-9), r["dataset"]
            assert base["nodes"] == r["nodes"], r["dataset"]
        if r["choice"]:
            assert r["validation_n"] >= 10
            assert len(r["choice"]["positions"]) == r["terms"]
            assert r["terms"] <= r["stop"]
    print(len(rows), "paired records,", sum(r["nodes"] != r["full_nodes"] for r in rows), "rounding changes")
    print("Fit or prediction warnings", Counter(k for r in rows for k in r["warnings"]))
    print(
        "Factoring reduced",
        sum(r["factored_nodes"] < r["full_nodes"] for r in rows),
        "equations, median CPU seconds",
        median(r["factor_cpu_s"] for r in rows),
    )


def summarize(rows):
    split = {(r["dataset"], r["seed"], r["option"]): r for r in rows}
    names = sorted({r["dataset"] for r in rows})
    summary, details = [], []
    for fp in (False, True):
        track = "first-principles" if fp else "black-box"
        datasets = [name for name in names if name.startswith("first_principles_") == fp]
        assert len(datasets) == (13 if fp else 12)
        for option in OPTIONS:
            subset = [r for r in rows if r["dataset"] in datasets and r["option"] == option]
            results = []
            for dataset in datasets:
                trials = [r for r in subset if r["dataset"] == dataset]
                base = [split[dataset, r["seed"], "base"] for r in trials]
                assert len(trials) == 5
                values = {
                    k: median(r[k] for r in trials)
                    for k in ("r2", "nodes", "full_nodes", "factored_nodes", "terms", "fit_s", "cpu_s")
                }
                results.append(
                    dict(
                        track=track,
                        dataset=dataset,
                        setting=option,
                        **values,
                        delta_r2=values["r2"] - median(r["r2"] for r in base),
                        delta_nodes=values["full_nodes"] - median(r["full_nodes"] for r in base),
                        cpu_ratio=median(r["cpu_s"] / b["cpu_s"] for r, b in zip(trials, base)),
                        validation_choices=sum(r["choice"] is not None for r in trials),
                    )
                )
            details.extend(results)
            scores = [r["r2"] for r in results]
            if option == "base":
                reference = median(scores)
            stats = dict(
                track=track,
                setting=option,
                median_r2=median(scores),
                delta_r2=median(scores) - reference,
                mean_r2=mean(scores),
                median_paired_delta=median(r["delta_r2"] for r in results),
                rounded_nodes=median(r["nodes"] for r in results),
                full_nodes=median(r["full_nodes"] for r in results),
                factored_nodes=median(r["factored_nodes"] for r in results),
                smaller=sum(r["delta_nodes"] < 0 for r in results),
                gains=sum(r["delta_r2"] > 0.005 for r in results),
                losses=sum(r["delta_r2"] < -0.005 for r in results),
                cpu_s=median(r["cpu_s"] for r in results),
                cpu_ratio=median(r["cpu_ratio"] for r in results),
                validation_choices=sum(r["validation_choices"] for r in results),
            )
            summary.append(stats)
            print(track, option, *(round(v, 4) for v in list(stats.values())[2:]))
    for name, table in [("datasets", details), ("summary", summary)]:
        with (HERE / f"{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=table[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)


def recovery():
    rows = [json.loads(s) for s in (HERE / "recovery.jsonl").read_text().splitlines()]
    with gzip.open(HERE.parent / "fitted_frequency/comparison.jsonl.gz", "rt") as f:
        old = {
            r["item"]: r for r in map(json.loads, f) if r["config"] == "default" and r["study"] == "feynman"
        }
    for row in rows:
        default = row["results"]["base"]
        archived = old[row["item"]]
        assert default["exact"] == archived["exact"]
        assert math.isclose(default["score"], archived["score"], abs_tol=1e-9)
    assert len({r["item"] for r in rows}) == len(rows) == 60
    for option in OPTIONS:
        records = [r["results"][option] for r in rows]
        assert all(math.isfinite(r["score"]) for r in records)
        print(
            "Recovery",
            option,
            sum(r["exact"] is True for r in records),
            "of",
            sum(r["exact"] is not None for r in records),
            "checkable forms",
            "R² > 0.999",
            sum(r["solved"] for r in records),
            "different exact outcome",
            sum(r["exact"] != base["results"]["base"]["exact"] for r, base in zip(records, rows)),
        )


def nulls():
    with (HERE / "nulls.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 100 and {int(r["seed"]) for r in rows} == set(range(100))
    for option in OPTIONS:
        assert all(0 <= int(r[option + "_printed"]) <= int(r[option]) for r in rows)
        print("Null", option, sum(int(r[option]) > 0 for r in rows), "screens with discoveries")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--audit", action="store_true", help="verify every rewrite using SymPy")
    args = parser.parse_args()
    if args.pack:
        data = list(packed_records())
    else:
        with gzip.open(ARCHIVE, "rt") as f:
            data = list(map(json.loads, f))
    check_panel(data)
    if args.audit or args.pack:
        audit_formulas(data)
    recovery()
    nulls()
    summarize(data)
    if args.pack:
        content = "".join(json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n" for r in data)
        ARCHIVE.write_bytes(gzip.compress(content.encode(), mtime=0))
