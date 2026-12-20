"""Validate complete panels and summarize raw results or compressed records."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean, median, stdev

HERE = Path(__file__).resolve().parent
OPTIONS = ("default", "alpha", "frequency", "frequency_alpha")


def records(panel):
    raw = HERE / panel
    if raw.is_dir() and any(raw.iterdir()):
        if panel == "comparison":
            return [
                r for p in sorted(raw.glob("*.jsonl")) for r in map(json.loads, p.read_text().splitlines())
            ]
        return [json.loads(p.read_text()) for p in sorted(raw.glob("*.json"))]
    with gzip.open(HERE / (panel + ".jsonl.gz"), "rt") as stream:
        return list(map(json.loads, stream))


def archive(panel, rows):
    payload = "".join(json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n" for r in rows)
    (HERE / (panel + ".jsonl.gz")).write_bytes(gzip.compress(payload.encode(), mtime=0))


def comparison(pack):
    previous = HERE.parent / "release_comparison/results"
    old = {
        (r["study"], r["item"]): r
        for p in previous.glob("*_0.9.0_*.jsonl")
        for r in map(json.loads, p.read_text().splitlines())
        if r["config"] == "gaps"
    }
    rows = records("comparison")
    assert len(old) == 1430 and len(rows) == 4 * len(old)
    assert all("error" not in r and "skipped" not in r for r in rows)
    data = {(r["study"], r["item"], r["config"]): r for r in rows}
    assert set(data) == {(*key, config) for key in old for config in OPTIONS}
    print(
        "Changed formulas", sum(data[key + ("default",)]["formulas"] != old[key]["formulas"] for key in old)
    )
    shared = {
        (r["study"], r["item"], r["config"]): r["score"]
        for r in json.loads((HERE / "common.json").read_text())
    }
    for key, r in data.items():
        if r["score"] is None or not math.isfinite(r["score"]):
            r["score"] = None
            assert key in shared
    if pack:
        archive("comparison", [data[k] for k in sorted(data)])
    for key, score in shared.items():
        data[key]["score"] = score
    for config in OPTIONS:
        print(config)
        for study in ("designs", "stress", "feynman", "junk", "suite", "highdim"):
            subset = [r for r in rows if r["config"] == config and r["study"] == study]
            if study == "designs":
                subset = [r for r in subset if r["item"].startswith("null_")]
            print(
                study,
                len(subset),
                "mean",
                round(mean(r["score"] for r in subset), 5),
                "mean terms",
                round(mean(r["printed"] for r in subset), 3),
                "nonempty",
                sum(bool(r["printed"]) for r in subset),
                "exact",
                sum(r.get("exact") is True for r in subset),
                "junk",
                sum(r.get("junk_equation") is True for r in subset),
            )
        real = ["diabetes", "breast_cancer", "mpg", "diamonds", "penguins", "tips", "california_housing"]
        panel = [
            r
            for r in rows
            if r["config"] == config
            and (r["study"] == "highdim" or (r["study"] == "suite" and r["item"].split(":")[0] in real))
        ]
        assert len(panel) == 60
        print("12 real datasets", mean(r["score"] for r in panel), mean(r["printed"] for r in panel))


def check_split(r):
    """Check the recorded choices independently of the runner and test scores."""
    grids = {"base": list(range(6)), "frequency": list(range(8)), "probe": [*range(6), 8, 9]}
    folds = r["folds"]
    assert len(folds) == (2 if r["dataset"] == "first_principles_kepler" else 3)
    assert all(len(f) == 10 for f in folds)
    assert all(math.isfinite(c["r2"]) and c["size"] >= 0 for f in folds for c in f)
    assert set(r["choices"]) == set(grids) | {g + "_1se" for g in grids}
    for grid, indices in grids.items():
        scores = {i: [f[i]["r2"] for f in folds] for i in indices}
        avg = {i: mean(scores[i]) for i in indices}
        best = r["choices"][grid]
        assert best == max(indices, key=avg.get)
        cutoff = avg[best] - stdev(scores[best]) / math.sqrt(len(folds))
        eligible = [i for i in indices if avg[i] >= cutoff]
        sizes = {i: sum(f[i]["size"] for f in folds) for i in eligible}
        assert r["choices"][grid + "_1se"] == min(eligible, key=lambda i: (sizes[i], -avg[i]))
    assert set(r["test"]) == {str(i) for i in r["choices"].values()}
    assert r["test_var"] > 0 and math.isfinite(r["test_var"])
    for result in r["test"].values():
        assert result["nodes"] > 0 and result["formula"]
        assert math.isfinite(result["r2"]) and result["mse"] >= 0
        assert math.isclose(1 - result["mse"] / r["test_var"], result["r2"], abs_tol=1e-10)


def validation(pack):
    rows = records("validation")
    assert len(rows) == len({(r["dataset"], r["seed"]) for r in rows}) == 125
    names = sorted({r["dataset"] for r in rows})
    assert len(names) == 25
    for r in rows:
        assert r["seed"] in (29910, 4426, 21962, 14423, 28020)
        check_split(r)
    if pack:
        archive("validation", sorted(rows, key=lambda r: (r["dataset"], r["seed"])))
    with (HERE / "validation.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["track", "dataset", "rule", "median_r2", "median_nodes", "optional_choices"])
        for fp in (False, True):
            track = "first-principles" if fp else "black-box"
            panel = [d for d in names if d.startswith("first_principles_") == fp]
            assert len(panel) == (13 if fp else 12)
            for rule in rows[0]["choices"]:
                scores, sizes, optional = [], [], 0
                for name in panel:
                    sample = [r for r in rows if r["dataset"] == name]
                    chosen = [r["test"][str(r["choices"][rule])] for r in sample]
                    scores.append(median(c["r2"] for c in chosen))
                    sizes.append(median(c["nodes"] for c in chosen))
                    count = sum(r["choices"][rule] >= 6 for r in sample)
                    optional += count
                    writer.writerow([track, name, rule, scores[-1], sizes[-1], count])
                print(
                    track,
                    rule,
                    "median",
                    round(median(scores), 4),
                    "mean",
                    round(mean(scores), 4),
                    "nodes",
                    median(sizes),
                    "optional",
                    optional,
                )
    print(
        "Fold warnings by configuration",
        Counter(k for r in rows for f in r["folds"] for c in f for k in c["warnings"]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("comparison", "validation"))
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    (comparison if args.panel == "comparison" else validation)(args.pack)
