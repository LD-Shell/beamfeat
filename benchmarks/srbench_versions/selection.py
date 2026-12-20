"""Decisions from the inner folds alone. This module never reads test scores."""

from __future__ import annotations

import json
import os
from pathlib import Path
from statistics import mean

ROOT = Path(os.environ.get("RUNS", Path(__file__).resolve().parent / "runs"))
SHARED = tuple(range(6))
FULL = tuple(range(12))
RULES = {
    "default": ((5,), False),
    "shared": (SHARED, False),
    "shared_small": (SHARED, True),
    "expanded": (FULL, False),
    "small": (FULL, True),
    "shallow": ((0, 2, 5, 6, 8, 10), False),
}


def select(cv, indices, small=False, *, metric="r2"):
    """Preserve nominal grid order, including when automatic categories are absent."""
    scores = {i: mean(row[i][metric] for row in cv) for i in indices}
    best = max(indices, key=scores.get)
    if small:
        eligible = [i for i in indices if scores[i] >= scores[best] - 0.005]
        best = min(eligible, key=lambda i: (sum(row[i]["nodes"] for row in cv), -scores[i]))
    return best, scores[best]


def choices(part, records, *, rules=RULES):
    folds = part["folds"]
    cv = [[records[f, i] for i in split["alias"]] for f, split in enumerate(folds)]
    results = {}
    for rule, (indices, small) in rules.items():
        if max(indices) >= len(cv[0]):
            continue
        index, score = select(cv, indices, small)
        used = (
            []
            if rule == "default"
            else [
                records[f, i]
                for f, split in enumerate(folds)
                for i in sorted({split["alias"][j] for j in indices})
            ]
        )
        results[rule] = dict(
            index=index,
            cv_r2=None if not used else score,
            fits=len(used),
            tune=sum(r["fit"] + r["score"] + (r["export"] if small else 0) for r in used),
        )
    return results


def cv_data(base, part):
    name, seed = part["dataset"], part["seed"]
    records = {}
    for f, fold in enumerate(part["folds"]):
        for i in sorted(set(fold["alias"])):
            row = json.loads((base / "cv" / f"{name}_{seed}_{f}_{i}.json").read_bytes())
            assert (row["dataset"], row["seed"], row["fold"], row["index"]) == (name, seed, f, i)
            records[f, i] = row
    return records


def check_pair(old, new):
    assert old["grid"] == new["grid"][:6] and old["hashes"] == new["hashes"]
    assert len(old["partitions"]) == len(new["partitions"]) == 125
    for a, b in zip(old["partitions"], new["partitions"], strict=True):
        folds = [dict(f, alias=f["alias"][:6]) for f in b["folds"]]
        assert a == dict(b, folds=folds)


def freeze(dataset=None):
    """Write one decision file per dataset, requiring all splits and both versions."""
    plans = {v: json.loads((ROOT / v / "plan.json").read_bytes()) for v in ("090", "091")}
    check_pair(plans["090"], plans["091"])
    out = ROOT / "decisions"
    out.mkdir(exist_ok=True)
    for name in sorted(plans["090"]["hashes"]):
        if dataset is not None and name != dataset:
            continue
        decisions = {}
        for v, plan in plans.items():
            results = {}
            for part in plan["partitions"]:
                if part["dataset"] == name:
                    records = cv_data(ROOT / v, part)
                    results[str(part["seed"])] = choices(part, records)
            assert len(results) == 5
            decisions[v] = results
        dest = out / f"{name}.json"
        if dest.exists():
            if json.loads(dest.read_bytes()) != decisions:
                raise ValueError(f"Decisions changed on {name}")
        else:
            temp = dest.with_suffix(".tmp")
            temp.write_text(json.dumps(decisions, sort_keys=True, allow_nan=False))
            temp.replace(dest)


if __name__ == "__main__":
    freeze()
