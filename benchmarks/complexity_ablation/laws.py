"""Recheck the frozen candidate on the earlier twelve known laws."""

from __future__ import annotations

import csv
import gzip
import json
import sys
from pathlib import Path

from methods import settings

from beamfeat import BeamFeatRegressor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "release_comparison"))
import harness  # noqa: E402


def check(record):
    item = record["item"]
    X, y, _, _, _, kwargs, measure = harness.load_item("feynman", item)
    model = BeamFeatRegressor(**kwargs, **settings("J", len(X))).fit(X, y)
    result = measure(model)
    assert (record["default"]["exact"] is None) == (result["exact"] is None)
    return dict(
        item=item,
        A=record["default"]["r2"],
        D=record["backward"]["r2"],
        J=result["score"],
        A_exact=record["default"]["exact"],
        D_exact=record["backward"]["exact"],
        J_exact=result["exact"],
        J_terms=result["printed"],
        J_features=" | ".join(model.formulas()),
    )


if __name__ == "__main__":
    with gzip.open(HERE.parent / "backward_elimination/paired.jsonl.gz", "rt") as f:
        records = [check(r) for r in map(json.loads, f) if r["study"] == "feynman"]
    assert len(records) == 60
    with (HERE / "laws.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    for m in "ADJ":
        print(m, sum(bool(r[m + "_exact"]) for r in records), sum(r[m] > 0.999 for r in records))
