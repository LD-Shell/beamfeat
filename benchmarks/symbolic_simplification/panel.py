"""Compare two factorization rules on the same archived SRBench expressions."""

from __future__ import annotations

import csv
import gzip
import json
import sys
from pathlib import Path
from statistics import median

from checks import nodes, verify

from beamfeat._symbolic import factor_equation

HERE = Path(__file__).resolve().parent
PANEL = HERE.parent / "equation_complexity"
sys.path.insert(0, str(PANEL))
from factoring import parse_formula  # noqa: E402


def measure(row):
    raw = parse_formula(row["formula"])
    short = factor_equation(raw)
    verify(raw, short)
    assert nodes(raw) == row["full_nodes"]
    return {
        "track": "first_principles" if row["dataset"].startswith("first_principles_") else "black_box",
        "setting": row["option"],
        "dataset": row["dataset"],
        "seed": row["seed"],
        "raw": nodes(raw),
        "polynomial": row["factored_nodes"],
        "short": nodes(short),
    }


if __name__ == "__main__":
    with gzip.open(PANEL / "panel.jsonl.gz", "rt") as f:
        rows = [measure(row) for row in map(json.loads, f)]
    assert len(rows) == 875
    with (HERE / "panel.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for track, setting in sorted({(r["track"], r["setting"]) for r in rows}):
        part = [r for r in rows if (r["track"], r["setting"]) == (track, setting)]
        names = sorted({r["dataset"] for r in part})
        print(
            track,
            setting,
            *(
                median(median(r[k] for r in part if r["dataset"] == d) for d in names)
                for k in ("raw", "polynomial", "short")
            ),
        )
    print("total nodes", *(sum(r[k] for r in rows) for k in ("raw", "polynomial", "short")))
    print("shorter", sum(r["raw"] > r["short"] for r in rows))
