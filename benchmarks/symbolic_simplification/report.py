"""Audit the export comparisons and summarize complete paired records."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "exports.jsonl.gz"


def load(path):
    with gzip.open(path, "rt") as f:
        return list(map(json.loads, f))


def verify(rows):
    paired = load(HERE.parent / "backward_elimination/paired.jsonl.gz")
    keys = {(r["study"], r["item"]) for r in rows}
    assert len(rows) == len(keys) == 1515
    assert keys == {(r["study"], r["item"]) for r in paired}
    fits = [r[m] for r in rows for m in ("default", "backward")]
    for fit in fits:
        assert 0 < fit["short"] <= fit["raw"]
        assert fit["raw_cpu"] > 0 and fit["short_cpu"] > 0
        for key in ("raw_error", "short_error", "change"):
            assert math.isfinite(fit[key]) and 0 <= fit[key] <= 1e-9
    print("test rows per method", sum(r["test"] for r in paired))
    print("shorter", sum(r["short"] < r["raw"] for r in fits), "of", len(fits))
    print("total nodes", *(sum(r[k] for r in fits) for k in ("raw", "short")))
    print(
        "largest scaled differences",
        *(max(r[k] for r in fits) for k in ("raw_error", "short_error", "change")),
    )
    print("median export CPU ms", *(median(r[k] * 1e3 for r in fits) for k in ("raw_cpu", "short_cpu")))


def summarize(rows):
    for study in sorted({r["study"] for r in rows}):
        subset = [r for r in rows if r["study"] == study]
        names = sorted({r["item"].split(":")[0] for r in subset})
        for method in ("default", "backward"):
            sizes = {
                k: median(
                    median(r[method][k] for r in subset if r["item"].startswith(name + ":")) for name in names
                )
                for k in ("raw", "short")
            }
            yield dict(
                study=study,
                method=method,
                fits=len(subset),
                **sizes,
                shorter=sum(r[method]["short"] < r[method]["raw"] for r in subset),
                total_saved=sum(r[method]["raw"] - r[method]["short"] for r in subset),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    if args.pack:
        rows = [json.loads(p.read_text()) for p in sorted((HERE / "raw").glob("*.json"))]
    else:
        rows = load(ARCHIVE)
    verify(rows)
    if args.pack:
        raw = "".join(json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n" for r in rows)
        ARCHIVE.write_bytes(gzip.compress(raw.encode(), mtime=0))
    results = list(summarize(rows))
    with (HERE / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, results[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
