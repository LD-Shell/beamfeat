"""Repeat the common first-principles fold fits under concurrent balanced load."""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def profile(workers):
    import sweep

    sweep.ROOT = sweep.ROOT.parent / "repeat" / sweep.VERSION
    (sweep.ROOT / "cv").mkdir(parents=True, exist_ok=True)
    jobs = sorted(t for t in sweep.plan() if t[0].startswith("first_principles_") and t[-1] < 6)
    assert len(jobs) == 570
    np.random.default_rng(1618).shuffle(jobs)
    sweep.run(jobs, workers)


def collect():
    root = Path(os.environ.get("RUNS", HERE / "runs"))
    output = []
    for path in sorted((root / "repeat/090/cv").glob("*.json")):
        record = {}
        for version in ("090", "091"):
            first, again = [
                json.loads((p / version / "cv" / path.name).read_bytes()) for p in (root, root / "repeat")
            ]
            keys = ["dataset", "seed", "fold", "index", "prediction", "nodes", "terms", "r2", "undefined"]
            assert all(first[k] == again[k] for k in keys)
            record.update({k: first[k] for k in keys[:4]})
            record["initial_" + version] = first["fit"]
            record["repeat_" + version] = again["fit"]
        output.append(record)
    assert len(output) == 570
    with (HERE / "repeat.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)
    for stage in ["initial", "repeat"]:
        times = np.array([[r[stage + "_" + v] for v in ("090", "091")] for r in output])
        print(stage, times.sum(axis=0), np.median(times[:, 1] / times[:, 0]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.collect:
        collect()
    else:
        profile(args.workers)
