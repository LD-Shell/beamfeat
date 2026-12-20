"""Evaluate symbolic recovery on the release comparison's 60 known-law draws."""

import json
import os
import sys
from multiprocessing import get_context
from pathlib import Path
from time import process_time

from settings import OPTIONS

from beamfeat import BeamFeatRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "release_comparison"))
import harness

HERE = Path(__file__).resolve().parent


def measure(item):
    X, y, _, _, _, settings, score = harness.load_item("feynman", item)
    results = {}
    for option, params in OPTIONS.items():
        start = process_time()
        model = BeamFeatRegressor(**settings, **params).fit(X, y)
        elapsed = process_time() - start
        results[option] = dict(score(model), cpu_s=elapsed, formulas=model.formulas())
    return {"item": item, "results": results}


if __name__ == "__main__":
    draws = [name for _, name in harness.feynman_items()]
    with get_context("spawn").Pool(int(os.environ.get("PROCESSES", 4))) as pool:
        rows = pool.map(measure, draws)
    with (HERE / "recovery.jsonl").open("w") as f:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=f)
    for key in OPTIONS:
        print(key, sum(r["results"][key]["exact"] is True for r in rows))
