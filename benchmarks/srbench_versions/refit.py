"""Refit each selected configuration once after freezing the dataset's choices."""

from __future__ import annotations

import argparse
import json

import numpy as np
from sweep import DATA, ROOT, VERSION, plan, run


def refits(names):
    decisions = ROOT.parent / "decisions"
    tasks = []
    for name in names:
        configs = json.loads((decisions / f"{name}.json").read_bytes())[VERSION]
        for seed, by_rule in configs.items():
            unique = sorted({r["index"] for r in by_rule.values()})
            tasks.extend((name, int(seed), -1, i) for i in unique)
    np.random.default_rng(5728).shuffle(tasks)
    return sorted(tasks, key=lambda t: -DATA[t[0]][0].size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--datasets", nargs="+")
    args = parser.parse_args()
    plan()
    (ROOT / "test").mkdir(parents=True, exist_ok=True)
    run(refits(args.datasets or sorted(DATA)), args.workers, per_child=1)
