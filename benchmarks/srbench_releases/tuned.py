"""The installed release on SRBench 2025's 25 datasets, tuned as SRBench tunes it.

    SRBENCH=<checkout> PANEL=<data> RUNS=<folder> python tuned.py --workers 4

Six settings by three-fold cross-validation on the training rows, then one refit: the grid, splits,
wrapper and choice are ../srbench_versions/'s "shared" rule, whose archived 0.9.0 fits this is set
beside. Writes tuned_<version>.csv.
"""
import argparse
import json
import sys
from pathlib import Path

import beamfeat

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "srbench_versions"))
version, beamfeat.__version__ = beamfeat.__version__, "0.9.0"  # sweep.py names its grid after the release
import pandas as pd  # noqa: E402
import selection  # noqa: E402
import sweep  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    sweep.ROOT = sweep.ROOT.parent / version
    for folder in ("cv", "test"):
        (sweep.ROOT / folder).mkdir(parents=True, exist_ok=True)
    sweep.run(sorted(sweep.plan(), key=lambda t: sweep.DATA[t[0]][0].size), args.workers)
    chosen = {}
    for part in json.loads((sweep.ROOT / "plan.json").read_text())["partitions"]:
        chosen[part["dataset"], part["seed"]] = selection.choices(part, selection.cv_data(sweep.ROOT, part),
                                                                  rules={"shared": selection.RULES["shared"]})["shared"]
    sweep.run([(*key, -1, c["index"]) for key, c in chosen.items()], args.workers, per_child=1)
    rows = []
    for (name, seed), c in chosen.items():
        fit = json.loads(sweep.path_for((name, seed, -1, c["index"])).read_text())
        rows.append({"dataset": name, "seed": seed, "index": c["index"], "cv_r2": c["cv_r2"], "tune": c["tune"], "fit": fit["fit"],
                     "r2": fit["r2"], "nodes": fit["nodes"], "terms": fit["terms"], "formula": fit["formula"]})
    pd.DataFrame(rows).to_csv(HERE / f"tuned_{version}.csv", index=False)
