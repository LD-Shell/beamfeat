"""Write the training rows of every timed dataset to a folder: python datasets.py FOLDER LARGE

LARGE holds the four large tables of additional_experiments/ (geomusic, blogfeedback, ct_slices,
ujiindoorloc) as its bench.py names them.
"""
import ast
import json
import os
import pathlib
import sys
import zlib

import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

BENCH = pathlib.Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path[:0] = [str(BENCH / "release_comparison"), str(BENCH / "additional_experiments")]
import depth_ladder  # noqa: E402
import harness  # noqa: E402

out, large = map(pathlib.Path, sys.argv[1:3])
meta = {}


def save(name, X, y, base, problem="regression", Xp=None, yp=None):
    arrays = {"X": X, "y": y} if Xp is None else {"X": X, "y": y, "Xp": Xp, "yp": yp}
    np.savez(out / f"{name}.npz", **arrays)
    meta[name] = {"problem": problem, "base": base, "rows": len(y), "cols": X.shape[1], "test": Xp is not None}


# The release comparison's datasets, first split.
items = [("suite", f"{n}:0") for n in harness.SUITE_NAMES]
items += [("highdim", f"{n}:0") for n in ("communities", "superconduct", "tecator", "eyedata", "riboflavin")]
items += [("feynman", k[1]) for k in harness.feynman_items() if k[1].endswith(":0")]
for study, name in items:
    X, y, _, _, problem, base, _ = harness.load_item(study, name)
    save(f"{study}/{name[:-2]}".replace("/", "__"), X, y, base, problem)

# The comparison study's datasets and the large tables, 75/25.
source = (BENCH / "additional_experiments/bench.py").read_text()
loader = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "get_datasets"]
for which, study, data in (("all", "comparison", BENCH / "additional_experiments/data"), ("highdim", "large", large)):
    space = {"np": np, "pd": pd, "pathlib": pathlib, "os": os, "load_diabetes": load_diabetes, "DATA": data,
             "__file__": str(BENCH / "additional_experiments/bench.py")}
    exec(compile(ast.Module(loader, []), "bench", "exec"), space)
    for name, (X, y, _) in space["get_datasets"](which).items():
        wide = name.rsplit("_p", 1)[-1].isdigit()
        if wide if study == "comparison" else name.split("_p")[0] not in ("geomusic", "blogfeedback", "ct_slices", "ujiindoorloc"):
            continue
        a, b, c, d = train_test_split(X, y, test_size=0.25, random_state=0)
        save(f"{study}__{name.split(':')[0]}", a, c, {"random_state": 0}, Xp=b, yp=d)

# The search-depth and adversarial targets, 500 rows with 2% noise, scored on 2,000 clean rows.
for name, depth, p, positive, target, _ in depth_ladder.LADDER:
    rng = np.random.default_rng(zlib.crc32(name.encode()) % 1000)
    X = depth_ladder.draw(500, p, positive, rng)
    y = target(X)
    y = y + rng.normal(0, 0.02 * np.std(y), 500)
    Xp = depth_ladder.draw(2000, p, positive, np.random.default_rng(7))
    save(("adversarial__" if name.startswith("adv") else "ladder__") + name, X, y,
         {"random_state": 0, "max_depth": max(2, min(depth, 4))}, Xp=Xp, yp=target(Xp))

# Rows and inputs in turn, on a law the search can write and one it cannot.
for n in (100, 200, 500, 1000, 2000, 5000, 10000):
    for p in (2, 5, 10, 20):
        for kind in ("law", "nolaw"):
            rng = np.random.default_rng([n, p, kind == "law"])
            X = rng.uniform(1, 5, (n, p))
            s = (X[:, 0] * X[:, 1] + 2 * X[:, 1] if kind == "law"
                 else np.sin(2 * X[:, 0]) * np.exp(X[:, 1] / 2) + np.abs(X[:, 0] - 3))
            save(f"grid__{kind}_{n}_{p}", X, s + 0.1 * s.std() * rng.standard_normal(n), {"random_state": 0})
(out / "meta.json").write_text(json.dumps(meta))
print(len(meta), "datasets")
