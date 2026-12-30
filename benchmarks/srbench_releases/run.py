"""SRBench's panels with the installed beamfeat release.

    python run.py gt   default,d3 860            # 130 ground-truth laws at noise 0, 0.001, 0.01 and 0.1
    python run.py gt   d3_trig 860 --noise 0,0.1 # sine and cosine need 0.10.0 or later
    python run.py bb   default all               # 122 black-box datasets, X and y standardised
    python run.py 2025 default all               # the 25 datasets of SRBench 2025

Data, splits, noise, scores and the symbolic verdict are ../srbench_2021_gt/run_srbench.py's and
analyze_srbench.py's. Set SRBENCH_GT_DATA, SRBENCH_BB_DATA and SRBENCH_2025_DATA to the folders that
../srbench_2021_gt/fetch_data.py and ../partial_scorer/srbench_fetch.py fill or check. Records are
appended to results_<version>.jsonl; finished fits are skipped.
"""
import argparse
import importlib.util
import json
import logging
import os
import re
import sys
from multiprocessing import get_context
from pathlib import Path

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import beamfeat  # noqa: E402

HERE = Path(__file__).resolve().parent
GT = HERE.parent / "srbench_2021_gt"


def load(name):
    spec = importlib.util.spec_from_file_location(name, GT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


rs, analysis = load("run_srbench"), load("analyze_srbench")
TRUE = json.loads((GT / "gt2021_true_models.json").read_text())
SETTINGS = {"default": {}, "d3": {"max_depth": 3}, "d3_trig": {"max_depth": 3, "fitted_ops": rs.TRIG_OPS}}
SUITE = {"gt": "2021_gt", "bb": "2021_bb", "2025": "2025"}
SEEDS = {"gt": [860, 4426, 5390, 14423, 15795, 16850, 21962, 23654, 28020, 29910],
         "bb": [860, 5390, 6265, 11284, 11964, 15795, 21575, 22118, 23654, 29802],
         "2025": [29802, 21575, 11964, 11284, 22118]}
KEY = ("panel", "dataset", "seed", "noise", "setting")


def path_of(panel, name):
    folder = {"gt": rs.DATA_2021_GT, "bb": rs.DATA_2021_BB, "2025": rs.DATA_2025 / name}[panel]
    return folder / f"{name}.tsv.gz"


def names(panel):
    if panel == "gt":
        found = TRUE
    elif panel == "bb":
        found = json.loads((HERE.parent / "partial_scorer/srbench_bb_sha256.json").read_text())
    else:
        found = [p.parent.name for p in rs.DATA_2025.glob("*/*.tsv.gz")]
    return sorted(found, key=lambda d: (-path_of(panel, d).stat().st_size, d))


def follows(model, law, columns, rows):
    """Whether a formula follows the law on these rows up to an offset and a scale, which SRBench's rule allows.

    An exact one does. The rule is slow on the others, and on a few it never ends.
    """
    symbols = [sp.Symbol(c) for c in columns]
    names = {str(s): s for s in symbols}
    with np.errstate(all="ignore"):
        got = [np.broadcast_to(np.asarray(sp.lambdify(symbols, sp.sympify(text, locals=names), "numpy")(*rows[:400].T), float),
                               (len(rows[:400]),)) for text in (model, law)]
        return bool(np.isfinite(got[0]).all() and np.ptp(got[0]) > 0 and np.corrcoef(*got)[0, 1] ** 2 > 0.99)


def nodes(model, columns):
    """The size of the printed formula. Before it is printed, 0.10.0 and later hold it as a longer tree than 0.9.0 does."""
    place = {c: f"v_{i}" for i, c in enumerate(columns)}  # some names have dots
    pattern = "|".join(re.escape(c) for c in sorted(columns, key=len, reverse=True))
    text = re.sub(rf"(?<![\w.])(?:{pattern})(?![\w.(])", lambda m: place[m[0]], model)
    return rs.node_count(sp.sympify(text, locals={v: sp.Symbol(v) for v in place.values()}))


def job(task):
    panel, name, seed, noise, setting = task
    logging.getLogger("beamfeat").setLevel(logging.ERROR)
    X, y, columns = rs.load_dataset(SUITE[panel], name)
    A, b, B, c = rs.make_split(SUITE[panel], X, y, seed, noise)
    if panel == "bb":
        sx, sy = StandardScaler().fit(A), StandardScaler().fit(b.reshape(-1, 1))
        A, B = sx.transform(A), sx.transform(B)
        b, c = (sy.transform(v.reshape(-1, 1)).ravel() for v in (b, c))
    fit = rs.fit_and_eval(A, b, B, c, SETTINGS[setting], seed=seed, columns=columns, export_full=True)
    record = dict(zip(KEY, task, strict=True), version=beamfeat.__version__, n=len(b), p=X.shape[1])
    record.update({k: fit[k] for k in ("r2", "terms", "undef", "fit_cpu", "fac_model")}, nodes=nodes(fit["fac_model"], columns))
    if panel == "gt":
        law = TRUE[name]["true_model"]
        record["exact"] = follows(fit["fac_model"], law, columns, B) and bool(
            analysis._sym_check_one(fit["fac_model"], law, fit["r2"], columns)[0])
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", choices=list(SUITE))
    parser.add_argument("settings")
    parser.add_argument("seeds", help='comma-separated, or "all"')
    parser.add_argument("--noise", default="0,0.001,0.01,0.1", help="ground-truth laws only")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--out", default=str(HERE), help="folder of the records")
    args = parser.parse_args()
    seeds = SEEDS[args.panel] if args.seeds == "all" else [int(s) for s in args.seeds.split(",")]
    noises = [float(z) for z in args.noise.split(",")] if args.panel == "gt" else [0.0]
    out = Path(args.out) / f"results_{beamfeat.__version__}.jsonl"
    done = {tuple(json.loads(line)[k] for k in KEY) for line in out.open()} if out.exists() else set()
    tasks = [(args.panel, d, s, z, k) for s in seeds for z in noises for d in names(args.panel) for k in args.settings.split(",")]
    tasks = [t for t in tasks if t not in done]
    with get_context("fork").Pool(args.workers, maxtasksperchild=40) as pool, out.open("a") as sink:
        for record in pool.imap_unordered(job, tasks):
            sink.write(json.dumps(record) + "\n")
            sink.flush()
    print(beamfeat.__version__, args.panel, len(tasks), "fits")
