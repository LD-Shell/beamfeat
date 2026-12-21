"""SRBench's panels with the partial scorer beside the default.

Datasets, splits and fits are ../srbench_2021_gt/run_srbench.py's own:

- gt: SRBench 2021's 130 ground-truth laws at noise 0, 0.001, 0.01 and 0.1 and
  its ten seeds, with the fixed setting of ../srbench_2021_gt/ (max_depth=3 with
  the fitted sine and cosine) and the partial scorer. The default scorer's fits
  are that study's archive. Each record carries that study's symbolic verdict.
- bb: SRBench 2021's 122 black-box datasets at its ten seeds. As SRBench v2.0
  does for these problems, X and y are standardised on the training rows; R² in
  the scaled units equals R² on the original scale.
- 2025: the 25 datasets and five splits of ../srbench_versions/, raw columns.
- timing: both scorers on 40 ground-truth laws at seed 860, noise 0 and 0.1,
  interleaved in one pool, for a ratio of fit times on the same machine load.

On bb and 2025, the default settings and the fixed setting each run with both
scorers, interleaved. Data: ../srbench_2021_gt/fetch_data.py for gt and timing,
srbench_fetch.py for bb and 2025. Records go to results/srbench_<panel>.jsonl;
finished fits are skipped, so a stopped run resumes.

Usage: python -I srbench.py gt|bb|2025|timing [--seeds S,...] [--datasets NAME,...] [--workers 8]
                            [--out results/srbench_<panel>.jsonl]
"""

import argparse
import importlib.util
import json
import logging
import os
import random
import sys
from multiprocessing import get_context
from pathlib import Path

# One BLAS thread per worker, set before numpy is imported.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
HERE = Path(__file__).resolve().parent
GT = HERE.parent / "srbench_2021_gt"
os.environ.setdefault("SRBENCH_BB_DATA", str(HERE / "data_bb"))
os.environ.setdefault("SRBENCH_2025_DATA", str(HERE / "data_2025"))
sys.path.insert(0, str(HERE))

from partial_scorer import PartialCorrelationScorer  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # so the worker pool can pickle by module name
    spec.loader.exec_module(module)
    return module


rs = load_module("run_srbench", GT / "run_srbench.py")
ana = load_module("analyze_srbench", GT / "analyze_srbench.py")

SEEDS = {
    "gt": [860, 4426, 5390, 14423, 15795, 16850, 21962, 23654, 28020, 29910],
    "bb": [860, 5390, 6265, 11284, 11964, 15795, 21575, 22118, 23654, 29802],
    "2025": [29802, 21575, 11964, 11284, 22118],
}
SUITE = {"gt": "2021_gt", "timing": "2021_gt", "bb": "2021_bb", "2025": "2025"}
SETTINGS = {"default": {}, "d3_trig": dict(rs.make_grid("2021_gt", "0100"))["d3_trig"]}
TRUE = json.loads((GT / "gt2021_true_models.json").read_text())
KEY = ("dataset", "seed", "noise", "setting", "scorer")


def run(task):
    panel, dataset, seed, noise, setting, scorer = task
    logging.getLogger("beamfeat").setLevel(logging.ERROR)
    suite = SUITE[panel]
    X, y, columns = rs.load_dataset(suite, dataset)
    X_tr, y_tr, X_te, y_te = rs.make_split(suite, X, y, seed, noise)
    if panel == "bb":
        sx, sy = StandardScaler().fit(X_tr), StandardScaler().fit(y_tr.reshape(-1, 1))
        X_tr, X_te = sx.transform(X_tr), sx.transform(X_te)
        y_tr, y_te = (sy.transform(v.reshape(-1, 1)).ravel() for v in (y_tr, y_te))
    kwargs = dict(SETTINGS[setting])
    if scorer == "partial":
        kwargs["scorer"] = PartialCorrelationScorer()
    res = rs.fit_and_eval(X_tr, y_tr, X_te, y_te, kwargs, seed=seed, columns=columns, export_full=True)
    rec = dict(zip(KEY, (dataset, seed, noise, setting, scorer)), n_train=len(y_tr), p=X.shape[1])
    rec.update({k: res[k] for k in ("r2", "fac_nodes", "terms", "undef", "fit_cpu", "fac_model")})
    if suite == "2021_gt":
        true = TRUE[dataset]["true_model"]
        rec["exact"] = bool(ana._sym_check_one(res["fac_model"], true, res["r2"], columns)[0])
    return rec


def tasks(panel, seeds):
    if panel == "gt":
        size = {d: (rs.DATA_2021_GT / f"{d}.tsv.gz").stat().st_size for d in TRUE}
        laws = sorted(TRUE, key=lambda d: -size[d])
        return [(panel, d, s, n, "d3_trig", "partial") for n in (0.0, 0.001, 0.01, 0.1) for d in laws for s in seeds]
    if panel == "timing":
        laws = sorted(TRUE)
        random.Random(2).shuffle(laws)
        return [(panel, d, 860, n, "d3_trig", c) for d in laws[:40] for n in (0.0, 0.1) for c in ("default", "partial")]
    if panel == "bb":
        names = sorted(json.loads((HERE / "srbench_bb_sha256.json").read_text()))
        size = {d: (rs.DATA_2021_BB / f"{d}.tsv.gz").stat().st_size for d in names}
    else:
        names = sorted(p.parent.name for p in rs.DATA_2025.glob("*/*.tsv.gz"))
        assert len(names) == 25, f"expected the 25 datasets of the 2025 panel in {rs.DATA_2025}"
        size = {d: (rs.DATA_2025 / d / f"{d}.tsv.gz").stat().st_size for d in names}
    names.sort(key=lambda d: -size[d])
    return [(panel, d, s, 0.0, setting, c) for d in names for s in seeds for setting in SETTINGS
            for c in ("default", "partial")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", choices=["gt", "bb", "2025", "timing"])
    parser.add_argument("--seeds", help="comma-separated; default: all of the panel's")
    parser.add_argument("--datasets", help="comma-separated; default: all of the panel's")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else SEEDS.get(args.panel, [860])
    out = args.out or HERE / "results" / f"srbench_{args.panel}.jsonl"
    done = set()
    if out.exists():
        done = {tuple(json.loads(line)[k] for k in KEY) for line in out.open()}
    wanted = set(args.datasets.split(",")) if args.datasets else None
    todo = [t for t in tasks(args.panel, seeds) if t[1:] not in done and (wanted is None or t[1] in wanted)]
    print(f"{args.panel}: {len(todo)} fits to run, {len(done)} recorded, workers={args.workers}", flush=True)
    out.parent.mkdir(exist_ok=True)
    with get_context("fork").Pool(args.workers, maxtasksperchild=50) as pool, out.open("a") as sink:
        for i, rec in enumerate(pool.imap_unordered(run, todo), 1):
            sink.write(json.dumps(rec, allow_nan=False) + "\n")
            sink.flush()
            if i % 100 == 0 or i == len(todo):
                print(f"[{i}/{len(todo)}] {rec['dataset']} seed {rec['seed']}: R² {rec['r2']:.4f}", flush=True)


if __name__ == "__main__":
    main()
