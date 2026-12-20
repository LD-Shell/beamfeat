"""Run one beamfeat configuration, fixed, on the SRBench 2021 ground-truth splits.

SRBench 2021 ran each published method on these datasets with one setting and no
tuning on them: the setting its black-box tuning picked most often
(postprocessing/pick_best_params.py). This script does the same for beamfeat.
The split, noise, fit and export are run_srbench.py's own functions; only the
cross-validation and selection are skipped. Results go to
runs/2021_gt/0100_fixed_<config>/, one JSON per split, and finished splits are
skipped, so a stopped run resumes.

Usage: python -I run_fixed.py [--config d3_trig] [--workers 8] [--seeds 860]
                              [--noises 0.0,0.001,0.01,0.1]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import os
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

# One BLAS thread per worker, set before run_srbench.py imports numpy below.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("run_srbench", HERE / "run_srbench.py")
rs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rs)

SUITE, VERSION = "2021_gt", "0100"


def out_dir(config: str) -> Path:
    return HERE / "runs" / SUITE / f"{VERSION}_fixed_{config}"


def out_path(config: str, dataset: str, seed: int, noise: float) -> Path:
    return out_dir(config) / f"{dataset}_s{seed}_n{noise}.json"


def run_one(task: tuple[str, str, int, float]) -> str:
    config, dataset, seed, noise = task
    path = out_path(config, dataset, seed, noise)
    if path.exists():
        return f"SKIP {dataset} s={seed} n={noise}"
    try:
        logging.getLogger("beamfeat").setLevel(logging.ERROR)
        t0 = perf_counter()
        X, y, cols = rs.load_dataset(SUITE, dataset)
        X_tr, y_tr, X_te, y_te = rs.make_split(SUITE, X, y, seed, noise)
        kwargs = dict(rs.make_grid(SUITE, VERSION))[config]
        res = rs.fit_and_eval(
            X_tr, y_tr, X_te, y_te, kwargs, seed=seed, columns=cols, export_full=True, cv_max_search_rows=None
        )
        strategy = {
            "chosen": config,
            "canon": config,
            "r2_test": res["r2"],
            "rmse_test": res["rmse"],
            "mae_test": res["mae"],
            "raw_nodes": res["raw_nodes"],
            "fac_nodes": res["fac_nodes"],
            "terms": res["terms"],
            "undef": res["undef"],
            "fit_cpu": res["fit_cpu"],
            "fit_wall": res["fit_wall"],
            "cv_cpu": 0.0,
            "cv_wall": 0.0,
            "total_cpu": res["fit_cpu"],
            "total_wall": res["fit_wall"],
            "controlled": res["controlled"],
            "raw_model": res["raw_model"],
            "fac_model": res["fac_model"],
        }
        payload = {
            "suite": SUITE,
            "version_tag": f"{VERSION}_fixed_{config}",
            "beamfeat_version": rs.beamfeat.__version__,
            "dataset": dataset,
            "seed": seed,
            "target_noise": noise,
            "n_train": int(len(y_tr)),
            "n_test": int(len(y_te)),
            "p": int(X_tr.shape[1]),
            "cv_max_search_rows": None,
            "cv_summary": {},
            "strategies": {f"{config}_fixed": strategy},
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, allow_nan=False))
        tmp.replace(path)
        dt = perf_counter() - t0
        return f"OK   {dataset:32s} s={seed} n={noise:<6} {dt:6.1f}s | r2={res['r2']:.4f} nodes={res['raw_nodes']}->{res['fac_nodes']}"
    except Exception as exc:  # report and keep going; the split stays pending for a rerun
        return f"ERROR {dataset} s={seed} n={noise}: {exc!r}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="d3_trig")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seeds", default="860")
    parser.add_argument("--noises", default="0.0,0.001,0.01,0.1")
    args = parser.parse_args()
    grid = dict(rs.make_grid(SUITE, VERSION))
    if args.config not in grid:
        parser.error(f"--config must be one of {sorted(grid)}")
    rs.SEEDS_2021_GT[:] = [int(s) for s in args.seeds.split(",")]
    noises = [float(x) for x in args.noises.split(",")]
    tasks = [(args.config, d, s, n) for (_, _, d, s, n, _) in rs.build_tasks(SUITE, VERSION, None, noises=noises)]
    pending = [t for t in tasks if not out_path(*t).exists()]
    print(
        f"{args.config} fixed, beamfeat {rs.beamfeat.__version__}: "
        f"{len(pending)} pending of {len(tasks)}, workers={args.workers}",
        flush=True,
    )
    if not pending:
        return
    t0 = perf_counter()
    errors = 0
    with get_context("fork").Pool(args.workers, maxtasksperchild=20) as pool:
        for i, msg in enumerate(pool.imap_unordered(run_one, pending), 1):
            errors += msg.startswith("ERROR")
            if i <= 5 or i % 10 == 0 or i == len(pending) or msg.startswith("ERROR"):
                print(f"[{i:3d}/{len(pending):3d} {perf_counter() - t0:6.1f}s] {msg}", flush=True)
    print(f"DONE {args.config} fixed in {perf_counter() - t0:.1f}s, {errors} errors", flush=True)


if __name__ == "__main__":
    main()
