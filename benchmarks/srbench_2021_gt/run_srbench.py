"""Run beamfeat on SRBench splits: the runner of benchmarks/srbench_2021_gt/.

Used here for the SRBench 2021 ground-truth suite only: split, subsample and noise
follow SRBench 2021 (tag v2.0, experiment/evaluate_model.py), and the grid stops at
the trig5 configurations. The SRBench 2025 and 2021 black-box suites are not run
here; they read their data from $SRBENCH_2025_DATA and $SRBENCH_BB_DATA.

Runs exact SRBench splits and 3-fold training-only CV across a superset grid,
evaluates multiple selection strategies from the shared CV folds with zero test
leakage, and saves one JSON per (dataset, seed, noise) split for clean resume.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import warnings
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter, process_time
from typing import Any

import numpy as np
import pandas as pd
import sympy as sp
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split

import beamfeat
from beamfeat import BeamFeatRegressor
from beamfeat.search import DEFAULT_FITTED

ROOT = Path(__file__).resolve().parent
# Folders of PMLB <name>.tsv.gz files; fetch_data.py fills the ground-truth one.
DATA_2025 = Path(os.environ.get("SRBENCH_2025_DATA", ROOT / "data_2025"))
DATA_2021_BB = Path(os.environ.get("SRBENCH_BB_DATA", ROOT / "data_2021_bb"))
DATA_2021_GT = Path(os.environ.get("SRBENCH_GT_DATA", ROOT / "data"))

SEEDS_2025 = [23654, 15795, 860, 5390, 16850]
SEEDS_2021_BB = [860, 5390, 6265]
SEEDS_2021_GT = [860]
NOISES_2021_GT = [0.0, 0.001, 0.01, 0.1]

TRIG_OPS = tuple(DEFAULT_FITTED) + ("sin_scaled", "cos_scaled")


def category_columns(X: np.ndarray, max_levels: int = 20, min_rows_per_level: int = 10) -> list[int]:
    """Exact SRBench wrapper detector: whole numbers with 3..20 values and >=10 rows/level."""
    X = np.asarray(X, dtype=float)
    found = []
    for j in range(X.shape[1]):
        column = X[:, j][np.isfinite(X[:, j])]
        if column.size == 0:
            continue
        levels = np.unique(column)
        if (
            np.all(column == np.round(column))
            and 3 <= len(levels) <= max_levels
            and len(column) >= min_rows_per_level * len(levels)
        ):
            found.append(j)
    return found


def make_grid(suite: str, version_tag: str) -> list[tuple[str, dict[str, Any]]]:
    """Return ordered list of (config_name, estimator_kwargs)."""
    if suite == "2021_gt":
        # Continuous physics tables have no categorical columns.
        base = [
            ("default", {}),
            ("d3", {"max_depth": 3}),
            ("d3_w100", {"max_depth": 3, "beam_width": 100}),
        ]
        if version_tag == "090":
            return base
        # trig5 grid only: the three smart8 configurations are left out to save run time.
        return base + [
            ("d2_trig", {"fitted_ops": TRIG_OPS}),
            ("d3_trig", {"max_depth": 3, "fitted_ops": TRIG_OPS}),
        ]

    # SRBench 2025 and SRBench 2021 black-box: official Shared 6 + intelligent 0.10.0 extensions.
    shared6 = [
        ("default", {}),
        ("d3", {"max_depth": 3}),
        ("d3_w100", {"max_depth": 3, "beam_width": 100}),
        ("cat", {"categorical_columns": "auto"}),
        ("d3_cat", {"max_depth": 3, "categorical_columns": "auto"}),
        ("d3_w100_cat", {"max_depth": 3, "beam_width": 100, "categorical_columns": "auto"}),
    ]
    if version_tag == "090":
        return shared6
    return shared6 + [
        ("d2_trig", {"fitted_ops": TRIG_OPS}),
        ("d3_trig", {"max_depth": 3, "fitted_ops": TRIG_OPS}),
        ("d2_light", {"node_penalty": 0.0001, "beam_penalty": 0.002}),
        ("d3_light", {"max_depth": 3, "node_penalty": 0.0001, "beam_penalty": 0.002}),
        (
            "d3_trig_light",
            {"max_depth": 3, "fitted_ops": TRIG_OPS, "node_penalty": 0.0001, "beam_penalty": 0.002},
        ),
    ]


def strategies_for(suite: str, version_tag: str) -> dict[str, tuple[list[str], float]]:
    """Map strategy_name -> (allowed_config_names, size_tol).

    size_tol == 0.0 selects highest mean CV R^2 (ties broken by smaller mean fold size, then order).
    size_tol > 0.0 selects smallest mean fold size among configs within size_tol of best CV R^2.
    """
    if suite == "2021_gt":
        if version_tag == "090":
            return {
                "default": (["default"], 0.0),
                "shared3": (["default", "d3", "d3_w100"], 0.0),
            }
        return {
            "default": (["default"], 0.0),
            "shared3": (["default", "d3", "d3_w100"], 0.0),
            "trig5": (["default", "d3", "d3_w100", "d2_trig", "d3_trig"], 0.0),
            "trig5_small": (["default", "d3", "d3_w100", "d2_trig", "d3_trig"], 0.005),
        }

    s6 = ["default", "d3", "d3_w100", "cat", "d3_cat", "d3_w100_cat"]
    if version_tag == "090":
        return {
            "default": (["default"], 0.0),
            "shared6": (s6, 0.0),
        }
    t8 = s6 + ["d2_trig", "d3_trig"]
    sm11 = t8 + ["d2_light", "d3_light", "d3_trig_light"]
    return {
        "default": (["default"], 0.0),
        "shared6": (s6, 0.0),
        "shared6_small": (s6, 0.005),
        "trig8": (t8, 0.0),
        "trig8_small": (t8, 0.005),
        "smart11": (sm11, 0.0),
        "smart11_small": (sm11, 0.005),
    }


def raw_sympy(est: BeamFeatRegressor) -> sp.Expr:
    """Exact SRBench 0.9.0 wrapper unrounded SymPy expression (in x0..x_{p-1})."""
    offset = float(est.intercept_)
    if est.model_ is None:
        return sp.Float(offset, 17)
    scale = np.where(est.scaler_.scale_ == 0, 1.0, est.scaler_.scale_)
    weights = np.asarray(est.coef_, dtype=float).ravel() / scale
    expr = sp.Float(offset - float(np.sum(weights * est.scaler_.mean_)), 17)
    for weight, feature in zip(weights, est.to_sympy()):
        if weight != 0 and np.isfinite(weight):
            expr += sp.Float(float(weight), 17) * feature
    return expr


def node_count(expr: sp.Expr) -> int:
    return sum(1 for _ in sp.preorder_traversal(expr))


def rename_symbols(expr: sp.Expr, columns: list[str]) -> sp.Expr:
    rename = {}
    for sym in expr.free_symbols:
        if sym.name.startswith("x") and sym.name[1:].isdigit():
            idx = int(sym.name[1:])
            if idx < len(columns):
                rename[sym] = sp.Symbol(columns[idx])
    return expr.xreplace(rename) if rename else expr


def fit_and_eval(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    kwargs: dict[str, Any],
    seed: int,
    columns: list[str] | None = None,
    export_full: bool = False,
    cv_max_search_rows: int | None = None,
) -> dict[str, Any]:
    params = dict(kwargs)
    if params.get("categorical_columns") == "auto":
        cats = category_columns(X_tr)
        params["categorical_columns"] = cats or None
    if cv_max_search_rows is not None and len(y_tr) > 2 * cv_max_search_rows:
        params["max_search_rows"] = cv_max_search_rows

    est = BeamFeatRegressor(random_state=seed, **params)
    y_mean = float(np.mean(y_tr))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t0_cpu, t0_wall = process_time(), perf_counter()
        est.fit(X_tr, y_tr)
        fit_cpu, fit_wall = process_time() - t0_cpu, perf_counter() - t0_wall
        raw_pred = est.predict(X_va)
    pred = np.where(np.isfinite(raw_pred), raw_pred, y_mean)
    n_undef = int(np.count_nonzero(~np.isfinite(raw_pred)))
    with np.errstate(all="ignore"):
        r2 = float(r2_score(y_va, pred))
    if not np.isfinite(r2):
        r2 = -1e12
    raw_expr = raw_sympy(est)
    raw_nodes = node_count(raw_expr)
    if hasattr(est, "sympy_equation"):
        try:
            fac_expr = est.sympy_equation(simplify=True)
            fac_nodes = node_count(fac_expr)
        except Exception:
            fac_expr = raw_expr
            fac_nodes = raw_nodes
    else:
        fac_expr = raw_expr
        fac_nodes = raw_nodes

    res: dict[str, Any] = {
        "r2": r2,
        "raw_nodes": raw_nodes,
        "fac_nodes": fac_nodes,
        "terms": len(est.features_),
        "undef": n_undef,
        "fit_cpu": fit_cpu,
        "fit_wall": fit_wall,
    }
    if export_full:
        cols = columns or [f"x{i}" for i in range(X_tr.shape[1])]
        with np.errstate(all="ignore"):
            rmse = float(np.sqrt(mean_squared_error(y_va, pred)))
            mae = float(mean_absolute_error(y_va, pred))
        res["rmse"] = rmse if np.isfinite(rmse) else 1e12
        res["mae"] = mae if np.isfinite(mae) else 1e12
        res["raw_model"] = str(rename_symbols(raw_expr, cols))
        res["fac_model"] = str(rename_symbols(fac_expr, cols))
        res["controlled"] = None if est.fdr_controlled_ is None else bool(est.fdr_controlled_)
    return res


def load_dataset(suite: str, name: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if suite == "2025":
        path = DATA_2025 / name / f"{name}.tsv.gz"
    elif suite == "2021_bb":
        path = DATA_2021_BB / f"{name}.tsv.gz"
    elif suite == "2021_gt":
        path = DATA_2021_GT / f"{name}.tsv.gz"
    else:
        raise ValueError(suite)
    df = pd.read_csv(path, sep="\t")
    y = df["target"].to_numpy(dtype=np.float64)
    cols = [str(c) for c in df.columns if c != "target"]
    X = df[cols].to_numpy(dtype=np.float64)
    return X, y, cols


def make_split(suite: str, X: np.ndarray, y: np.ndarray, seed: int, target_noise: float):
    n = len(y)
    if suite == "2021_gt":
        # SRBench 2021 (tag v2.0, experiment/evaluate_model.py): np.random.seed(seed); a 75/25
        # split; 10,000 training rows drawn with replacement from the same global stream when the
        # dataset has more than 10,000 rows; then noise of target_noise * RMS(y_train) on the
        # training targets only. -sym_data turns scaling off for every method, so the RMS is in
        # the data's units (std(y_train) would be smaller whenever y has a mean).
        rs = np.random.RandomState(seed)
        tr, te = train_test_split(np.arange(n), train_size=0.75, test_size=0.25, random_state=seed)
        if n > 10_000:
            tr = tr[rs.choice(np.arange(len(tr)), size=10_000)]
        y_tr = y[tr].copy()
        if target_noise > 0.0:
            y_tr = y_tr + rs.normal(0.0, target_noise * float(np.sqrt(np.mean(np.square(y_tr)))), size=len(y_tr))
        return X[tr], y_tr, X[te], y[te].copy()
    tr, te = train_test_split(np.arange(n), train_size=0.75, test_size=0.25, random_state=seed)
    if suite in ("2021_bb", "2021_gt") and n > 10_000 and len(tr) > 10_000:
        # Exact SRBench 2021 cap: 10,000 training rows drawn with replacement (Legacy RandomState)
        tr = tr[np.random.RandomState(seed).choice(np.arange(len(tr)), size=10_000)]
    X_tr, y_tr = X[tr], y[tr].copy()
    X_te, y_te = X[te], y[te].copy()
    if target_noise > 0.0:
        # Matches SRBench scaled-y noise level: std = target_noise * std(y_train)
        rng = np.random.RandomState(seed + 104729)
        y_tr = y_tr + rng.normal(0.0, target_noise * float(np.std(y_tr)), size=len(y_tr))
    return X_tr, y_tr, X_te, y_te


def resolve_aliases(grid: list[tuple[str, dict[str, Any]]], X_tr: np.ndarray) -> dict[str, str]:
    """Map each config_name to canonical config_name when categorical_columns='auto' finds none."""
    has_cats = bool(category_columns(X_tr))
    by_key: dict[str, str] = {}
    alias: dict[str, str] = {}
    for name, kw in grid:
        eff = {k: v for k, v in kw.items() if not (k == "categorical_columns" and v == "auto" and not has_cats)}
        key = json.dumps(eff, sort_keys=True, default=str)
        if key not in by_key:
            by_key[key] = name
        alias[name] = by_key[key]
    return alias


def choose_strategy(
    cv_summary: dict[str, dict[str, float]],
    allowed: list[str],
    size_tol: float,
    use_factored: bool,
) -> str:
    size_key = "mean_fac_nodes" if use_factored else "mean_raw_nodes"
    best_r2 = max(cv_summary[c]["mean_r2"] for c in allowed)
    if size_tol <= 0.0:
        # Highest CV R^2 (break exact ties by smaller size, then grid order)
        return max(
            allowed,
            key=lambda c: (round(cv_summary[c]["mean_r2"], 12), -cv_summary[c][size_key], -allowed.index(c)),
        )
    pool = [c for c in allowed if cv_summary[c]["mean_r2"] >= best_r2 - size_tol]
    return min(
        pool,
        key=lambda c: (cv_summary[c][size_key], -cv_summary[c]["mean_r2"], allowed.index(c)),
    )


def run_split(task: tuple[str, str, str, int, float, int | None]) -> str:
    suite, version_tag, dataset, seed, target_noise, cv_msr = task
    noise_tag = f"_n{target_noise}" if suite == "2021_gt" else ""
    out_dir = ROOT / "runs" / suite / version_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{dataset}_s{seed}{noise_tag}.json"
    if out_path.exists():
        return f"SKIP {suite}/{version_tag} {dataset} s={seed}{noise_tag}"

    logging.getLogger("beamfeat").setLevel(logging.ERROR)
    t_start = perf_counter()
    X, y, cols = load_dataset(suite, dataset)
    X_tr, y_tr, X_te, y_te = make_split(suite, X, y, seed, target_noise)

    grid = make_grid(suite, version_tag)
    grid_dict = dict(grid)
    strats = strategies_for(suite, version_tag)

    # 3-fold CV on training rows only
    n_splits = min(3, max(2, len(y_tr) // 2))
    kf = KFold(n_splits=n_splits)
    folds = list(kf.split(X_tr))

    # Run unique CV fits per fold
    cv_records: dict[str, list[dict[str, Any]]] = {name: [] for name, _ in grid}
    fold_unique_cpu: dict[str, float] = {name: 0.0 for name, _ in grid}
    fold_unique_wall: dict[str, float] = {name: 0.0 for name, _ in grid}

    for f_idx, (fa, fb) in enumerate(folds):
        X_fa, y_fa, X_fb, y_fb = X_tr[fa], y_tr[fa], X_tr[fb], y_tr[fb]
        alias = resolve_aliases(grid, X_fa)
        computed: dict[str, dict[str, Any]] = {}
        for name, kw in grid:
            canon = alias[name]
            if canon not in computed:
                res = fit_and_eval(
                    X_fa,
                    y_fa,
                    X_fb,
                    y_fb,
                    grid_dict[canon],
                    seed=seed,
                    export_full=False,
                    cv_max_search_rows=cv_msr,
                )
                computed[canon] = res
                fold_unique_cpu[canon] += res["fit_cpu"]
                fold_unique_wall[canon] += res["fit_wall"]
            cv_records[name].append(computed[canon])

    cv_summary: dict[str, dict[str, float]] = {}
    for name, _ in grid:
        recs = cv_records[name]
        cv_summary[name] = {
            "mean_r2": float(np.mean([r["r2"] for r in recs])),
            "mean_raw_nodes": float(np.mean([r["raw_nodes"] for r in recs])),
            "mean_fac_nodes": float(np.mean([r["fac_nodes"] for r in recs])),
            "cv_cpu": float(sum(r["fit_cpu"] for r in recs)),
            "cv_wall": float(sum(r["fit_wall"] for r in recs)),
        }

    # Select winning config for each strategy (strictly from training CV!)
    use_fac = version_tag != "090"
    choices: dict[str, str] = {}
    for sname, (allowed, tol) in strats.items():
        if len(allowed) == 1:
            choices[sname] = allowed[0]
        else:
            choices[sname] = choose_strategy(cv_summary, allowed, tol, use_factored=use_fac)

    # Refit each distinct winning config on FULL training rows (never cv_max_search_rows!)
    full_alias = resolve_aliases(grid, X_tr)
    refits: dict[str, dict[str, Any]] = {}
    needed_canons = sorted({full_alias[cfg] for cfg in choices.values()})
    for canon in needed_canons:
        refits[canon] = fit_and_eval(
            X_tr,
            y_tr,
            X_te,
            y_te,
            grid_dict[canon],
            seed=seed,
            columns=cols,
            export_full=True,
            cv_max_search_rows=None,
        )

    # Assemble per-strategy test results and exact strategy-own CV cost (counting unique configs in that strategy)
    strat_results: dict[str, dict[str, Any]] = {}
    for sname, (allowed, tol) in strats.items():
        chosen = choices[sname]
        canon = full_alias[chosen]
        test_res = refits[canon]
        if len(allowed) == 1:
            own_cv_cpu, own_cv_wall = 0.0, 0.0
        else:
            # Count unique configs actually executed across folds for this strategy's grid
            own_cv_cpu = 0.0
            own_cv_wall = 0.0
            for f_idx, (fa, _) in enumerate(folds):
                sub_alias = resolve_aliases([(c, grid_dict[c]) for c in allowed], X_tr[fa])
                for c in set(sub_alias.values()):
                    own_cv_cpu += cv_records[c][f_idx]["fit_cpu"]
                    own_cv_wall += cv_records[c][f_idx]["fit_wall"]
        strat_results[sname] = {
            "chosen": chosen,
            "canon": canon,
            "r2_test": test_res["r2"],
            "rmse_test": test_res["rmse"],
            "mae_test": test_res["mae"],
            "raw_nodes": test_res["raw_nodes"],
            "fac_nodes": test_res["fac_nodes"],
            "terms": test_res["terms"],
            "undef": test_res["undef"],
            "fit_cpu": test_res["fit_cpu"],
            "fit_wall": test_res["fit_wall"],
            "cv_cpu": own_cv_cpu,
            "cv_wall": own_cv_wall,
            "total_cpu": own_cv_cpu + test_res["fit_cpu"],
            "total_wall": own_cv_wall + test_res["fit_wall"],
            "controlled": test_res["controlled"],
            "raw_model": test_res["raw_model"],
            "fac_model": test_res["fac_model"],
        }

    payload = {
        "suite": suite,
        "version_tag": version_tag,
        "beamfeat_version": beamfeat.__version__,
        "dataset": dataset,
        "seed": seed,
        "target_noise": target_noise,
        "n_train": int(len(y_tr)),
        "n_test": int(len(y_te)),
        "p": int(X_tr.shape[1]),
        "cv_max_search_rows": cv_msr,
        "cv_summary": cv_summary,
        "strategies": strat_results,
    }
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, allow_nan=False))
    tmp.replace(out_path)
    dt = perf_counter() - t_start
    best_s = "trig5_small" if suite == "2021_gt" and version_tag != "090" else ("smart11_small" if version_tag != "090" else ("shared3" if suite == "2021_gt" else "shared6"))
    sr = strat_results[best_s]
    return f"OK   {suite}/{version_tag} {dataset:32s} s={seed}{noise_tag:7s} {dt:5.1f}s | {best_s}: r2={sr['r2_test']:.4f} nodes={sr['raw_nodes']}->{sr['fac_nodes']} ({sr['chosen']})"


def build_tasks(suite: str, version_tag: str, cv_msr: int | None, noises: list[float] | None = None) -> list[tuple]:
    tasks = []
    if suite == "2025":
        datasets = sorted(p.parent.name for p in DATA_2025.glob("*/*.tsv.gz"))
        assert len(datasets) == 25
        # Largest tables first so they don't tail-drag at the end
        datasets.sort(key=lambda d: -(DATA_2025 / d / f"{d}.tsv.gz").stat().st_size)
        for d in datasets:
            for s in SEEDS_2025:
                tasks.append((suite, version_tag, d, s, 0.0, cv_msr))
    elif suite == "2021_bb":
        pub = pd.read_csv(ROOT / "pub_2021_bb.csv", usecols=["dataset"]).drop_duplicates()
        datasets = sorted(pub["dataset"].tolist())
        assert len(datasets) == 122
        datasets.sort(key=lambda d: -(DATA_2021_BB / f"{d}.tsv.gz").stat().st_size)
        for d in datasets:
            for s in SEEDS_2021_BB:
                tasks.append((suite, version_tag, d, s, 0.0, cv_msr))
    elif suite == "2021_gt":
        tm = json.loads((ROOT / "gt2021_true_models.json").read_text())
        datasets = sorted(tm.keys())
        assert len(datasets) == 130
        datasets.sort(key=lambda d: -(DATA_2021_GT / f"{d}.tsv.gz").stat().st_size)
        for noise in (noises if noises is not None else NOISES_2021_GT):
            for d in datasets:
                for s in SEEDS_2021_GT:
                    tasks.append((suite, version_tag, d, s, noise, cv_msr))
    else:
        raise ValueError(suite)
    return tasks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", required=True, choices=["2025", "2021_bb", "2021_gt"])
    parser.add_argument("--version", required=True, choices=["090", "0100"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cv-max-search-rows", type=int, default=None)
    parser.add_argument("--noises", type=str, default=None)
    parser.add_argument("--seeds", type=str, default=None)
    args = parser.parse_args()
    if args.seeds:
        SEEDS_2021_GT[:] = [int(s) for s in args.seeds.split(",")]

    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    noises = [float(x) for x in args.noises.split(",")] if args.noises else None
    tasks = build_tasks(args.suite, args.version, args.cv_max_search_rows, noises=noises)
    out_dir = ROOT / "runs" / args.suite / args.version
    pending = []
    for t in tasks:
        _, _, d, s, noise, _ = t
        noise_tag = f"_n{noise}" if args.suite == "2021_gt" else ""
        if not (out_dir / f"{d}_s{s}{noise_tag}.json").exists():
            pending.append(t)
    print(f"Suite={args.suite} Version={args.version} (beamfeat {beamfeat.__version__}): {len(pending)} pending of {len(tasks)}, workers={args.workers}, cv_msr={args.cv_max_search_rows}", flush=True)
    if not pending:
        return
    t0 = perf_counter()
    with get_context("fork").Pool(args.workers, maxtasksperchild=20) as pool:
        for i, msg in enumerate(pool.imap_unordered(run_split, pending), 1):
            if i <= 5 or i % 10 == 0 or i == len(pending) or "ERROR" in msg:
                print(f"[{i:3d}/{len(pending):3d} {perf_counter()-t0:6.1f}s] {msg}", flush=True)
    print(f"DONE {args.suite}/{args.version} in {perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
