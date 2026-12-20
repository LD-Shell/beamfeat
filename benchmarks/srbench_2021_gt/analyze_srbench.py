"""Analyze beamfeat's SRBench runs against the published methods.

Used here for the SRBench 2021 ground-truth suite (--suite 2021_gt). Its published
results come from fetch_published.py, which writes pub_2021_gt.csv.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
from pathlib import Path
from typing import Any

import pandas as pd
import sympy as sp

ROOT = Path(__file__).resolve().parent


def _srbench_size(model_str: str) -> int:
    try:
        return sum(1 for _ in sp.preorder_traversal(sp.sympify(model_str)))
    except Exception:
        return -1


def load_runs(suite: str, version_tag: str) -> pd.DataFrame:
    folder = ROOT / "runs" / suite / version_tag
    rows = []
    if not folder.exists():
        return pd.DataFrame()
    cache_path = ROOT / f"size_cache_{suite}_{version_tag}.json"
    scache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    dirty = False
    for p in sorted(folder.glob("*.json")):
        rec = json.loads(p.read_text())
        for sname, sres in rec["strategies"].items():
            ck = f"{rec['dataset']}|{rec['seed']}|{rec['target_noise']}|{sname}"
            if ck not in scache:
                sr_raw = _srbench_size(sres["raw_model"])
                sr_fac = _srbench_size(sres["fac_model"]) if sres["fac_model"] != sres["raw_model"] else sr_raw
                scache[ck] = [sr_raw, sr_fac]
                dirty = True
            sr_raw, sr_fac = scache[ck]
            rows.append(
                {
                    "suite": suite,
                    "version": version_tag,
                    "strategy": sname,
                    "label": f"beamfeat {('0.9.0' if version_tag == '090' else '0.10.0')} {sname}",
                    "dataset": rec["dataset"],
                    "random_state": rec["seed"],
                    "target_noise": rec["target_noise"],
                    "n_train": rec["n_train"],
                    "p": rec["p"],
                    "chosen": sres["chosen"],
                    "r2_test": sres["r2_test"],
                    "raw_nodes": sr_raw if sr_raw > 0 else sres["raw_nodes"],
                    "fac_nodes": sr_fac if sr_fac > 0 else sres["fac_nodes"],
                    "terms": sres["terms"],
                    "undef": sres["undef"],
                    "fit_cpu": sres["fit_cpu"],
                    "total_cpu": sres["total_cpu"],
                    "raw_model": sres["raw_model"],
                    "fac_model": sres["fac_model"],
                }
            )
    if dirty:
        cache_path.write_text(json.dumps(scache))
    return pd.DataFrame(rows)


def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    align = [":--"] + ["--:"] * (len(headers) - 1)
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(align) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)


def report_2025() -> str:
    df090 = load_runs("2025", "090")
    df0100 = load_runs("2025", "0100")
    if df090.empty and df0100.empty:
        return "No 2025 results yet.\n"
    ours = pd.concat([df090, df0100], ignore_index=True)
    out = ["# SRBench 2025 (25 datasets, 5 seeds: 23654, 15795, 860, 5390, 16850)", ""]

    # Parity check between 0.9.0 and 0.10.0
    if not df090.empty and not df0100.empty:
        for st in ("default", "shared6"):
            a = df090[df090["strategy"] == st].set_index(["dataset", "random_state"])
            b = df0100[df0100["strategy"] == st].set_index(["dataset", "random_state"])
            common = a.index.intersection(b.index)
            if len(common):
                diff = (b.loc[common, "r2_test"] - a.loc[common, "r2_test"]).abs()
                same = int((diff < 1e-9).sum())
                raw_med_a = a.loc[common, "raw_nodes"].median()
                fac_med_b = b.loc[common, "fac_nodes"].median()
                out.append(
                    f"- Parity `{st}` (0.10.0 vs 0.9.0): **{same}/{len(common)}** splits identical "
                    f"(max |ΔR²| = {diff.max():.3e}); median nodes raw {raw_med_a:.1f} → factored {fac_med_b:.1f}."
                )
        out.append("")

    for track, pub_file, is_fp in [
        ("Black-box (12 datasets)", "pub_2025_bb.csv", False),
        ("First-principles (13 datasets)", "pub_2025_fp.csv", True),
    ]:
        pub = pd.read_csv(ROOT / pub_file)
        ds_names = sorted(pub["dataset"].unique())
        sub = ours[ours["dataset"].isin(ds_names)].copy()
        out.append(f"## 2025 {track}")
        out.append("")

        # Published per-dataset medians
        pub_per = pub.groupby(["algorithm", "dataset"]).agg(
            r2=("r2_test", "median"), size=("model_size", "median")
        ).reset_index()
        pub_sum = pub_per.groupby("algorithm").agg(
            med_r2=("r2", "median"), mean_r2=("r2", "mean"), med_size=("size", "median"), n_ds=("dataset", "nunique")
        )
        pub_r2s = pub_sum["med_r2"].to_numpy()
        n_pub = len(pub_sum)

        # Summary of beamfeat's strategies
        strat_order = [
            "beamfeat 0.9.0 default",
            "beamfeat 0.10.0 default",
            "beamfeat 0.9.0 shared6",
            "beamfeat 0.10.0 shared6",
            "beamfeat 0.10.0 shared6_small",
            "beamfeat 0.10.0 trig8",
            "beamfeat 0.10.0 trig8_small",
            "beamfeat 0.10.0 smart11",
            "beamfeat 0.10.0 smart11_small",
        ]
        rows = []
        base_per = None
        for lbl in strat_order:
            s = sub[sub["label"] == lbl]
            if s.empty:
                continue
            per = s.groupby("dataset").agg(
                r2=("r2_test", "median"),
                raw_n=("raw_nodes", "median"),
                fac_n=("fac_nodes", "median"),
                fit_s=("fit_cpu", "median"),
                tot_s=("total_cpu", "median"),
            )
            if lbl == "beamfeat 0.9.0 shared6":
                base_per = s.set_index(["dataset", "random_state"])["r2_test"]
            med_r2 = float(per["r2"].median())
            mean_r2 = float(per["r2"].mean())
            rank = int((pub_r2s > med_r2).sum()) + 1
            wtl = "—"
            if base_per is not None and lbl != "beamfeat 0.9.0 shared6":
                cur = s.set_index(["dataset", "random_state"])["r2_test"]
                common = cur.index.intersection(base_per.index)
                d = cur.loc[common] - base_per.loc[common]
                wtl = f"{int((d > 0.005).sum())} / {int((d.abs() <= 0.005).sum())} / {int((d < -0.005).sum())}"
            rows.append(
                [
                    f"**{lbl}**",
                    f"{rank}/{n_pub + 1}",
                    f"{med_r2:.4f}",
                    f"{mean_r2:.4f}",
                    f"{per['raw_n'].median():.1f}",
                    f"{per['fac_n'].median():.1f}",
                    f"{per['fit_s'].median():.2f}",
                    f"{per['tot_s'].median():.2f}",
                    wtl,
                ]
            )
        out.append(
            md_table(
                [
                    "Beamfeat setting",
                    "Rank vs pub",
                    "Median R²",
                    "Mean R²",
                    "Raw nodes",
                    "Factored nodes",
                    "Fit s",
                    "CV+fit s",
                    "W/T/L vs 0.9.0 shared6",
                ],
                rows,
            )
        )
        out.append("")

        # Top 10 published methods, for comparison with beamfeat's settings
        top_pub = pub_sum.sort_values("med_r2", ascending=False).head(10)
        p_rows = []
        for alg, r in top_pub.iterrows():
            p_rows.append([alg, f"{r['med_r2']:.4f}", f"{r['mean_r2']:.4f}", f"{r['med_size']:.1f}", int(r["n_ds"])])
        out.append(f"Top 10 published SRBench 2025 methods ({n_pub} total, same 5 seeds):")
        out.append("")
        out.append(md_table(["Published method", "Median R²", "Mean R²", "Median size", "Datasets"], p_rows))
        out.append("")

        # Per-dataset comparison: pub best, 0.9.0 shared6, 0.10.0 trig8_small, 0.10.0 smart11_small
        ds_rows = []
        for d in ds_names:
            p = pub_per[pub_per["dataset"] == d]
            best_idx = p["r2"].idxmax()
            p_best = f"{p.loc[best_idx, 'r2']:.3f} ({p.loc[best_idx, 'algorithm']})"
            p_med = f"{p['r2'].median():.3f}"
            cells = [d, p_med, p_best]
            for lbl in [
                "beamfeat 0.9.0 shared6",
                "beamfeat 0.10.0 trig8_small",
                "beamfeat 0.10.0 smart11_small",
            ]:
                q = sub[(sub["dataset"] == d) & (sub["label"] == lbl)]
                if len(q):
                    r2m = q["r2_test"].median()
                    nm = q["fac_nodes"].median()
                    rk = int((p["r2"] > r2m).sum()) + 1
                    cells.append(f"{r2m:.3f} / {nm:.0f} (#{rk})")
                else:
                    cells.append("—")
            ds_rows.append(cells)
        out.append(
            md_table(
                ["Dataset", "Pub med", "Pub best", "0.9.0 shared6", "0.10.0 trig8_small", "0.10.0 smart11_small"],
                ds_rows,
            )
        )
        out.append("")
    return "\n".join(out)


def report_2021_bb() -> str:
    df090 = load_runs("2021_bb", "090")
    df0100 = load_runs("2021_bb", "0100")
    if df090.empty and df0100.empty:
        return "No 2021 black-box results yet.\n"
    ours = pd.concat([df090, df0100], ignore_index=True)
    pub = pd.read_csv(ROOT / "pub_2021_bb.csv")
    seeds = sorted(ours["random_state"].unique())
    pub_s = pub[pub["random_state"].isin(seeds)].copy()
    fri_map = pub[["dataset", "friedman_dataset"]].drop_duplicates().set_index("dataset")["friedman_dataset"].to_dict()
    sym_algs = set(pub[pub["symbolic_alg"] == True]["algorithm"].unique())  # noqa: E712

    out = [f"# SRBench 2021 Black-Box (122 PMLB datasets, seeds={seeds})", ""]

    if not df090.empty and not df0100.empty:
        for st in ("default", "shared6"):
            a = df090[df090["strategy"] == st].set_index(["dataset", "random_state"])
            b = df0100[df0100["strategy"] == st].set_index(["dataset", "random_state"])
            common = a.index.intersection(b.index)
            if len(common):
                diff = (b.loc[common, "r2_test"] - a.loc[common, "r2_test"]).abs()
                out.append(
                    f"- Parity `{st}` (0.10.0 vs 0.9.0): **{int((diff < 1e-9).sum())}/{len(common)}** splits identical "
                    f"(max |ΔR²| = {diff.max():.3e})."
                )
        out.append("")

    for subset_name, pred in [
        ("All 122 datasets", lambda d: True),
        ("Friedman (62 datasets)", lambda d: fri_map.get(d, False)),
        ("Non-Friedman (60 datasets)", lambda d: not fri_map.get(d, False)),
    ]:
        ds_keep = {d for d in fri_map if pred(d)}
        p_sub = pub_s[pub_s["dataset"].isin(ds_keep)]
        p_per = p_sub.groupby(["algorithm", "dataset"]).agg(
            r2=("r2_test", "median"), size=("model_size", "median"), t=("training time (s)", "median")
        ).reset_index()
        p_sum = p_per.groupby("algorithm").agg(
            med_r2=("r2", "median"), med_size=("size", "median"), med_t=("t", "median"), n_ds=("dataset", "nunique")
        )
        all_r2s = p_sum["med_r2"].to_numpy()
        sr_r2s = p_sum[p_sum.index.isin(sym_algs)]["med_r2"].to_numpy()

        o_sub = ours[ours["dataset"].isin(ds_keep)]
        strat_order = [
            "beamfeat 0.9.0 default",
            "beamfeat 0.10.0 default",
            "beamfeat 0.9.0 shared6",
            "beamfeat 0.10.0 shared6",
            "beamfeat 0.10.0 shared6_small",
            "beamfeat 0.10.0 trig8",
            "beamfeat 0.10.0 trig8_small",
            "beamfeat 0.10.0 smart11",
            "beamfeat 0.10.0 smart11_small",
        ]
        rows = []
        base_s = o_sub[o_sub["label"] == "beamfeat 0.9.0 shared6"].set_index(["dataset", "random_state"])["r2_test"]
        if base_s.empty:
            base_s = o_sub[o_sub["label"] == "beamfeat 0.10.0 shared6"].set_index(["dataset", "random_state"])["r2_test"]
        for lbl in strat_order:
            s = o_sub[o_sub["label"] == lbl]
            if s.empty:
                continue
            per = s.groupby("dataset").agg(
                r2=("r2_test", "median"),
                raw_n=("raw_nodes", "median"),
                fac_n=("fac_nodes", "median"),
                fit_s=("fit_cpu", "median"),
                tot_s=("total_cpu", "median"),
            )
            med_r2 = float(per["r2"].median())
            rk_all = int((all_r2s > med_r2).sum()) + 1
            rk_sr = int((sr_r2s > med_r2).sum()) + 1
            wtl = "—"
            if not base_s.empty and lbl not in ("beamfeat 0.9.0 shared6",):
                cur = s.set_index(["dataset", "random_state"])["r2_test"]
                common = cur.index.intersection(base_s.index)
                d = cur.loc[common] - base_s.loc[common]
                wtl = f"{int((d > 0.005).sum())}/{int((d.abs() <= 0.005).sum())}/{int((d < -0.005).sum())}"
            rows.append(
                [
                    f"**{lbl}**",
                    f"{rk_all}/{len(all_r2s)+1}",
                    f"{rk_sr}/{len(sr_r2s)+1}",
                    f"{med_r2:.4f}",
                    f"{per['raw_n'].median():.1f}",
                    f"{per['fac_n'].median():.1f}",
                    f"{per['fit_s'].median():.2f}s",
                    f"{per['tot_s'].median():.1f}s",
                    wtl,
                ]
            )
        out.append(f"## 2021 Black-Box — {subset_name}")
        out.append("")
        out.append(
            md_table(
                [
                    "Beamfeat setting",
                    "Rank (all 21+1)",
                    "Rank (SR 14+1)",
                    "Median R²",
                    "Raw nodes",
                    "Factored nodes",
                    "Fit s",
                    "CV+fit s",
                    "W/T/L vs shared6",
                ],
                rows,
            )
        )
        out.append("")

        if subset_name == "All 122 datasets":
            p_rows = []
            for alg, r in p_sum.sort_values("med_r2", ascending=False).iterrows():
                kind = "SR" if alg in sym_algs else "ML"
                p_rows.append(
                    [alg, kind, f"{r['med_r2']:.4f}", f"{r['med_size']:.1f}", f"{r['med_t']:.1f}s", int(r["n_ds"])]
                )
            out.append("Published SRBench 2021 methods on the same 3 seeds:")
            out.append("")
            out.append(md_table(["Method", "Type", "Median R²", "Median size", "Median time", "Datasets"], p_rows))
            out.append("")
    return "\n".join(out)


def _round_floats(ex: sp.Expr) -> sp.Expr:
    ex2 = ex
    for a in list(sp.preorder_traversal(ex)):
        if isinstance(a, sp.Float):
            if abs(float(a)) < 1e-4:
                ex2 = ex2.subs(a, sp.Integer(0))
            else:
                ex2 = ex2.subs(a, sp.Float(round(float(a), 3), 3))
    return ex2


def _sym_check_one(pred_str: str, true_str: str, r2: float, cols: list[str] | None = None) -> tuple[bool, int]:
    """Official SRBench assess_symbolic_model check with 2s SIGALRM guard."""

    def handler(signum, frame):
        raise TimeoutError()

    loc = {c: sp.Symbol(c) for c in (cols or [])}
    try:
        pred = sp.parse_expr(pred_str, local_dict=loc)
        pred_clean = _round_floats(pred)
        comp = sum(1 for _ in sp.preorder_traversal(pred_clean))
    except Exception:
        return False, -1
    if r2 <= 0.5:
        return False, comp

    old = signal.signal(signal.SIGALRM, handler)
    signal.alarm(2)
    try:
        true = sp.parse_expr(true_str, local_dict=loc)
        sym_diff = _round_floats(true - pred_clean)
        if sym_diff == 0 or sym_diff.is_constant():
            return True, comp
        sym_frac = _round_floats(pred_clean / true)
        if sym_frac.is_constant():
            return True, comp
        sym_diff_s = _round_floats(sp.simplify(sym_diff, ratio=1))
        if sym_diff_s == 0 or sym_diff_s.is_constant():
            return True, comp
        sym_frac_s = _round_floats(sp.simplify(sym_frac, ratio=1))
        if sym_frac_s.is_constant():
            return True, comp
        return False, comp
    except Exception:
        return False, comp
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def _sym_worker(item: tuple[str, str, str, float, list[str]]) -> tuple[str, list[Any]]:
    key, pred_str, true_str, r2, cols = item
    ok, comp = _sym_check_one(pred_str, true_str, r2, cols)
    return key, [ok, comp]


def report_2021_gt(do_symbolic: bool = True) -> str:
    df090 = load_runs("2021_gt", "090")
    df0100 = load_runs("2021_gt", "0100")
    if df090.empty and df0100.empty:
        return "No 2021 ground-truth results yet.\n"
    ours = pd.concat([df090, df0100], ignore_index=True)
    pub = pd.read_csv(ROOT / "pub_2021_gt.csv")
    tm = json.loads((ROOT / "gt2021_true_models.json").read_text())
    seeds = sorted(int(s) for s in ours["random_state"].unique())
    noises = sorted(ours["target_noise"].unique())

    # Cache symbolic check results keyed by (dataset, fac_model, r2>0.5) so duplicates run once
    sym_cache_path = ROOT / "gt2021_sym_cache.json"
    sym_cache = json.loads(sym_cache_path.read_text()) if sym_cache_path.exists() else {}
    if do_symbolic:
        import gzip
        gt_dir = Path(os.environ.get("SRBENCH_GT_DATA", ROOT / "data"))
        ds_cols = {}
        todo: dict[str, tuple[str, str, str, float, list[str]]] = {}
        for _, row in ours.iterrows():
            key = f"{row['dataset']}|{int(float(row['r2_test']) > 0.5)}|{row['fac_model']}"
            if key not in sym_cache and key not in todo:
                d = row["dataset"]
                if d not in ds_cols:  # the data are needed only for checks not in the cache
                    with gzip.open(gt_dir / f"{d}.tsv.gz", "rt") as fh:
                        hdr = fh.readline().strip().split("\t")
                    ds_cols[d] = [c for c in hdr if c != "target"]
                todo[key] = (key, row["fac_model"], tm[d]["true_model"], float(row["r2_test"]), ds_cols[d])
        if todo:
            from multiprocessing import get_context

            with get_context("fork").Pool(10) as pool:
                for k, val in pool.imap_unordered(_sym_worker, list(todo.values())):
                    sym_cache[k] = val
            sym_cache_path.write_text(json.dumps(sym_cache))
    ours["sym_sol"] = [
        bool(sym_cache.get(f"{r['dataset']}|{int(float(r['r2_test']) > 0.5)}|{r['fac_model']}", [False, -1])[0])
        for _, r in ours.iterrows()
    ]
    ours["simp_comp"] = [
        int(sym_cache.get(f"{r['dataset']}|{int(float(r['r2_test']) > 0.5)}|{r['fac_model']}", [False, -1])[1])
        for _, r in ours.iterrows()
    ]
    ours["data_group"] = [tm[d]["data_group"] for d in ours["dataset"]]

    out = [f"# SRBench 2021 Ground-Truth (130 datasets: 116 Feynman + 14 Strogatz, seeds={seeds})", ""]
    strat_order = [
        "beamfeat 0.9.0 default",
        "beamfeat 0.10.0 default",
        "beamfeat 0.9.0 shared3",
        "beamfeat 0.10.0 shared3",
        "beamfeat 0.10.0 trig5",
        "beamfeat 0.10.0 trig5_small",
        "beamfeat 0.10.0 smart8",
        "beamfeat 0.10.0 smart8_small",
    ]

    for noise in noises:
        out.append(f"## 2021 Ground-Truth — target_noise = {noise}")
        out.append("")
        p_n = pub[(pub["target_noise"] == noise) & (pub["random_state"].isin(seeds))]
        p_sum = p_n.groupby("algorithm").agg(
            r2_999=("r2_test", lambda s: float((s > 0.999).mean())),
            sym_sol=("symbolic_solution", "mean"),
            med_r2=("r2_test", "median"),
            med_size=("simplified_complexity", "median"),
            med_t=("training time (s)", "median"),
            n=("dataset", "count"),
        )
        o_n = ours[ours["target_noise"] == noise]
        rows = []
        for lbl in strat_order:
            s = o_n[o_n["label"] == lbl]
            if s.empty:
                continue
            r2_999 = float((s["r2_test"] > 0.999).mean())
            sym_sol = float(s["sym_sol"].mean())
            feyn_999 = float((s[s["data_group"] == "Feynman"]["r2_test"] > 0.999).mean())
            stro_999 = float((s[s["data_group"] == "Strogatz"]["r2_test"] > 0.999).mean())
            rk_acc = int((p_sum["r2_999"] > r2_999).sum()) + 1
            rk_sym = int((p_sum["sym_sol"] > sym_sol).sum()) + 1
            rows.append(
                [
                    f"**{lbl}**",
                    f"{rk_acc}/{len(p_sum)+1}",
                    f"{100*r2_999:.1f}%",
                    f"{100*feyn_999:.1f}% / {100*stro_999:.1f}%",
                    f"{rk_sym}/{len(p_sum)+1}",
                    f"{100*sym_sol:.1f}%",
                    f"{s['r2_test'].median():.5f}",
                    f"{s['simp_comp'].median():.1f}",
                    f"{s['fit_cpu'].median():.2f}s",
                    f"{s['total_cpu'].median():.1f}s",
                ]
            )
        out.append(
            md_table(
                [
                    "Beamfeat setting",
                    "Rank (R²>.999)",
                    "R² > 0.999",
                    "Feynman / Strogatz",
                    "Rank (Sym)",
                    "Sym sol",
                    "Median R²",
                    "Simp nodes",
                    "Fit s",
                    "CV+fit s",
                ],
                rows,
            )
        )
        out.append("")
        p_rows = []
        for alg, r in p_sum.sort_values("r2_999", ascending=False).head(8).iterrows():
            p_rows.append(
                [
                    alg,
                    f"{100*r['r2_999']:.1f}%",
                    f"{100*r['sym_sol']:.1f}%",
                    f"{r['med_r2']:.5f}",
                    f"{r['med_size']:.1f}",
                    f"{r['med_t']:.0f}s",
                ]
            )
        out.append(f"Top 8 published SRBench 2021 methods at noise={noise} (same seed={seeds}):")
        out.append("")
        out.append(md_table(["Method", "R² > 0.999", "Sym sol", "Median R²", "Simp nodes", "Med time"], p_rows))
        out.append("")
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["2025", "2021_bb", "2021_gt", "all"], default="all")
    parser.add_argument("--no-symbolic", action="store_true")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    parts = []
    if args.suite in ("2025", "all"):
        parts.append(report_2025())
    if args.suite in ("2021_bb", "all"):
        parts.append(report_2021_bb())
    if args.suite in ("2021_gt", "all"):
        parts.append(report_2021_gt(do_symbolic=not args.no_symbolic))
    text = "\n\n".join(parts)
    if args.out:
        Path(args.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
