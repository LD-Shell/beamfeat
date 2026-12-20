"""Score the fixed-setting run next to the selection run and the published methods.

Exact solutions use analyze_srbench.py's own symbolic check and share its cache.
Ranks count the published methods with a strictly higher rate on the same
seeds, as analyze_srbench.py does. Three parts:

1. Seed 860: the fixed setting next to `default` and `trig5_small`.
2. Every seed the fixed run has: rates computed as SRBench's ground-truth
   analysis does (per law over the seeds, then the mean over laws), ranked
   against the published methods on the same seeds. Also a 95% bootstrap
   interval over laws, the gap to the best published method, the seeds at
   which beamfeat is ahead, tied or behind, and the ranks when missing
   published rows count as failures.
3. Checks at seed 860: overlap with `trig5_small`, and that the fixed fits
   reproduce the selection run wherever its cross-validation picked the same
   configuration.

Run run_fixed.py first, or unpack the archived runs with records.py.
Usage: python -I score_fixed.py [--config d3_trig]
"""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import os
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("analyze_srbench", HERE / "analyze_srbench.py")
ana = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ana  # so the worker pool can pickle its check function
_spec.loader.exec_module(ana)

GT_DIR = Path(os.environ.get("SRBENCH_GT_DATA", HERE / "data"))  # read only for uncached checks


def sym_key(row: pd.Series) -> str:
    return f"{row['dataset']}|{int(float(row['r2_test']) > 0.5)}|{row['fac_model']}"


def add_exact(df: pd.DataFrame, true_models: dict) -> pd.DataFrame:
    cache_path = HERE / "gt2021_sym_cache.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    columns: dict[str, list[str]] = {}
    todo: dict[str, tuple] = {}
    for _, row in df.iterrows():
        key = sym_key(row)
        if key in cache or key in todo:
            continue
        d = row["dataset"]
        if d not in columns:
            with gzip.open(GT_DIR / f"{d}.tsv.gz", "rt") as fh:
                columns[d] = [c for c in fh.readline().strip().split("\t") if c != "target"]
        todo[key] = (key, row["fac_model"], true_models[d]["true_model"], float(row["r2_test"]), columns[d])
    if todo:
        with get_context("fork").Pool(8) as pool:
            for key, val in pool.imap_unordered(ana._sym_worker, list(todo.values())):
                cache[key] = val
        cache_path.write_text(json.dumps(cache))
    print(f"Symbolic checks run: {len(todo)} (the rest were cached)\n")
    df = df.copy()
    df["exact"] = [bool(cache.get(sym_key(r), [False])[0]) for _, r in df.iterrows()]
    return df


def published(pub: pd.DataFrame, noise: float, seeds: list[int]):
    """Published rates as SRBench's ground-truth analysis computes them
    (postprocessing/groundtruth_results.ipynb): each method's rate on each law over
    the seeds it has for that law, then the mean over the laws it has.

    Returns the exact and R² > 0.999 rates, the rows used (with an `acc` column),
    and the per-law exact rates (methods × laws, NaN where a method has no row)."""
    p = pub[(pub["target_noise"] == noise) & (pub["random_state"].isin(seeds))].copy()
    p["symbolic_solution"] = p["symbolic_solution"].astype(float)
    p["acc"] = (p["r2_test"] > 0.999).astype(float)
    per_law = p.groupby(["algorithm", "dataset"])[["symbolic_solution", "acc"]].mean()
    exact = per_law["symbolic_solution"].groupby(level="algorithm").mean()
    acc = per_law["acc"].groupby(level="algorithm").mean()
    return exact, acc, p, per_law["symbolic_solution"].unstack()


def published_strict(p: pd.DataFrame, column: str, laws: list[str]) -> pd.Series:
    """Rates with missing published rows counted as failures: each method's successes on
    a law over the number of seeds that method has at this noise level, and a law with
    no row at all counts as 0. Whole seeds a method lacks are not counted against it."""
    n_seeds = p.groupby("algorithm")["random_state"].nunique()
    wins = p.groupby(["algorithm", "dataset"])[column].sum().unstack().reindex(columns=laws).fillna(0.0)
    return wins.div(n_seeds, axis=0).mean(axis=1)


def seed_860(df: pd.DataFrame, pub: pd.DataFrame, fixed_name: str) -> None:
    print("## Seed 860\n")
    print("Rank = 1 + published methods with a strictly higher rate.\n")
    print("| Noise | Setting | Exact | Rank | R² > 0.999 | Rank | Median CPU s |")
    print("| --: | :-- | --: | --: | --: | --: | --: |")
    d860 = df[df["random_state"] == 860]
    for noise in sorted(d860["target_noise"].unique()):
        p_exact, p_acc, _, _ = published(pub, noise, [860])
        n_methods = len(p_exact) + 1
        for name in (fixed_name, "default", "trig5_small"):
            sub = d860[(d860["target_noise"] == noise) & (d860["strategy"] == name)]
            k, n = int(sub["exact"].sum()), len(sub)
            acc = float((sub["r2_test"] > 0.999).mean())
            print(
                f"| {noise} | {name} | {k}/{n} ({100 * k / n:.1f}%) | {int((p_exact > k / n).sum()) + 1}/{n_methods} | "
                f"{100 * acc:.1f}% | {int((p_acc > acc).sum()) + 1}/{n_methods} | {sub['total_cpu'].median():.1f} |"
            )
        best = p_exact.idxmax()
        print(f"| {noise} | best published: {best} | {100 * p_exact[best]:.1f}% | | | | |")


N_BOOT = 10_000


def rank(rates: pd.Series, value: float) -> str:
    return f"{int((rates > value).sum()) + 1}/{len(rates) + 1}"


def all_seeds(df: pd.DataFrame, pub: pd.DataFrame, fixed_name: str) -> None:
    fx = df[df["strategy"] == fixed_name]
    seeds = sorted(int(s) for s in fx["random_state"].unique())
    laws = sorted(fx["dataset"].unique())
    draws = np.random.default_rng(0).integers(0, len(laws), size=(N_BOOT, len(laws)))
    print(f"\n## All seeds of the fixed run ({len(seeds)}: {', '.join(map(str, seeds))})\n")
    print("Rates as SRBench's ground-truth analysis computes them: per law over the seeds a")
    print("method has, then the mean over laws (beamfeat has every law at every seed). The 95%")
    print(f"intervals resample the {len(laws)} laws ({N_BOOT:,} draws; paired for the gap). Seeds")
    print("ahead / tied / behind compare beamfeat with the best published method at each seed.\n")
    rows_a, rows_b, notes = [], [], []
    for noise in sorted(fx["target_noise"].unique()):
        p_exact, p_acc, p, p_law = published(pub, noise, seeds)
        sub = fx[fx["target_noise"] == noise]
        counts = sub.groupby("random_state").size()
        if counts.min() != counts.max() or counts.min() != len(laws):
            notes.append(f"warning: noise {noise} has {counts.min()}–{counts.max()} splits per seed")
        b_law = sub.groupby("dataset")["exact"].mean().reindex(laws).to_numpy(dtype=float)
        exact, acc = float(b_law.mean()), float((sub["r2_test"] > 0.999).mean())
        boot_b = b_law[draws].mean(axis=1)
        lo, hi = np.percentile(boot_b, [2.5, 97.5])

        per_seed = sub.groupby("random_state")["exact"].mean()
        pub_seed = p.groupby(["random_state", "algorithm"])["symbolic_solution"].mean().unstack()
        tally = {"ahead": 0, "tied": 0, "behind": 0}
        for s, v in per_seed.items():
            best = pub_seed.loc[s].dropna()
            where = "ahead" if v > best.max() else "tied" if v == best.max() else "behind"
            tally[where] += 1
            if where != "ahead":
                few = f", {len(best)} published methods at this seed" if len(best) < len(p_exact) else ""
                notes.append(
                    f"noise {noise}, seed {s}: beamfeat {100 * v:.1f}% {where}, "
                    f"{best.idxmax()} {100 * best.max():.1f}%{few}"
                )
        rows_a.append(
            f"| {noise} | {100 * exact:.1f}% | {100 * lo:.1f}–{100 * hi:.1f}% | "
            f"{100 * per_seed.min():.1f}–{100 * per_seed.max():.1f}% | {rank(p_exact, exact)} | "
            f"{tally['ahead']} / {tally['tied']} / {tally['behind']} | {100 * acc:.1f}% | {rank(p_acc, acc)} |"
        )

        top_alg = p_exact.idxmax()
        t_law = p_law.loc[top_alg].reindex(laws).to_numpy(dtype=float)
        gap = boot_b - np.nanmean(t_law[draws], axis=1)
        glo, ghi = np.percentile(gap, [2.5, 97.5])
        known = ~np.isnan(t_law)
        more, less = int((b_law[known] > t_law[known]).sum()), int((b_law[known] < t_law[known]).sum())
        top3 = ", ".join(f"{a} {100 * v:.1f}%" for a, v in p_exact.sort_values(ascending=False).head(3).items())
        rows_b.append(
            f"| {noise} | {top_alg} {100 * p_exact[top_alg]:.1f}% | {100 * (exact - p_exact[top_alg]):+.1f} "
            f"({100 * glo:+.1f} to {100 * ghi:+.1f}) | {more} / {less} / {int(known.sum()) - more - less} | {top3} |"
        )

        s_exact = published_strict(p, "symbolic_solution", laws)
        s_acc = published_strict(p, "acc", laws)
        notes.append(
            f"noise {noise}, missing published rows counted as failures: exact rank {rank(s_exact, exact)} "
            f"(best {s_exact.idxmax()} {100 * s_exact.max():.1f}%), R² > 0.999 rank {rank(s_acc, acc)}"
        )

    print("| Noise | Exact | 95% interval | Per-seed range | Rank | Seeds ahead / tied / behind | R² > 0.999 | Rank |")
    print("| --: | --: | --: | --: | --: | --: | --: | --: |")
    print("\n".join(rows_a))
    print("\nAgainst the best published method on exact solutions. 'Laws' counts the laws each")
    print("solves at more seeds than the other, among the laws that method has.\n")
    print("| Noise | Best published | Gap, points (95% interval) | Laws: beamfeat more / it more / same | Top three published |")
    print("| --: | :-- | --: | --: | :-- |")
    print("\n".join(rows_b))
    print()
    print("\n".join(notes))


def checks(df: pd.DataFrame, fixed: pd.DataFrame, selection: pd.DataFrame, config: str, fixed_name: str) -> None:
    d860 = df[df["random_state"] == 860]
    print("\n## Checks at seed 860\n")
    print("Overlap of exact solutions, fixed vs trig5_small:")
    for noise in sorted(d860["target_noise"].unique()):
        a = set(d860[(d860["target_noise"] == noise) & (d860["strategy"] == fixed_name) & d860["exact"]]["dataset"])
        b = set(d860[(d860["target_noise"] == noise) & (d860["strategy"] == "trig5_small") & d860["exact"]]["dataset"])
        print(f"  noise {noise}: both {len(a & b)}, only fixed {len(a - b)}, only trig5_small {len(b - a)}")
    # Where selection picked this configuration, the fixed fit should be identical.
    fx = fixed[fixed["random_state"] == 860].set_index(["dataset", "target_noise"])
    picked = selection[selection["chosen"] == config].drop_duplicates(["dataset", "target_noise"])
    same = sum(
        fx.loc[(r["dataset"], r["target_noise"]), "fac_model"] == r["fac_model"]
        and fx.loc[(r["dataset"], r["target_noise"]), "r2_test"] == r["r2_test"]
        for _, r in picked.iterrows()
    )
    print(f"\nReproduction: {same}/{len(picked)} splits where selection picked {config} give the identical model and R².")
    print(f"Fixed run: {len(fixed)} splits, {int((fixed['undef'] > 0).sum())} with undefined test predictions.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="d3_trig")
    args = parser.parse_args()
    fixed_name = f"{args.config}_fixed"
    true_models = json.loads((HERE / "gt2021_true_models.json").read_text())
    fixed = ana.load_runs("2021_gt", f"0100_fixed_{args.config}")
    selection = ana.load_runs("2021_gt", "0100")
    df = add_exact(pd.concat([fixed, selection], ignore_index=True), true_models)
    pub = pd.read_csv(HERE / "pub_2021_gt.csv")
    seed_860(df, pub, fixed_name)
    all_seeds(df, pub, fixed_name)
    checks(df, fixed, selection, args.config, fixed_name)


if __name__ == "__main__":
    main()
