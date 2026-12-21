"""Tables of the partial scorer against the default on SRBench, from results/srbench_*.jsonl.gz.

Ground truth: the default scorer's fits and symbolic verdicts are the archive of
../srbench_2021_gt/ (records.jsonl.gz), read in place. Rates follow SRBench: a
law's rate over the seeds, then the mean over laws. Ranks count the published
methods with a strictly higher rate, from the pub_2021_gt.csv that
../srbench_2021_gt/fetch_published.py writes there. Black box and 2025: each
dataset's median R² over its splits, then the mean over datasets; better and
worse need a change of more than 0.005. Intervals resample laws or datasets
10,000 times.

Usage: python -I srbench_report.py > results/srbench_report.txt
"""

import gzip
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
GT = HERE.parent / "srbench_2021_gt"
RESULTS = HERE / "results"
KEY = ["dataset", "seed", "noise"]
NOISES = [0.0, 0.001, 0.01, 0.1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def records(name):
    with gzip.open(RESULTS / f"srbench_{name}.jsonl.gz", "rt") as handle:
        return pd.DataFrame([json.loads(line) for line in handle])


def archived_default():
    """The fixed run of ../srbench_2021_gt/, with that study's cached verdicts."""
    runs, cache = [], {}
    with gzip.open(GT / "records.jsonl.gz", "rt") as handle:
        for line in handle:
            item = json.loads(line)
            if item["path"] == "gt2021_sym_cache.json":
                cache = json.loads(item["text"])
            elif item["path"].startswith("runs/2021_gt/0100_fixed_d3_trig/"):
                rec = json.loads(item["text"])
                fit = rec["strategies"]["d3_trig_fixed"]
                runs.append(dict(dataset=rec["dataset"], seed=rec["seed"], noise=rec["target_noise"],
                                 r2=fit["r2_test"], fac_model=fit["fac_model"]))
    df = pd.DataFrame(runs)
    keys = (f"{d}|{int(float(r) > 0.5)}|{m}" for d, r, m in zip(df["dataset"], df["r2"], df["fac_model"]))
    df["exact"] = [bool(cache[k][0]) for k in keys]
    return df


def ground_truth(sf):
    part = records("gt").set_index(KEY).sort_index()
    base = archived_default().set_index(KEY).sort_index()
    assert part.index.equals(base.index), "the partial run must have every split of the archived one"
    pub = pd.read_csv(GT / "pub_2021_gt.csv")
    seeds = sorted(int(s) for s in part.index.get_level_values("seed").unique())
    laws = sorted(part.index.get_level_values("dataset").unique())
    draws = np.random.default_rng(0).integers(0, len(laws), size=(10_000, len(laws)))
    print(f"## Ground truth: {len(laws)} laws, {len(seeds)} seeds, fixed d3_trig, {len(part)} paired splits\n")
    print("| Noise | Exact, default | Exact, partial | Change, points (95%) | Laws partial more / fewer "
          "| Splits exact only default / only partial | Models changed | Rank of 15, default / partial "
          "| R² > 0.999, default / partial |")
    print("| --: | --: | --: | --: | --: | --: | --: | --: | --: |")
    for noise in NOISES:
        b, p = base.xs(noise, level="noise"), part.xs(noise, level="noise")
        bl = b.groupby("dataset")["exact"].mean().reindex(laws).to_numpy(float)
        pl = p.groupby("dataset")["exact"].mean().reindex(laws).to_numpy(float)
        lo, hi = np.percentile((pl - bl)[draws].mean(axis=1), [2.5, 97.5])
        published, _, _, _ = sf.published(pub, noise, seeds)
        print(
            f"| {noise} | {100 * bl.mean():.1f}% | {100 * pl.mean():.1f}% | {100 * (pl.mean() - bl.mean()):+.1f} "
            f"({100 * lo:+.1f} to {100 * hi:+.1f}) | {int((pl > bl).sum())} / {int((pl < bl).sum())} | "
            f"{int((b['exact'] & ~p['exact']).sum())} / {int((p['exact'] & ~b['exact']).sum())} | "
            f"{int((b['fac_model'] != p['fac_model']).sum())} of {len(b)} | {sf.rank(published, bl.mean())} / "
            f"{sf.rank(published, pl.mean())} | {100 * (b['r2'] > 0.999).mean():.1f}% / "
            f"{100 * (p['r2'] > 0.999).mean():.1f}% |"
        )
    flips = base["exact"] != part["exact"]
    print(f"\nSplits whose verdict differs, by law ({int(flips.sum())} in all):")
    for law, group in base[flips].groupby(level="dataset"):
        only_default = int(group["exact"].sum())
        print(f"  {law}: exact only with the default on {only_default}, only with the partial scorer on "
              f"{len(group) - only_default}")
    timing(base, part)


def timing(base, part):
    t = records("timing")
    print("\nFit time, both scorers interleaved in one pool on 40 laws at seed 860 (partial / default):")
    for noise in (0.0, 0.1):
        sub = t[t["noise"] == noise]
        ratio = sub.loc[sub["scorer"] == "partial", "fit_cpu"].sum() / sub.loc[sub["scorer"] == "default", "fit_cpu"].sum()
        print(f"  noise {noise}: {ratio:.2f}")
    ratio = t.loc[t["scorer"] == "partial", "fit_cpu"].sum() / t.loc[t["scorer"] == "default", "fit_cpu"].sum()
    print(f"  both: {ratio:.2f}")
    same = sum(
        (part if r.scorer == "partial" else base).loc[(r.dataset, r.seed, r.noise), "fac_model"] == r.fac_model
        for r in t.itertuples()
    )
    print(f"  fits of the timing run equal to the recorded ones: {same} of {len(t)}")


def paired(name, title, group_of):
    df = records(name)
    print(f"\n## {title}")
    for setting in ("default", "d3_trig"):
        rows = df[df["setting"] == setting]
        b = rows[rows["scorer"] == "default"].set_index(["dataset", "seed"]).sort_index()
        p = rows[rows["scorer"] == "partial"].set_index(["dataset", "seed"]).sort_index()
        assert b.index.equals(p.index)
        names = b.index.get_level_values("dataset")
        print(f"\n### {setting}: {len(b)} paired splits\n")
        print("| Group | Datasets | Mean R², default → partial | Mean change (95%) | Better / worse / within 0.005 "
              "| Fits changed | Fit time, partial / default |")
        print("| :-- | --: | --: | --: | --: | --: | --: |")
        rng = np.random.default_rng(0)
        groups = sorted({group_of(d) for d in names})
        for group in groups + ["all"]:
            mask = np.array([group in ("all", group_of(d)) for d in names])
            mb = b[mask].groupby("dataset")["r2"].median()
            mp = p[mask].groupby("dataset")["r2"].median().reindex(mb.index)
            delta = (mp - mb).to_numpy()
            lo, hi = np.percentile(delta[rng.integers(0, len(delta), size=(10_000, len(delta)))].mean(axis=1),
                                   [2.5, 97.5])
            better, worse = int((delta > 0.005).sum()), int((delta < -0.005).sum())
            print(f"| {group} | {len(mb)} | {mb.mean():.4f} → {mp.mean():.4f} | {delta.mean():+.4f} "
                  f"({lo:+.4f} to {hi:+.4f}) | {better} / {worse} / {len(delta) - better - worse} | "
                  f"{int((b[mask]['fac_model'] != p[mask]['fac_model']).sum())} of {int(mask.sum())} | "
                  f"{p[mask]['fit_cpu'].sum() / b[mask]['fit_cpu'].sum():.2f} |")
        mb, mp = b.groupby("dataset")["r2"].median(), p.groupby("dataset")["r2"].median()
        n_train = b.groupby("dataset")["n_train"].first()
        moved = (mp - mb)[(mp - mb).abs() > 0.005].sort_values()
        print("\nDatasets whose median moved by more than 0.005 (training rows; default → partial):")
        for group in groups:
            items = [d for d in moved.index if group_of(d) == group]
            print(f"  {group}: " + ("; ".join(f"{d} ({n_train[d]}) {mb[d]:.3f} → {mp[d]:.3f}" for d in items) or "none"))
        if name == "2025":
            print("Per split, for those datasets:")
            for d in moved.index:
                pairs = "  ".join(f"{x:.3f} → {y:.3f}" for x, y in zip(b.loc[d, "r2"], p.loc[d, "r2"]))
                print(f"  {d}: {pairs}")
    if name == "2025":
        stored = pd.read_csv(HERE.parent / "srbench_versions" / "datasets.csv")
        stored = stored[stored["method"] == "091_default"].set_index("dataset")["r2"]
        mine = df[(df["setting"] == "default") & (df["scorer"] == "default")].groupby("dataset")["r2"].median()
        same = int((abs(mine - stored.reindex(mine.index)) < 1e-9).sum())
        print(f"\nDefault arm: dataset medians equal to ../srbench_versions/'s 0.9.1 default on {same} of {len(mine)}")


def main():
    sf = load_module("score_fixed", GT / "score_fixed.py")
    ground_truth(sf)
    paired("bb", "Black box: SRBench 2021's 122 datasets, ten seeds, X and y standardised",
           lambda d: "Friedman (fri_c*)" if "_fri_c" in d else "other 60")
    paired("2025", "2025 panel: 25 datasets, five splits, raw columns",
           lambda d: "first principles" if d.startswith("first_principles") else "black box")


if __name__ == "__main__":
    main()
