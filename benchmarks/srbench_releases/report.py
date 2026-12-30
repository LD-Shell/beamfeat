"""Write TABLES.md from the records of run.py and the ten recorded seeds: python report.py"""
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RELEASES = ["0.9.0", "0.10.0", "0.11.0"]


def read(version):
    path = HERE / f"results_{version}.jsonl"
    with (path.open() if path.exists() else gzip.open(f"{path}.gz", "rt")) as lines:
        return pd.DataFrame(map(json.loads, lines))


def bold(values, digits, smaller=False, unit=""):
    shown = [None if v is None or np.isnan(v) else round(v, digits) for v in values]
    known = [v for v in shown if v is not None]
    best = (min if smaller else max)(known) if len(set(known)) > 1 else None
    return ["—" if v is None else f"**{v:,.{digits}f}{unit}**" if v == best else f"{v:,.{digits}f}{unit}" for v in shown]


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "| :-- |" + " --: |" * (len(head) - 1), *("| " + " | ".join(r) + " |" for r in rows), ""]


data = pd.concat(map(read, RELEASES), ignore_index=True)
assert not data.duplicated(["version", "panel", "dataset", "seed", "noise", "setting"]).any()
data["accurate"] = data["r2"] > 0.999
out = ["# SRBench, 0.9.0 to 0.11.0", "", "Written by `report.py`; `README.md` reads it. Bold marks the best release of a row.", ""]

# Ten seeds, one setting: 0.10.0's recorded fits, and 0.11.0's two steps on the same searches.
laws = pd.read_csv(HERE.parent / "exact_form/results/laws.csv.gz")
laws = laws[laws["setting"].isin(["default", "exact"])].assign(exact=lambda d: d["exact"].astype(bool), accurate=lambda d: d["r2"] > 0.999)
means = laws.groupby(["noise", "setting", "law"])[["exact", "accurate"]].mean()
draws = np.random.default_rng(0).integers(0, 130, (10_000, 130))
rows = []
for noise in (0, 0.001, 0.01, 0.1):
    cells = [f"{noise:g}"]
    for metric in ("exact", "accurate"):
        old, new = (100 * means.loc[(noise, s), metric].to_numpy() for s in ("default", "exact"))
        low, high = np.percentile((new - old)[draws].mean(axis=1), [2.5, 97.5])
        cells += [*bold([old.mean(), new.mean()], 1, unit="%"), f"+{(new - old).mean():.1f} ({low:.1f} to {high:.1f})"]
    rows.append(cells)
wide = laws.pivot(index=["noise", "law", "seed"], columns="setting", values="exact").astype(bool)
out += ["## Ground truth: 130 laws, ten seeds, depth 3 with sine and cosine", "",
        *table(["noise", "exact, 0.10.0", "0.11.0", "points (95%)", "R² > 0.999, 0.10.0", "0.11.0", "points (95%)"], rows),
        f"Of {len(wide):,} splits 0.11.0 gained the exact formula in {(wide['exact'] & ~wide['default']).sum():,} and lost it in "
        f"{(~wide['exact'] & wide['default']).sum():,}. 0.9.0 has no sine or cosine.", ""]

# One seed, every release fitted beside the others.
gt = data[data["panel"] == "gt"]
for setting, title in (("default", "default settings"), ("d3", "`max_depth=3`"), ("d3_trig", "depth 3 with sine and cosine")):
    part = gt[gt["setting"] == setting]
    have = [v for v in RELEASES if v in set(part["version"])]
    rows = []
    for noise, block in part.groupby("noise"):
        g = block.groupby("version").agg(exact=("exact", "mean"), accurate=("accurate", "mean"), r2=("r2", "median"),
                                         nodes=("nodes", "median"), n=("r2", "size"))
        assert (g["n"] == 130).all(), g
        rows += [[f"{noise:g}", "exact formulas", *bold(100 * g["exact"].reindex(have), 1, unit="%")],
                 ["", "R² > 0.999", *bold(100 * g["accurate"].reindex(have), 1, unit="%")],
                 ["", "median R²", *bold(g["r2"].reindex(have), 4)],
                 ["", "median size, nodes", *bold(g["nodes"].reindex(have), 1, True)]]
    out += [f"## Ground truth: seed 860, {title}", "", *table(["noise", "measure", *have], rows)]


def accuracy(part, title):
    m = part.groupby(["version", "dataset"])[["r2", "nodes"]].median()
    r2 = m["r2"].unstack(0)[RELEASES]
    count = part.groupby(["version", "dataset"])["seed"].nunique()
    assert count.nunique() == 1 and not r2.isna().any().any()
    rows = [["median R²", *bold(r2.median(), 3)], ["mean R²", *bold(r2.mean(), 3)],
            ["median size, nodes", *bold(m["nodes"].unstack(0)[RELEASES].median(), 1, True)]]
    change = r2["0.11.0"] - r2["0.9.0"]
    rows.append(["datasets better / worse than 0.9.0 by 0.005", "", *(f"{(d > 0.005).sum()} / {(d < -0.005).sum()}" for d in
                                                                    (r2["0.10.0"] - r2["0.9.0"], change))])
    moved = change[change.abs() > 0.005].sort_values()
    text = "; ".join(f"{d} {r2.loc[d, '0.9.0']:.3f} → {r2.loc[d, '0.11.0']:.3f}" for d in moved.index)
    return [f"### {title}: {len(r2)} datasets, {count.iloc[0]} splits", "", *table(["measure", *RELEASES], rows),
            *([f"Changed by more than 0.005: {text}.", ""] if text else [])]


bb, new = (data[(data["panel"] == p) & (data["setting"] == "default")] for p in ("bb", "2025"))
fri = bb["dataset"].str.contains("_fri_c")
first = new["dataset"].str.startswith("first_principles")
out += ["## Accuracy at the default settings", "", "Each dataset's median over its splits, then the median or mean over datasets.", "",
        *accuracy(bb, "SRBench 2021 black box"), *accuracy(bb[~fri], "of them, outside the `fri_c` simulations"),
        *accuracy(bb[fri], "of them, the `fri_c` (Friedman) simulations"),
        *accuracy(new[~first], "SRBench 2025 black box"), *accuracy(new[first], "SRBench 2025 first principles")]

# Tuned as SRBench tunes: six settings by three-fold cross-validation, then one refit. 0.10.0 was 0.9.1 while in development.
sweep = pd.read_csv(HERE.parent / "srbench_versions/splits.csv")
parts = [sweep[sweep["method"] == method].assign(version=version) for version, method in (("0.9.0", "090_shared"), ("0.10.0", "091_shared"))]
parts.append(pd.read_csv(HERE / "tuned_0.11.0.csv").assign(version="0.11.0"))
tuned = pd.concat(parts, ignore_index=True)
assert (tuned.groupby("version")["r2"].size() == 125).all()
assert tuned.groupby(["dataset", "seed"])["version"].nunique().eq(3).all()
out += ["## Accuracy when tuned as SRBench tunes", "", "SRBench 2025, five splits: six settings by cross-validation on three folds (two on Kepler's four rows), then one refit. "
        "0.10.0 ran as 0.9.1.dev0, its development version.", ""]
physics = tuned["dataset"].str.startswith("first_principles")
for part, title in ((tuned[~physics], "black box"), (tuned[physics], "first principles")):
    m = part.groupby(["version", "dataset"])[["r2", "nodes"]].median()
    r2 = m["r2"].unstack(0)[RELEASES]
    out += [f"### SRBench 2025 {title}: {len(r2)} datasets", "",
            *table(["measure", *RELEASES], [
                ["median R²", *bold(r2.median(), 3)], ["mean R²", *bold(r2.mean(), 3)],
                ["median size, nodes", *bold(m["nodes"].unstack(0)[RELEASES].median(), 1, True)],
                ["datasets better / worse than 0.9.0 by 0.005", "", *(f"{(d > 0.005).sum()} / {(d < -0.005).sum()}" for d in
                                                                    (r2["0.10.0"] - r2["0.9.0"], r2["0.11.0"] - r2["0.9.0"]))]])]

# The fits above ran beside other work. These took turns on the same cores (timing.py).
times = pd.read_csv(HERE / "times.csv")
rows = []
for panel, setting, noise, title in (("gt", "default", 0, "33 laws, default settings"), ("gt", "default", 0.1, "the same at noise 0.1"),
                                     ("gt", "d3", 0, "33 laws, `max_depth=3`"), ("gt", "d3", 0.1, "the same at noise 0.1"),
                                     ("bb", "default", 0, "122 black-box datasets, default settings")):
    t = times[(times["panel"] == panel) & (times["setting"] == setting) & (times["noise"] == noise)]
    t = t.assign(version=t["version"].str.removesuffix(".dev0")).pivot(index="dataset", columns="version", values="seconds")[RELEASES]
    assert len(t) == (33 if panel == "gt" else 122) and not t.isna().any().any()
    ratio = np.exp(np.log(t.div(t["0.9.0"], axis=0)).mean())
    rows.append([title, *bold(t.median(), 2, True), *(f"{ratio[v]:.2f}" for v in RELEASES[1:])])
out += ["## Fit time", "", "Median CPU seconds of one fit, the releases taking turns on the same cores, and the geometric mean of the ratios to 0.9.0.", "",
        *table(["fits", *RELEASES, "0.10.0 / 0.9.0", "0.11.0 / 0.9.0"], rows)]
(HERE / "TABLES.md").write_text("\n".join(out).rstrip() + "\n")
