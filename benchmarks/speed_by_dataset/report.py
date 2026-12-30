"""Write TABLES.md from results.csv.gz, pair.csv.gz and ../release_comparison/results: python report.py"""
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RELEASES = ["0.4.2", "0.5.0", "0.6.1", "0.7.0", "0.8.3", "0.9.0", "0.10.0", "0.11.0"]
GROUPS = [("suite", "Main suite"), ("highdim", "High-dimensional"), ("large", "Large and high-dimensional"),
          ("comparison", "Comparison study"), ("feynman", "Feynman panel (depth 3)"), ("ladder", "Search depth"),
          ("adversarial", "Adversarial")]
data = pd.read_csv(HERE / "results.csv.gz")  # 0.4.2 to 0.10.0
pair = pd.read_csv(HERE / "pair.csv.gz")  # 0.10.0 and 0.11.0, a later run
data = pd.concat([data, pair[pair["release"] == "0.11.0"]], ignore_index=True)
data["group"], data["name"] = zip(*data["dataset"].str.split("__", n=1), strict=True)
shape = data.groupby(["group", "name"])[["rows", "inputs"]].first()
fastest = data.pivot_table(index=["group", "name"], columns="release", values="seconds", aggfunc="min")[RELEASES]
pair["group"], pair["name"] = zip(*pair["dataset"].str.split("__", n=1), strict=True)
pair = pair.pivot_table(index=["group", "name"], columns="release", values="seconds", aggfunc="min")
fastest["0.11.0"] = fastest["0.10.0"] * pair["0.11.0"] / pair["0.10.0"]  # the machine ran at another speed in the later run
r2 = data.dropna(subset=["r2"]).pivot_table(index=["group", "name"], columns="release", values="r2", aggfunc="first")


def compared(study):
    """The mean score of each dataset and release over the five splits of ../release_comparison.

    Where a release's equation is undefined on a held-out row, the split has no score, and all
    releases are scored on the rows each of them predicts (rescore.py there).
    """
    folder, rows = HERE.parent / "release_comparison/results", []
    rescored = {(r["item"], r["version"]): r["score"] for r in json.loads((folder / "rescore.json").read_text())
                if r["study"] == study and r["config"] == "default"}
    for path in sorted(folder.glob(f"{study}*.jsonl*")):
        with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as lines:
            rows += [r for r in map(json.loads, lines) if r["config"] == "default" and r["version"] in RELEASES]
    frame = pd.DataFrame(rows, columns=["version", "item", "score"])
    frame["score"] = [rescored.get((item, version), score) for item, version, score in zip(frame["item"], frame["version"], frame["score"], strict=True)]
    frame[["name", "split"]] = frame["item"].str.rsplit(":", n=1, expand=True)
    assert np.isfinite(frame["score"]).all()
    assert (frame.groupby(["name", "version"])["split"].nunique() == 5).all() and not frame.duplicated(["version", "item"]).any()
    return pd.concat({study: frame.pivot_table(index="name", columns="version", values="score")}, names=["group"])


r2 = pd.concat([r2, *map(compared, ("suite", "highdim", "feynman"))])
assert set(r2.index) == {key for key in fastest.index if key[0] != "grid"}


def table(values, last, digits, best):
    lines = ["| dataset | rows × inputs | " + " | ".join(RELEASES) + f" | {last} |", "| :-- | --: |" + " --: |" * (len(RELEASES) + 1)]
    for key, row in values.iterrows():
        shown = row.round(digits)
        top = best(shown)
        cells = ["—" if np.isnan(v) else f"**{v:.{digits}f}**" if v == top else f"{v:.{digits}f}" for v in shown]
        change = f"{row['0.11.0'] / row['0.10.0']:.2f}×" if last == "time" else f"{round(row['0.11.0'] - row['0.10.0'], digits) + 0.0:+.3f}"
        lines.append(f"| {key} | {shape.loc[(group, key), 'rows']:,} × {shape.loc[(group, key), 'inputs']:,} | "
                     + " | ".join(cells) + f" | {change} |")
    return lines


out = ["# Fit time and held-out R² per dataset and release", "", "Written by `report.py`; `README.md` reads it. Bold marks the best release of a row; "
       "the last column compares 0.11.0 with 0.10.0.", "", "## Seconds per fit, the fastest of the repeats", "",
       "0.11.0 was timed in a later run, taking turns with 0.10.0; its seconds here are its time over 0.10.0's in that run, times 0.10.0's in the first.", ""]
for group, title in GROUPS:
    part = fastest.loc[group]
    part = part.loc[shape.loc[group].sort_values(["rows", "inputs"]).index]
    ratio = part.div(part["0.10.0"], axis=0)
    mean = np.exp(np.log(ratio).mean())
    out += [f"### {title}", "", *table(part, "time", 2, np.nanmin),
            f"| *time over 0.10.0's, geometric mean of {len(part)}* | | " + " | ".join(f"{mean[r]:.2f}" for r in RELEASES)
            + f" | {mean['0.11.0']:.2f}× |", ""]
shown = r2.reindex(columns=RELEASES).round(3)
tied = shown.nunique(axis=1) == 1
best = shown[~tied].eq(shown[~tied].max(axis=1), axis=0).sum()
out += ["## Held-out R²", "", f"The {(~tied).sum()} datasets on which the releases differ; accuracy for breast_cancer. The mean of five splits for the "
        "main suite, the first high-dimensional sets and the Feynman panel (`../release_comparison/`), one split for the others. On three splits, of "
        "california_housing and communities, an equation of 0.5.0 or 0.6.1 is undefined on one or two rows, which are left out for all.", ""]
rows, ties = [], []
for group, title in GROUPS:
    part = r2.loc[group].reindex(columns=RELEASES)
    part = part.loc[shape.loc[group].loc[part.index].sort_values(["rows", "inputs"]).index]
    same = tied.loc[group].loc[part.index]
    head, body = table(part[~same], "change", 3, np.nanmax)[:2], table(part[~same], "change", 3, np.nanmax)[2:]
    rows += ([] if rows else head) + ([f"| *{title}* |" + " |" * (len(RELEASES) + 2), *body] if body else [])
    if same.any():
        values = shown.loc[group].loc[same.index[same]].max(axis=1)
        ties.append(f"| {title} | " + "; ".join(f"{', '.join(values.index[values == v])} {v:.3f}" for v in sorted(values.unique(), reverse=True)) + " |")
out += [*rows, "| *times best or tied for it* | | " + " | ".join(str(best[r]) for r in RELEASES) + " | |", "",
        f"On the other {tied.sum()} every release that was run gives the same score to three decimals:", "", "| group | datasets |", "| :-- | :-- |", *ties, ""]
grid = pair.loc["grid", ["0.10.0", "0.11.0"]].reset_index()
grid[["kind", "rows", "inputs"]] = grid["name"].str.split("_", expand=True)
grid["ratio"] = grid["0.11.0"] / grid["0.10.0"]
grid = grid.astype({"rows": int, "inputs": int})
out += ["## 0.11.0's time over 0.10.0's, by rows and inputs", "",
        "Seconds, 0.10.0 → 0.11.0, on simulated data: the mean of a law the search can write and one it cannot.", "",
        "| rows | " + " | ".join(f"{p} inputs" for p in (2, 5, 10, 20)) + " |", "| --: |" + " --: |" * 4]
for n, part in grid.groupby("rows"):
    cells = part.groupby("inputs")[["0.10.0", "0.11.0"]].mean()
    out.append(f"| {n:,} | " + " | ".join(f"{a:.2f} → {b:.2f} ({b / a:.2f}×)" for a, b in cells.to_numpy()) + " |")
(HERE / "TABLES.md").write_text("\n".join(out) + "\n")
