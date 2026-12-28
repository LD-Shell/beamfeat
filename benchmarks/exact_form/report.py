"""Write TABLES.md from results/*.csv.gz.

    python report.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
NAMES = {
    "default": "`exact_form=False`", "round": "rounding only", "whole": "whole equation only",
    "exact": "`exact_form`", "tested": "rounding only, `input_test=\"equation\"`",
    "exact_tested": "`exact_form`, `input_test=\"equation\"`",
    "exact_tested_alpha": "`exact_form`, `input_test=\"equation\"`, `parsimony_alpha=0.05`",
}


def read(study):
    return pd.read_csv(HERE / "results" / f"{study}.csv.gz")


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "| :-- |" + " --: |" * (len(head) - 1),
            *("| " + " | ".join(str(c) for c in row) + " |" for row in rows), ""]


def ordered(frame):
    return [s for s in NAMES if s in set(frame["setting"])]


def interval(gaps):
    """95% interval for a mean over laws, resampling the laws."""
    draws = np.random.default_rng(0).integers(0, len(gaps), (10_000, len(gaps)))
    low, high = np.percentile(np.asarray(gaps)[draws].mean(axis=1), [2.5, 97.5])
    return f"{100 * low:+.1f} to {100 * high:+.1f}"


def laws():
    data = read("laws")
    noises = sorted(data["noise"].unique())
    out = ["## Exact formulas, SRBench 2021's 130 ground-truth problems, ten seeds", ""]
    for label, part in (("all 130", data), ("116 Feynman", data[data["law"].str.startswith("feynman")]),
                        ("14 Strogatz", data[data["law"].str.startswith("strogatz")])):
        rows = []
        for setting in ordered(part):
            mine = part[part["setting"] == setting]
            if mine["law"].nunique() < part["law"].nunique():
                continue
            rates = [100 * mine[mine["noise"] == n]["exact"].mean() for n in noises]
            rows.append([NAMES[setting], *(f"{r:.1f}%" for r in rates)])
        out += [f"**{label}**", "", *table(["setting", *(f"noise {n:g}" for n in noises)], rows)]
    rates = data.pivot_table(index="law", columns=["noise", "setting"], values="exact", aggfunc="mean")
    out += ["Gain of `exact_form` over `exact_form=False`, points, 95% interval over laws: "
            + "; ".join(f"noise {n:g} {interval((rates[n]['exact'] - rates[n]['default']).to_numpy())}" for n in noises) + ".", ""]
    wide = data.pivot_table(index=["law", "seed", "noise"], columns="setting", values="exact", aggfunc="first")
    r2 = data.pivot_table(index=["law", "seed", "noise"], columns="setting", values="r2", aggfunc="first")
    won = (wide["exact"].astype(bool) & ~wide["default"].astype(bool)).sum()
    lost = (~wide["exact"].astype(bool) & wide["default"].astype(bool)).sum()
    gain = r2["exact"] - r2["default"]
    out += [f"Of {len(wide):,} splits, `exact_form` won the exact formula on {won:,} and lost it on {lost}; its R² was more "
            f"than 0.001 higher on {(gain > 0.001).sum():,} and lower on {(gain < -0.001).sum()}.", ""]
    return out


def junk():
    data = read("junk")
    out = ["## The same laws with three junk inputs, three seeds", "",
           "Junk: equations that read a junk input. Found: the law's inputs that the equation reads. "
           "Clean: every input of the law and no other.", ""]
    data["clean"] = (data["found"] == 1) & ~data["junk"].astype(bool)
    rows = []
    for noise, part in data.groupby("noise"):
        for setting in ordered(part):
            mine = part[part["setting"] == setting]
            rows.append([f"{noise:.0%}, {NAMES[setting]}", *(f"{100 * mine[c].mean():.1f}%" for c in
                                                             ("junk", "found", "clean", "exact"))])
    return out + table(["noise, setting", "junk", "found", "clean", "exact"], rows)


def real():
    data = read("real")
    out = [f"## {data['dataset'].nunique()} PMLB regression datasets with at most seven inputs", "",
           "Better / worse: datasets whose mean held-out R² over the splits moves by more than 0.005 from that of "
           "`exact_form=False`. Worst: the largest fall.", ""]
    rows = []
    for junk_columns, seeds, first, last in ((0, "0-19", 0, 19), (0, "0-9", 0, 9), (0, "10-19", 10, 19), (3, "0-19", 0, 19)):
        part = data[data["junk_columns"].eq(junk_columns) & data["seed"].between(first, last)]
        means = part.pivot_table(index="dataset", columns="setting", values="r2")
        for setting in ordered(part):
            mine, gap = part[part["setting"] == setting], means[setting] - means["default"]
            rows.append([f"{junk_columns} junk, splits {seeds}, {NAMES[setting]}", f"{means[setting].mean():.3f}",
                         "—" if setting == "default" else f"{(gap > 0.005).sum()} / {(gap < -0.005).sum()}",
                         "—" if setting == "default" else f"{gap.min():+.3f}",
                         "—" if not junk_columns else f"{100 * mine['junk'].mean():.1f}%"])
    return out + table(["junk inputs added, splits, setting", "mean R²", "better / worse", "worst", "junk in equation"], rows)


def null():
    data = read("null")
    noise = data["design"] == "none"
    assert (data["false"] + data["false_whole"])[noise].eq(data["certified"][noise]).all()
    data["fdp"] = (data["false"] + data["false_whole"]) / data["certified"].clip(lower=1)
    rows = [[f"{design}, {NAMES[setting]}", f"{100 * p['fdp'].mean():.1f}%", f"{100 * (p['false_whole'] > 0).mean():.1f}%",
             f"{100 * p['junk'].mean():.1f}%", f"{100 * p['used'].mean():.1f}%"]
            for design, part in data.groupby("design") for setting in ordered(part)
            for p in [part[part["setting"] == setting]]]
    return [f"## False discoveries, {data['seed'].nunique()} replicates of each design", "",
            "FDR of the certified set, at `target_fdr=0.1`; the share of fits with a false whole-equation term; of "
            "equations that read the unrelated column; and of fits that used the whole equation.", "",
            *table(["design, setting", "FDR", "a false whole-equation term", "junk in equation", "whole equation used"], rows)]


if __name__ == "__main__":
    lines = ["# exact_form: tables", "", "Written by `report.py`; `README.md` reads them.", ""]
    for part in (laws, junk, real, null):
        lines += part()
    (HERE / "TABLES.md").write_text("\n".join(lines).rstrip() + "\n")
