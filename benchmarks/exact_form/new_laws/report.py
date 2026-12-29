"""Write TABLES.md, the plan's five conditions and the tables behind them, from results/*.csv.gz.

    python report.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
KEY = ["law", "seed", "noise"]
NAMES = {"default": "`exact_form=False`", "whole": "whole equation only", "round": "rounding only", "exact": "`exact_form`"}
RUNS = {
    "default": "1,000 rows, the default search, five seeds",
    "200": "200 rows, the default search, three seeds",
    "srbench": "1,000 rows, SRBench's search settings (`max_depth=3`, fitted frequencies), three seeds",
}


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "| :-- |" + " --: |" * (len(head) - 1),
            *("| " + " | ".join(str(c) for c in row) + " |" for row in rows), ""]


def interval(gap):
    """Mean of a per-split difference in points, laws weighted equally, and its 95% interval over laws."""
    law = 100 * gap.groupby("law").mean().to_numpy(float)
    draws = law[np.random.default_rng(0).integers(0, len(law), (10_000, len(law)))].mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return f"{law.mean():+.1f} ({low:.1f} to {high:.1f})"


def family(law):
    return "random formulas" if law.startswith("Livermore2") else "ODEBench" if law.startswith("ode") else "classic"


def load(name):
    data = pd.read_csv(HERE / "results" / f"{name}.csv.gz")
    failed = data[data["setting"] == "error"][KEY].drop_duplicates()
    data = data[data["setting"] != "error"].copy()
    for column in ("exact", "right_terms"):
        data[column] = data[column].astype(str).eq("True").astype(float)
    return data, failed, lambda c: data.pivot_table(index=KEY, columns="setting", values=c, aggfunc="first").astype(float)


def laws(name):
    data, failed, wide = load(name)
    exact, terms, r2, seconds = (wide(c) for c in ("exact", "right_terms", "r2", "cpu"))
    noises = sorted(data["noise"].unique())
    out = [f"## {RUNS[name]}", "",
           f"{data['law'].nunique()} laws and {len(exact):,} splits. In {len(failed)} more splits, of {failed['law'].nunique()} "
           "laws, the law itself is not finite on the training rows.", ""]
    head = ["", *(f"noise {z:g}" for z in noises)]
    for title, values in (("Exact formula printed", exact), ("Right terms, whatever their constants", terms)):
        rates = 100 * values.groupby("noise").mean()
        out += table([title, *head[1:]], [[NAMES[s], *(f"{rates.loc[z, s]:.1f}%" for z in noises)] for s in NAMES])
    gap = exact["exact"] - exact["default"]
    out += [f"Exact formulas, points gained by `exact_form` (95% interval over laws): {interval(gap)} over the noise levels; "
            + "; ".join(f"noise {z:g} {interval(g)}" for z, g in gap.groupby("noise")) + ".", "",
            f"Splits that gained the exact formula: {(gap > 0).sum()}; that lost it: {(gap < 0).sum()} "
            f"({100 * (gap < 0).mean():.2f}%).", ""]
    means = r2.groupby(["noise", "law"]).mean()
    change = means["exact"] - means["default"]
    out += table(["Laws whose mean test R² moved by more than 0.005", "up", "down", "largest fall"],
                 [[f"noise {z:g}", (g > 0.005).sum(), (g < -0.005).sum(), f"{g.min():.3f} ({g.idxmin()[1]})"]
                  for z, g in change.groupby("noise")])
    ratio = seconds["exact"] / seconds["default"]
    out += [f"Fit time: median {ratio.median():.2f} times, at most {ratio.max():.1f}; median seconds "
            f"{seconds['default'].median():.2f} and {seconds['exact'].median():.2f}.", ""]
    kinds = exact.reset_index()
    kinds["family"] = kinds["law"].map(family)
    rates, counts = 100 * kinds.groupby(["family", "noise"])[["default", "exact"]].mean(), kinds.groupby("family")["law"].nunique()
    return out + table(["Exact formula, `exact_form=False` / `exact_form`", *head[1:]],
                       [[f"{f} ({n} laws)", *(f"{rates.loc[(f, z), 'default']:.1f} / {rates.loc[(f, z), 'exact']:.1f}%" for z in noises)]
                        for f, n in counts.items()])


def tables():
    data = pd.read_csv(HERE / "results" / "tables.csv.gz")
    r2, seconds = (data.pivot_table(index=["table", "seed"], columns="setting", values=c) for c in ("r2", "cpu"))
    gap, ratio = (r2["exact"] - r2["default"]).groupby("table").mean(), seconds["exact"] / seconds["default"]
    simulated = gap.index.str.contains("_fri_")
    rows = [[label, len(g), f"{(g > 0.005).sum()} / {(g < -0.005).sum()}", f"{g.abs().max():.1e}"]
            for label, g in (("others", gap[~simulated]), ("Friedman simulations (`fri`)", gap[simulated]))]
    return ["## PMLB regression tables with more than seven inputs, five splits", "",
            *table(["tables", "number", "mean held-out R² up / down by 0.005", "largest change"], rows),
            f"Fit time: median {ratio.median():.2f} times, at most {ratio.max():.2f}.", ""]


if __name__ == "__main__":
    lines = ["# exact_form on new laws: tables", "", "Written by `report.py`; `README.md` reads them.", ""]
    for name in RUNS:
        lines += laws(name)
    (HERE / "TABLES.md").write_text("\n".join([*lines, *tables()]).rstrip() + "\n")
