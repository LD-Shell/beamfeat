"""Tables for the denominator-guard study: results/summary.md.

Release comparison: each item fitted under the guard as released (default), the proposed change
(fix) and the rule before the guard (none). tecator's documented split, and four laws that divide by an input column.
"""
from __future__ import annotations

import glob
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
STUDIES = ("designs", "stress", "feynman", "suite", "highdim", "junk")
REAL = ("diabetes", "breast_cancer", "mpg", "diamonds", "penguins", "tips", "california_housing",
        "communities", "superconduct", "tecator", "eyedata", "riboflavin")
ARMS = ("fix", "none")
MEASURES = {  # study -> (column, label, kind)
    "designs": [("any_conditional_false", "printed equation has a term outside x0, x1, x2", "rate"),
                ("true_term", "power: x0*x1/x2 printed", "rate")],
    "stress": [("exact", "exact recovery", "rate")],
    "feynman": [("solved", "solved (R² > 0.999)", "rate"), ("exact", "exact form", "rate")],
    "suite": [("recovered", "recovered (synthetic)", "rate"), ("false_feature_rate", "false-feature rate", "mean")],
    "highdim": [],
    "junk": [("junk_equation", "equation with a junk column", "rate")],
}


def fmt(value, digits=3):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    return f"{value:.{digits}f}"


def table(header, rows, align):
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join(align) + " |"]
    return out + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]


def load_release():
    rows = []
    for path in sorted(glob.glob(str(RESULTS / "*_0.8.2_*.jsonl"))):
        for line in open(path):
            r = json.loads(line)
            if "skipped" in r:
                continue
            r["formulas"] = tuple(r.get("formulas") or ())
            r["dataset"] = r["item"].rsplit(":", 1)[0]
            r["any_conditional_false"] = float(r.get("conditional_false", 0) > 0) if r["study"] == "designs" else None
            rows.append(r)
    frame = pd.DataFrame(rows)
    for column in ("exact", "solved", "junk_equation", "true_term", "recovered", "false_feature_rate"):
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def paired(frame, study, arm):
    a = frame[(frame.study == study) & (frame.config == "default")].set_index("item")
    b = frame[(frame.study == study) & (frame.config == arm)].set_index("item")
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    ok = (a["error"].isna() & b["error"].isna()) if "error" in a else pd.Series(True, index=common)
    return a[ok], b[ok]


def release(frame):
    errors = int(frame["error"].notna().sum()) if "error" in frame else 0
    lines = ["## Release comparison, item by item", "",
             f"{frame.item.nunique()} items, {len(frame)} fits, {errors} errors. Each row pairs the same items "
             "fitted with the guard as released and under another rule; a changed equation means the printed "
             "formulas differ. Δ score is the held-out score (R², accuracy for breast_cancer) minus the "
             "released guard's, over the items where both are defined; a score is undefined when the model's "
             "held-out predictions are not all finite.", ""]
    for arm in ARMS:
        rows = []
        for study in STUDIES:
            a, b = paired(frame, study, arm)
            if a.empty:
                continue
            delta = (b.score - a.score).to_numpy(dtype=float)
            finite = delta[np.isfinite(delta)]
            extras = [f"{name}: {fmt(np.nanmean(a[col].astype(float)))} → {fmt(np.nanmean(b[col].astype(float)))}"
                      for col, name, _ in MEASURES[study]]
            undefined = f"{int((~np.isfinite(a.score.astype(float))).sum())} → {int((~np.isfinite(b.score.astype(float))).sum())}"
            rows.append([study, len(a), int((a.formulas != b.formulas).sum()),
                         fmt(float(finite.mean()), 4), fmt(float(finite.min()), 4), fmt(float(finite.max()), 4),
                         undefined, fmt(float((b.printed - a.printed).mean()), 2), "; ".join(extras) or "–"])
        lines += [f"### `{arm}` against the released guard", ""]
        lines += table(["study", "items", "equation changed", "Δ score, mean", "Δ score, worst", "Δ score, best",
                        "score undefined, released → " + arm, "Δ terms", "measures, released → " + arm], rows,
                       ["--", "--:", "--:", "--:", "--:", "--:", "--:", "--:", "--"]) + [""]
    return lines


def changed_fits(frame, dataset, arm):
    changed = total = 0
    for study in ("suite", "highdim"):
        a, b = paired(frame, study, arm)
        mask = a.dataset == dataset
        changed += int((a.formulas[mask] != b.formulas[mask]).sum())
        total += int(mask.sum())
    return changed, total


def real_data(frame):
    lines = ["### Real datasets: held-out score, mean of 5 splits", "",
             "Δ is the mean over splits of the rule's score minus the released guard's. In brackets: splits whose "
             "printed equation differs from the released guard's, and splits whose held-out predictions are not all "
             "finite (score undefined, left out of Δ).", ""]
    rows = []
    for dataset in REAL:
        base, cells = None, []
        for arm in ARMS:
            deltas, changed, total, undefined = [], 0, 0, 0
            for study in ("suite", "highdim"):
                a, b = paired(frame, study, arm)
                mask = a.dataset == dataset
                if not mask.any():
                    continue
                a, b = a[mask], b[mask]
                sa, sb = a.score.astype(float), b.score.astype(float)
                base = float(sa.mean())
                changed += int((a.formulas != b.formulas).sum())
                total += int(mask.sum())
                undefined += int((~np.isfinite(sb)).sum())
                deltas += list((sb - sa)[np.isfinite(sa) & np.isfinite(sb)])
            if not total:
                continue
            note = f"{changed} of {total}" + (f"; {undefined} undefined" if undefined else "")
            cells.append(f"{fmt(float(np.mean(deltas)), 4)} ({note})")
        if cells:
            rows.append([dataset, fmt(base, 4), *cells])
    lines += table(["dataset", "released guard", "fix, Δ", "none, Δ"], rows, ["--", "--:", "--:", "--:"]) + [""]
    return lines


def designs(frame):
    sub = frame[frame.study == "designs"].copy()
    lines = ["### Calibration designs", "",
             "Largest share, over the 20 cells of 50 fits, of fits whose printed equation has a term outside "
             "x0, x1, x2; the global null's fits printing any term; mean power over the cells with a "
             "generating term.", ""]
    rows = []
    for arm in ("default", *ARMS):
        s = sub[sub.config == arm]
        cells = s.groupby("dataset")
        worst = cells.any_conditional_false.mean()
        null = s[s.dataset.str.startswith("null_")]
        planted = s[~s.dataset.str.startswith("null_")]
        rows.append([arm, fmt(float(worst.max())), worst.idxmax(), f"{int((null.printed > 0).sum())}/{len(null)}",
                     fmt(float(planted.true_term.astype(float).mean()))])
    lines += table(["rule", "largest share", "in cell", "global null: fits printing a term", "power"], rows,
                   ["--", "--:", "--", "--:", "--:"]) + [""]
    return lines


def tecator():
    path = RESULTS / "tecator.jsonl"
    if not path.exists():
        return []
    t = pd.DataFrame([json.loads(line) for line in open(path)])
    fat = pd.read_csv(HERE.parent / "additional_experiments" / "data" / "tecator.csv")["fat"].to_numpy()
    e1_low, e1_high = float(fat[215:223].min()), float(fat[215:223].max())
    lines = ["## tecator", "",
             "The documented split: train on samples 1 to 172, test on T (173 to 215) and on the extrapolation "
             "sets E1 (216 to 223, more fat than any training sample) and E2 (224 to 240); five seeds. RMSE in "
             "percentage points of fat; the E1 range is the lowest and highest prediction on E1 over the seeds "
             f"(true fat there: {e1_low:.1f} to {e1_high:.1f}%).", ""]
    rows = []
    d = t[t.protocol == "documented"]
    for (method, arm), g in d.groupby(["method", "arm"], sort=False):
        lo = min(r[0] for r in g.range_E1)
        hi = max(r[1] for r in g.range_E1)
        rows.append([method, arm, fmt(g.rmse_T.mean(), 2), fmt(g.rmse_E1.mean(), 2), fmt(g.rmse_E1.max(), 2),
                     fmt(g.rmse_E2.mean(), 2), f"{lo:.0f} to {hi:.0f}", fmt(g.outside_E1.max(), 2),
                     int(sum(fa != fb for fa, fb in zip(g.formulas, d[(d.method == method) & (d.arm == 'default')].formulas)))])
    lines += table(["method", "rule", "RMSE T", "RMSE E1, mean", "RMSE E1, worst seed", "RMSE E2, mean",
                    "E1 predictions", "largest excursion on E1 (widths)", "seeds whose equation changed"], rows,
                   ["--", "--", "--:", "--:", "--:", "--:", "--:", "--:", "--:"]) + [""]
    r = t[t.protocol == "random"]
    rows = [[method, arm, fmt(g.r2.mean(), 4), fmt(g.rmse.mean(), 2)]
            for (method, arm), g in r.groupby(["method", "arm"], sort=False)]
    lines += ["The five random 75/25 splits:", ""]
    lines += table(["method", "rule", "held-out R²", "RMSE"], rows, ["--", "--", "--:", "--:"]) + [""]
    return lines


def law_cases():
    path = RESULTS / "cases.json"
    if not path.exists():
        return []
    c = pd.DataFrame(json.loads(path.read_text()))
    lines = ["## Laws that divide by an input column", "",
             "Each case is fitted with its example's data, settings and seed; ✓ means the law is printed.", ""]
    rows = []
    for case, g in c.groupby("case", sort=False):
        by = {r.arm: r for r in g.itertuples()}
        rows.append([case, f"`{g.law.iloc[0]}`",
                     *[("✓ " if by[a].found else "✗ ") + "`" + ", ".join(by[a].formulas[:2]) + "`" for a in
                       ("default", "fix", "none")]])
    lines += table(["case", "law", "released guard", "fix", "none"], rows, ["--", "--", "--", "--", "--"]) + [""]
    return lines


def main():
    frame = load_release()
    out = ["# Denominator guard: released, fixed, removed", "",
           "beamfeat 0.8.2 from PyPI; the rules are switched at run time by guard.py.", ""]
    out += release(frame) + real_data(frame) + designs(frame) + tecator() + law_cases()
    (RESULTS / "summary.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
