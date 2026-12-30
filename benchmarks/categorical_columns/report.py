"""REPORT.md from results.jsonl: categorical_columns against the default, per dataset and in total.

A dataset is better or worse when its median held-out score over the 10 splits moves by more
than 0.005 (R^2 or accuracy), and the same otherwise.

    python report.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TOL = 0.005


def table(header, body):
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join([":--"] + ["--:"] * (len(header) - 1)) + " |"]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in body])


records = [json.loads(line) for line in (HERE / "results" / "results.jsonl").read_text().splitlines()]
df = pd.DataFrame(records)
errors = df[df.get("error").notna()] if "error" in df else df.iloc[:0]
df = df[df.get("error").isna()] if "error" in df else df
out = ["# categorical_columns against the default", "",
       "Default: category codes enter as numbers. `categorical_columns` names the columns PMLB's metadata types as "
       "categorical (at most 100 values on the training rows). As built, each also enters as one indicator "
       "`[x = c]` per value, beside the column (`categorical_keep`); a first version put the indicators in "
       "place of the column (`categorical`, commit 113f979, not shipped). "
       "Same splits, same seeds; beamfeat otherwise at its defaults. Better / worse: the median held-out "
       f"score over the splits moves by more than {TOL}.", "",
       "The two apnea tables repeat 25 pairs of codes over 19 subjects, and the random splits put rows of every "
       "subject on both sides: their scores are for new rows of known subjects.", ""]
if len(errors):
    out += [f"Errors: {len(errors)} fits (listed at the end).", ""]

VARIANTS = {"categorical": "first version: indicators in place of the column",
            "categorical_keep": "as built: indicators beside the column"}
summary_rows, sections = [], []
for kind, metric in (("regression", "r2"), ("classification", "accuracy")):
    part = df[df["kind"] == kind]
    if part.empty:
        continue
    med = part.groupby(["name", "config"]).agg(score=(metric, "median"), terms=("terms", "median"),
                                               seconds=("seconds", "median"),
                                               n_cat=("n_categorical", "max")).reset_index()
    score = med.pivot(index="name", columns="config", values="score")
    terms = med.pivot(index="name", columns="config", values="terms")
    secs = med.pivot(index="name", columns="config", values="seconds")
    ncat = med.pivot(index="name", columns="config", values="n_cat")["default"]
    variants = [v for v in VARIANTS if v in score.columns]
    for variant in variants:
        deltas = (score[variant] - score["default"]).to_numpy()
        better, worse = int((deltas > TOL).sum()), int((deltas < -TOL).sum())
        summary_rows.append([kind, VARIANTS[variant], len(deltas), f"{better} / {len(deltas) - better - worse} / {worse}",
                             f"{np.median(deltas):+.3f}", f"{deltas.min():+.3f}", f"{deltas.max():+.3f}",
                             f"{(secs[variant] / secs['default']).median():.2f}×"])
    order = (score[variants[-1]] - score["default"]).sort_values().index
    body = [[name, int(ncat[name]), f"{score.loc[name, 'default']:.3f}"]
            + [f"{score.loc[name, v]:.3f} ({score.loc[name, v] - score.loc[name, 'default']:+.3f})" for v in variants]
            + [" / ".join(f"{terms.loc[name, c]:.0f}" for c in ["default"] + variants)] for name in order]
    sections += [f"## {kind} ({len(score)} datasets, {metric}, median over the splits)", "",
                 table(["dataset", "categorical columns", "default"] + [VARIANTS[v] for v in variants]
                       + ["terms (" + " / ".join(["default"] + variants) + ")"], body), ""]
out += ["## Summary", "",
        table(["task", "setting", "datasets", "better / same / worse", "median Δ", "worst Δ", "best Δ",
               "time, median ratio"], summary_rows), ""] + sections

syn = df[df["kind"] == "synthetic"]
if not syn.empty:
    body = []
    for name in sorted(syn["name"].unique()):
        for config in ("default", "categorical", "categorical_keep", "categorical_keep_input_test"):
            s = syn[(syn["name"] == name) & (syn["config"] == config)]
            if s.empty:
                continue
            row = [name, config, len(s), f"{(s['terms'] > 0).sum()}"]
            if name.startswith("law"):
                row += [f"{s['false_input'].mean():.2f}", f"{s['law_inputs'].mean():.2f}", f"{s['r2'].median():.3f}",
                        f"{s['terms'].median():.0f}"]
            else:
                row += ["—", "—", "—", f"{s['terms'].median():.0f}"]
            body.append(row)
    out += ["## Simulated", "",
            "Inputs g1 (5 levels), g2 (3), g3 (8), x1, x2, x3 ~ N(0, 1). `null_*`: the target is noise, so any "
            "printed term is a false discovery (at target_fdr = 0.1, a fit prints one with probability at most "
            "about 0.1). `law_snr*`: y = 3·[g1 = 2]·x1 + 2·[g1 = 4] + noise, n = 1,000; a false input is a printed "
            "term using g2, g3, x2 or x3; R² on 1,000 new rows against the noisy target.", "",
            table(["design", "setting", "fits", "fits printing a term", "false-input rate", "g1 and x1 found",
                   "median R²", "median terms"], body), ""]
if len(errors):
    out += ["## Errors", "", table(["kind", "name", "seed", "config", "error"],
                                   [[r.kind, r.name, r.seed, r.config, r.error[:120]] for r in errors.itertuples()]), ""]
(HERE / "REPORT.md").write_text("\n".join(out))
print("\n".join(out))
