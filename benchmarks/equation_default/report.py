"""input_test="equation" as the regression default: the arms against 0.8.4's code, and the verdict.

Reads the release comparison's records of version 0.9.0: `default` and `parsimony_alpha` (0.8.4's code,
from `../split_fraction/`), and `default_check`, `equation` and `alpha_equation` (the merged
feature/0.9.0). Pairs them item by item and checks the criteria of README.md, fixed before the run.

    python -I -B report.py > TABLES.md
"""

import math
import sys
from pathlib import Path

from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "release_comparison"))
import report as rc  # noqa: E402

V = "0.9.0"
SETTINGS = {"default": ("default", "equation"), "parsimony_alpha": ("parsimony_alpha", "alpha_equation")}
NAMES = {"default": "default", "parsimony_alpha": "`parsimony_alpha=0.05`"}
HIGHDIM = ["communities", "superconduct", "tecator", "eyedata", "riboflavin"]
WORST = 0.015  # point 4: no real dataset worse by more than this
MEAN_WORST = -0.005  # point 4: the mean change over the real datasets
STRICT = 0.005  # the split study's point 4


def by_item(rows, config, pred=lambda r: True):
    return {r["item"]: r for r in rc.sel(rows, V, config, pred) if "skipped" not in r}


def fdp(r, key):
    return r[key] / max(r["printed"], 1)


def diff(a, b, measure):
    common = sorted(set(a) & set(b))
    return rc.ms([measure(b[i]) - measure(a[i]) for i in common
                  if measure(a[i]) is not None and measure(b[i]) is not None])


def signed(x, d=3):
    m, s, _ = x
    if not math.isfinite(m):
        return "—"
    return f"{m:+.{d}f} ± {s:.{d}f}" if math.isfinite(s) else f"{m:+.{d}f}"


def mean(values):
    return rc.ms(values)[0]


def identity():
    same = total = 0
    for study in ("designs", "stress", "feynman", "suite", "highdim", "junk"):
        s, n = rc.identical(rc.load(study), ("0.8.4", "default"), (V, "default_check"))
        same, total = same + s, total + n
    return same, total


def designs(rows, base, arm, label, flags):
    cell = lambda r: r["item"].split(":")[0]  # noqa: E731
    out = [f"#### Calibration designs, {label}", "",
           "Paired over the 50 seeds of a cell; changes are the equation test minus 0.8.4, ± their standard error.",
           "", "| cell | terms | FDR marginal | change | FDR conditional | change | power | change | "
           "held-out R² change |", "| :-- | --: | --: | --: | --: | --: | --: | --: | --: |"]
    for name in sorted({cell(r) for r in rows}, key=lambda c: (rc.GROUPS.index(c.split("_n")[0]), c)):
        a = by_item(rows, base, lambda r: cell(r) == name)
        b = by_item(rows, arm, lambda r: cell(r) == name)
        cells = [f"{mean([r['printed'] for r in a.values()]):.1f} → {mean([r['printed'] for r in b.values()]):.1f}"]
        for key in ("marginal_false", "conditional_false"):
            d = diff(a, b, lambda r, k=key: fdp(r, k))
            cells += [f"{mean([fdp(r, key) for r in b.values()]):.3f}", signed(d)]
            if math.isfinite(d[1]) and d[0] > 2 * d[1] and d[0] > 0:
                flags.append(f"{name}, {key.split('_')[0]} FDR {signed(d)}")
        if name.startswith("null"):
            cells += ["—", "—"]
        else:
            d = diff(a, b, lambda r: float(r["true_term"]))
            cells += [f"{mean([float(r['true_term']) for r in b.values()]):.3f}", signed(d)]
            if math.isfinite(d[1]) and -d[0] > 2 * d[1] and d[0] < 0:
                flags.append(f"{name}, power {signed(d)}")
        cells.append(signed(diff(a, b, lambda r: r["score"]), 4))
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    nulls = [r for r in rows if cell(r).startswith("null")]
    a, b = by_item(nulls, base), by_item(nulls, arm)
    common = sorted(set(a) & set(b))
    only_b = sum(b[i]["printed"] > 0 and a[i]["printed"] == 0 for i in common)
    only_a = sum(a[i]["printed"] > 0 and b[i]["printed"] == 0 for i in common)
    p = binomtest(only_b, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    counts = (sum(r["printed"] > 0 for r in a.values()), sum(r["printed"] > 0 for r in b.values()))
    out += ["", f"Global null, fits printing any term: {counts[0]} of {len(a)} at 0.8.4, {counts[1]} with the "
            f"equation test ({only_b} only with it, {only_a} only without; exact paired test p = {p:.2f}).", ""]
    return out, counts, p


def real(base, arm, label):
    name = lambda r: r["item"].split(":")[0]  # noqa: E731
    out = [f"#### Real datasets, {label}", "",
           "Mean held-out score over the 5 splits; terms printed in brackets. breast_cancer is classification, "
           "where the option is not offered, and keeps 0.8.4's fit.", "",
           "| dataset | 0.8.4 | equation test | change |", "| :-- | --: | --: | --: |"]
    changes, terms = {}, ([], [])
    for rows, datasets in ((rc.load("suite"), rc.REAL), (rc.load("highdim"), HIGHDIM)):
        for d in datasets:
            a = by_item(rows, base, lambda r, d=d: name(r) == d)
            b = by_item(rows, arm, lambda r, d=d: name(r) == d)
            if not b:
                continue
            ma, mb = mean([r["score"] for r in a.values()]), mean([r["score"] for r in b.values()])
            terms[0].extend(r["printed"] for r in a.values())
            terms[1].extend(r["printed"] for r in b.values())
            changes[d] = mb - ma
            out.append(f"| {d} | {ma:.3f} ({mean([r['printed'] for r in a.values()]):.1f}) | "
                       f"{mb:.3f} ({mean([r['printed'] for r in b.values()]):.1f}) | {mb - ma:+.4f} |")
    tally = [sum(c > STRICT for c in changes.values()), sum(abs(c) <= STRICT for c in changes.values()),
             sum(c < -STRICT for c in changes.values())]
    out += ["", f"Better / same / worse by more than {STRICT}: {tally[0]} / {tally[1]} / {tally[2]}; mean change "
            f"{mean(list(changes.values())):+.4f}; worst {min(changes.values()):+.4f}. Mean terms printed: "
            f"{mean(terms[0]):.1f} → {mean(terms[1]):.1f}.", ""]
    return out, changes, tally


def others(base, arm):
    lines, found = [], {}
    suite = rc.load("suite")
    name = lambda r: r["item"].split(":")[0]  # noqa: E731
    a = by_item(suite, base, lambda r: name(r) in rc.SYNTHETIC)
    b = by_item(suite, arm, lambda r: name(r) in rc.SYNTHETIC)
    known = lambda rs: [r for r in rs.values() if r.get("recovered") is not None]  # noqa: E731
    found["recovered"] = (mean([float(r["recovered"]) for r in known(a)]),
                          mean([float(r["recovered"]) for r in known(b)]))
    lines.append(f"- Synthetic suite ({len(a)} fits): held-out score {signed(diff(a, b, lambda r: r['score']), 4)}; "
                 f"recovered {found['recovered'][0]:.3f} → {found['recovered'][1]:.3f}; false-feature rate "
                 f"{mean([r['false_feature_rate'] for r in known(a)]):.3f} → "
                 f"{mean([r['false_feature_rate'] for r in known(b)]):.3f}.")
    s = rc.load("stress")
    a, b = by_item(s, base), by_item(s, arm)
    found["stress"] = (sum(bool(r["exact"]) for r in a.values()), sum(bool(r["exact"]) for r in b.values()))
    distract = (sum(r["distractor_terms"] > 0 for r in a.values()), sum(r["distractor_terms"] > 0 for r in b.values()))
    lines.append(f"- Stress laws ({len(a)} fits): exact {found['stress'][0]} → {found['stress'][1]}; fits with a "
                 f"distractor-only term {distract[0]} → {distract[1]}.")
    f = rc.load("feynman")
    a, b = by_item(f, base), by_item(f, arm)
    found["feynman"] = (sum(bool(r["solved"]) for r in a.values()), sum(bool(r["solved"]) for r in b.values()))
    exact = (sum(bool(r["exact"]) for r in a.values()), sum(bool(r["exact"]) for r in b.values()))
    lines.append(f"- Feynman laws ({len(a)} fits): solved {found['feynman'][0]} → {found['feynman'][1]}; exact form "
                 f"{exact[0]} → {exact[1]}.")
    j = rc.load("junk")
    a, b = by_item(j, base), by_item(j, arm)
    found["junk"] = (sum(bool(r["junk_equation"]) for r in a.values()), sum(bool(r["junk_equation"]) for r in b.values()))
    lines.append(f"- Junk columns ({len(a)} fits): equations with a junk column {found['junk'][0]} → {found['junk'][1]}.")
    return lines, found


def main():
    same, total = identity()
    out = ["# input_test=\"equation\" as the regression default: tables", "",
           "`report.py` on the records in `../release_comparison/results/`, version 0.9.0.", "",
           f"The merged code at its default gives 0.8.4's equation and score on {same} of {total} items.", ""]
    design_rows = rc.load("designs")
    verdicts = {}
    for setting, (base, arm) in SETTINGS.items():
        label = NAMES[setting]
        out += [f"## {label}", ""]
        flags = []
        lines, nulls, p = designs(design_rows, base, arm, label, flags)
        out += lines
        lines, changes, tally = real(base, arm, label)
        out += lines
        lines, found = others(base, arm)
        out += [f"#### The other studies, {label}", ""] + lines + [""]
        power_flags = [f for f in flags if "power" in f]
        fdr_flags = [f for f in flags if "FDR" in f]
        values = list(changes.values())
        verdicts[setting] = [
            ("1. false discoveries fall", found["junk"][1] < found["junk"][0] and not fdr_flags,
             f"junk {found['junk'][0]} → {found['junk'][1]}; FDR cells beyond 2 SE: {'; '.join(fdr_flags) or 'none'}"),
            ("2. power holds", not power_flags and found["stress"][1] >= found["stress"][0]
             and found["feynman"][1] >= found["feynman"][0],
             f"power cells beyond 2 SE: {'; '.join(power_flags) or 'none'}; stress exact {found['stress'][0]} → "
             f"{found['stress'][1]}; Feynman solved {found['feynman'][0]} → {found['feynman'][1]}"),
            ("3. global null no worse", nulls[1] <= nulls[0] or p >= 0.05,
             f"{nulls[0]} → {nulls[1]} fits printing a term (paired p = {p:.2f})"),
            ("4. real data costs little", min(values) >= -WORST and mean(values) >= MEAN_WORST
             and found["recovered"][1] >= found["recovered"][0],
             f"worst {min(values):+.4f}, mean {mean(values):+.4f}, better / same / worse {tally[0]} / {tally[1]} / "
             f"{tally[2]}; synthetic recovered {found['recovered'][0]:.3f} → {found['recovered'][1]:.3f}"),
            ("split study's point 4 (reported)", min(values) >= -STRICT and tally[0] > tally[2],
             f"no dataset worse by more than {STRICT} and more better than worse"),
        ]
    out += ["## Against the criteria", "", "| setting | criterion | met | measured |", "| :-- | :-- | :-- | :-- |"]
    for setting, rows in verdicts.items():
        for criterion, met, measured in rows:
            out.append(f"| {NAMES[setting]} | {criterion} | {'yes' if met else 'no'} | {measured} |")
    met = all(m for c, m, _ in verdicts["default"][:4])
    out += ["", f"Identity of the merged default with 0.8.4: {same} of {total} items. "
            + ("Every criterion is met at the default: `input_test=\"equation\"` qualifies as the regression default."
               if met and same == total else
               "Not every criterion is met at the default (or the identity check failed): the default stays "
               "`input_test=False`.")]
    print("\n".join(out))


if __name__ == "__main__":
    main()
