"""The split between search and screen: 50/50 against 30/70, 40/60, 60/40, 70/30 and 80/20.

Reads the release comparison's records of 0.9.0.dev0, whose code is 0.8.4's,
and prints as Markdown each split against the default 50/50 (selection_holdout
0.5), paired item by item, at the default and with parsimony_alpha=0.05. The
criteria for replacing 50/50 were set before the run of 60/40, 70/30 and
80/20, and 40/60 and 30/70 were run later under the same criteria:

- no real dataset's mean held-out score is worse by more than 0.005, at the
  default or with parsimony_alpha;
- in the calibration designs, no cell's marginal or conditional FDR rises by
  more than two standard errors, and power falls by no more than two;
- the global null, the stress laws, the Feynman laws and the junk columns are
  no worse;
- more real datasets are better than worse.

If several splits qualify, the one with the most datasets better at the two
settings together is chosen, and a tie goes to the split closer to 50/50.

    python -I -B report.py > TABLES.md
"""

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "release_comparison"))
import report as rc  # noqa: E402

V = "0.9.0"
SPLITS = ["0.7", "0.6", "0.4", "0.3", "0.2"]
ORDER = ["0.7", "0.6", "0.5", "0.4", "0.3", "0.2"]
SETTINGS = {"default": ("default", "holdout_{}"), "parsimony_alpha": ("parsimony_alpha", "alpha_holdout_{}")}
NAMES = {"default": "default", "parsimony_alpha": "`parsimony_alpha=0.05`"}
SHARE = {"0.7": "30/70", "0.6": "40/60", "0.5": "50/50", "0.4": "60/40", "0.3": "70/30", "0.2": "80/20"}
HIGHDIM = ["communities", "superconduct", "tecator", "eyedata", "riboflavin"]
TOLERANCE = 0.005


def by_item(rows, config, pred=lambda r: True):
    return {r["item"]: r for r in rc.sel(rows, V, config, pred)}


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
        s, n = rc.identical(rc.load(study), ("0.8.4", "default"), (V, "default"))
        same, total = same + s, total + n
    return [f"The 50/50 default gives 0.8.4's equation and score on {same} of {total} items.", ""]


def designs(rows, base, arm, label, flags):
    cell = lambda r: r["item"].split(":")[0]  # noqa: E731
    out = [f"#### Calibration designs, {label}", "",
           "Paired over the 50 seeds of a cell; changes are the split minus 50/50, ± their standard error.", "",
           "| cell | terms | FDR marginal | change | FDR conditional | change | power | change | held-out R² change |",
           "| :-- | --: | --: | --: | --: | --: | --: | --: | --: |"]
    for name in sorted({cell(r) for r in rows}, key=lambda c: (rc.GROUPS.index(c.split("_n")[0]), c)):
        a = by_item(rows, base, lambda r: cell(r) == name)
        b = by_item(rows, arm, lambda r: cell(r) == name)
        cells = [f"{mean([r['printed'] for r in a.values()]):.1f} → {mean([r['printed'] for r in b.values()]):.1f}"]
        for key in ("marginal_false", "conditional_false"):
            d = diff(a, b, lambda r, k=key: fdp(r, k))
            cells += [f"{mean([fdp(r, key) for r in b.values()]):.3f}", signed(d)]
            if math.isfinite(d[1]) and d[0] > 2 * d[1] and d[0] > 0:
                flags.append(f"{label}: {name}, {key.split('_')[0]} FDR {signed(d)}")
        if name.startswith("null"):
            cells += ["—", "—"]
        else:
            d = diff(a, b, lambda r: float(r["true_term"]))
            cells += [f"{mean([float(r['true_term']) for r in b.values()]):.3f}", signed(d)]
            if math.isfinite(d[1]) and -d[0] > 2 * d[1] and d[0] < 0:
                flags.append(f"{label}: {name}, power {signed(d)}")
        cells.append(signed(diff(a, b, lambda r: r["score"]), 4))
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    nulls = [r for r in rows if cell(r).startswith("null")]
    a = sum(r["printed"] > 0 for r in by_item(nulls, base).values())
    b = sum(r["printed"] > 0 for r in by_item(nulls, arm).values())
    out += ["", f"Global null, fits printing any term: {a} of 200 at 50/50, {b} of 200 at this split.", ""]
    return out, (a, b)


def real(base, arm, label, worse):
    name = lambda r: r["item"].split(":")[0]  # noqa: E731
    out = [f"#### Real datasets, {label}", "",
           "Mean held-out score over the 5 splits (accuracy for breast_cancer); terms printed in brackets.", "",
           "| dataset | 50/50 | this split | change |", "| :-- | --: | --: | --: |"]
    tally = {"better": 0, "same": 0, "worse": 0}
    terms = ([], [])
    for rows, datasets in ((rc.load("suite"), rc.REAL), (rc.load("highdim"), HIGHDIM)):
        for d in datasets:
            a = by_item(rows, base, lambda r, d=d: name(r) == d)
            b = by_item(rows, arm, lambda r, d=d: name(r) == d)
            ma, mb = mean([r["score"] for r in a.values()]), mean([r["score"] for r in b.values()])
            terms[0].extend(r["printed"] for r in a.values())
            terms[1].extend(r["printed"] for r in b.values())
            change = mb - ma
            verdict = "better" if change > TOLERANCE else "worse" if change < -TOLERANCE else "same"
            tally[verdict] += 1
            if verdict == "worse":
                worse.append(f"{d} {change:+.4f}")
            out.append(f"| {d} | {ma:.3f} ({mean([r['printed'] for r in a.values()]):.1f}) | "
                       f"{mb:.3f} ({mean([r['printed'] for r in b.values()]):.1f}) | {change:+.4f} |")
    out += ["", f"Better / same / worse by more than {TOLERANCE}: {tally['better']} / {tally['same']} / "
            f"{tally['worse']}. Mean terms printed: {mean(terms[0]):.1f} → {mean(terms[1]):.1f}.", ""]
    return out, tally


def others(base, arm):
    """The synthetic suite, stress, Feynman and junk measures, and whether any is worse."""
    lines, worse = [], []
    suite = rc.load("suite")
    name = lambda r: r["item"].split(":")[0]  # noqa: E731
    a = by_item(suite, base, lambda r: name(r) in rc.SYNTHETIC)
    b = by_item(suite, arm, lambda r: name(r) in rc.SYNTHETIC)
    known = lambda rs: [r for r in rs.values() if r.get("recovered") is not None]  # noqa: E731
    lines.append(f"- Synthetic suite ({len(a)} fits): held-out score {signed(diff(a, b, lambda r: r['score']), 4)}; "
                 f"recovered {mean([float(r['recovered']) for r in known(a)]):.3f} → "
                 f"{mean([float(r['recovered']) for r in known(b)]):.3f}; false-feature rate "
                 f"{mean([r['false_feature_rate'] for r in known(a)]):.3f} → "
                 f"{mean([r['false_feature_rate'] for r in known(b)]):.3f}.")
    s = rc.load("stress")
    a, b = by_item(s, base), by_item(s, arm)
    exact = (sum(bool(r["exact"]) for r in a.values()), sum(bool(r["exact"]) for r in b.values()))
    distract = (sum(r["distractor_terms"] > 0 for r in a.values()), sum(r["distractor_terms"] > 0 for r in b.values()))
    lines.append(f"- Stress laws ({len(a)} fits): exact {exact[0]} → {exact[1]}; fits with a distractor-only term "
                 f"{distract[0]} → {distract[1]}.")
    worse += ["stress exact"] if exact[1] < exact[0] else []
    worse += ["stress distractors"] if distract[1] > distract[0] else []
    f = rc.load("feynman")
    a, b = by_item(f, base), by_item(f, arm)
    solved = (sum(bool(r["solved"]) for r in a.values()), sum(bool(r["solved"]) for r in b.values()))
    exact = (sum(bool(r["exact"]) for r in a.values()), sum(bool(r["exact"]) for r in b.values()))
    lines.append(f"- Feynman laws ({len(a)} fits): solved {solved[0]} → {solved[1]}; exact form {exact[0]} → {exact[1]}.")
    worse += ["Feynman solved"] if solved[1] < solved[0] else []
    worse += ["Feynman exact"] if exact[1] < exact[0] else []
    j = rc.load("junk")
    a, b = by_item(j, base), by_item(j, arm)
    junk = (sum(bool(r["junk_equation"]) for r in a.values()), sum(bool(r["junk_equation"]) for r in b.values()))
    lines.append(f"- Junk columns ({len(a)} fits): equations with a junk column {junk[0]} → {junk[1]}.")
    worse += ["junk"] if junk[1] > junk[0] else []
    return lines, worse


def pooled(rows):
    """The calibration designs pooled by signal to noise, planted and proxy together (400 fits each)."""
    out = ["## Calibration designs by signal to noise, every split", "",
           "Planted and proxy designs together, 8 cells of 50 seeds each: terms printed, conditional FDR "
           "(riders) and power (the generating term printed).", "",
           "| setting | signal to noise | " + " | ".join(SHARE[s] for s in ORDER) + " |",
           "| :-- | --: |" + " :-- |" * len(ORDER)]
    for setting, (base, pattern) in SETTINGS.items():
        for snr in ("snr1", "snr3"):
            cells = []
            for config in [base if s == "0.5" else pattern.format(s) for s in ORDER]:
                s = rc.sel(rows, V, config, lambda r, snr=snr: r["item"].split("_n")[0].endswith(snr))
                cells.append(f"{mean([r['printed'] for r in s]):.1f} terms, "
                             f"{mean([r['conditional_false'] / max(r['printed'], 1) for r in s]):.3f}, "
                             f"{mean([float(r['true_term']) for r in s]):.3f}")
            out.append(f"| {NAMES[setting]} | {snr[3:]} | " + " | ".join(cells) + " |")
    return out + [""]


def main():
    out = ["# The split between search and screen: tables", "",
           "`report.py` on the records in `../release_comparison/results/` (0.9.0.dev0, 0.8.4's code).", ""]
    out += identity()
    design_rows = rc.load("designs")
    out += pooled(design_rows)
    verdict = {}
    for split in SPLITS:
        out += [f"## {SHARE[split]} (`selection_holdout={split}`) against 50/50", ""]
        for setting, (base, pattern) in SETTINGS.items():
            arm = pattern.format(split)
            label = f"{SHARE[split]}, {NAMES[setting]}"
            flags, worse = [], []
            lines, nulls = designs(design_rows, base, arm, label, flags)
            out += lines
            lines, tally = real(base, arm, label, worse)
            out += lines
            lines, other_worse = others(base, arm)
            out += [f"#### The other studies, {label}", ""] + lines + [""]
            verdict[(split, setting)] = (flags, worse, tally, nulls, other_worse)
    out += ["## Against the criteria", "",
            "| split | setting | design cells beyond 2 SE | real datasets worse | better / same / worse | "
            "global null (of 200) | other studies worse |",
            "| :-- | :-- | :-- | :-- | --: | --: | :-- |"]
    qualifies = {}
    for (split, setting), (flags, worse, tally, nulls, other_worse) in verdict.items():
        cells = "; ".join(f.split(": ", 1)[1] for f in flags) or "none"
        out.append(f"| {SHARE[split]} | {NAMES[setting]} | {cells} | {'; '.join(worse) or 'none'} | "
                   f"{tally['better']} / {tally['same']} / {tally['worse']} | {nulls[0]} → {nulls[1]} | "
                   f"{', '.join(other_worse) or 'none'} |")
        ok = not flags and not worse and nulls[1] <= nulls[0] and not other_worse and tally["better"] > tally["worse"]
        qualifies[split] = qualifies.get(split, True) and ok
    passing = [s for s in SPLITS if qualifies[s]]
    out += ["", "Splits meeting every criterion at both settings: "
            + (", ".join(SHARE[s] for s in passing) if passing else "none") + "."]
    if passing:
        better = {s: sum(verdict[(s, setting)][2]["better"] for setting in SETTINGS) for s in passing}
        chosen = max(passing, key=lambda s: (better[s], -abs(float(s) - 0.5)))
        out.append(f"Chosen, by the most datasets better at the two settings together: {SHARE[chosen]}.")
    print("\n".join(out))


if __name__ == "__main__":
    main()
