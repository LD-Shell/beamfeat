"""The gap margin for input-column denominators against 0.8.3's floor (and 0.8.2's rule): criteria 2 to 4.

Reads the records in results/ (copied from the runs, see PROVENANCE.md) and the release comparison's
records, and prints Markdown.

    python -I -B report.py > TABLES.md
"""
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
R = HERE / "results"
sys.path.insert(0, str(HERE.parent / "release_comparison"))
import report as rc  # noqa: E402

RULES = {"0.8.2": "0.8.2 (18 gaps)", "0.8.3": "0.8.3 (1% floor)", "gaps": "gaps (2 gaps)"}
out = ["# Input-column denominators: two gaps against the 1% floor", ""]
verdict = []

# ---------------------------------------------------------------- 25 small datasets
small = {rule: defaultdict(list) for rule in RULES}
for rule in RULES:
    for line in (R / f"small_{rule}.jsonl").open():
        r = json.loads(line)
        small[rule][r["dataset"]].append(r["r2_test"])
names = sorted(small["gaps"])
out += ["## 25 small PMLB datasets, default (median R² over 5 splits)", "",
        "| dataset | " + " | ".join(RULES.values()) + " | gaps − 0.8.3 |", "| :-- |" + " --: |" * (len(RULES) + 1)]
falls, back = [], {}
for n in names:
    m = {rule: median(small[rule][n]) for rule in RULES}
    change = m["gaps"] - m["0.8.3"]
    if change < -0.02:
        falls.append(f"{n} {change:+.3f}")
    best = max(m.values())
    out.append(f"| {n} | " + " | ".join(f"**{m[r]:.3f}**" if m[r] == best and len(set(m.values())) > 1 else f"{m[r]:.3f}"
                                         for r in RULES) + f" | {change:+.3f} |")
    if n.endswith(("kepler", "leavitt")):
        back[n] = m["gaps"] >= m["0.8.2"] - 0.02
for track, pred in (("black-box", lambda n: not n.startswith("first")), ("first-principles", lambda n: n.startswith("first"))):
    out.append(f"\n{track} median: " + ", ".join(
        f"{RULES[r]} {median([median(small[r][n]) for n in names if pred(n)]):.3f}" for r in RULES))
changed = sum(1 for n in names for a, b in zip(sorted(small["gaps"][n]), sorted(small["0.8.3"][n])) if a != b)
met2 = not falls and all(back.values())
verdict.append(("2. small datasets", met2, f"datasets falling by more than 0.02 against 0.8.3: {', '.join(falls) or 'none'}; "
                f"kepler and leavitt back within 0.02 of 0.8.2: {back}"))

# ---------------------------------------------------------------- PMLB
pm = {}
for rule in RULES:
    path = R / f"pmlb_{rule}.jsonl"
    if path.exists():
        pm[rule] = {(r["kind"], r["name"], r["seed"], r["noise"]): r for r in map(json.loads, path.open())
                    if r["config"] == "default" and "error" not in r}
out += ["", "## PMLB", ""]
bb = defaultdict(dict)
for rule, recs in pm.items():
    per = defaultdict(list)
    for (kind, name, seed, noise), r in recs.items():
        if kind == "blackbox":
            per[name].append(r["r2"])
    for name, v in per.items():
        bb[name][rule] = float(np.mean(v))
common = [n for n in bb if all(rule in bb[n] for rule in pm)]
ch = np.array([bb[n]["gaps"] - bb[n]["0.8.3"] for n in common])
up, down = int(np.sum(ch > 0.02)), int(np.sum(ch < -0.02))
out += [f"Black-box, {len(common)} datasets × 5 seeds, mean test R² per dataset, then over datasets:", "",
        "| rule | median over datasets | mean over datasets |", "| :-- | --: | --: |"]
for rule in pm:
    v = [bb[n][rule] for n in common]
    out.append(f"| {RULES[rule]} | {np.median(v):.4f} | {np.mean(v):.4f} |")
out += ["", f"gaps − 0.8.3, per dataset: median {np.median(ch):+.4f}; better / same / worse by more than 0.005: "
        f"{int(np.sum(ch > 0.005))} / {int(np.sum(abs(ch) <= 0.005))} / {int(np.sum(ch < -0.005))}; "
        f"by more than 0.02: {up} up, {down} down.", "", "| dataset | " + " | ".join(RULES[r] for r in pm)
        + " | gaps − 0.8.3 |", "| :-- |" + " --: |" * (len(pm) + 1)]
for n in sorted(common, key=lambda n: bb[n]["gaps"] - bb[n]["0.8.3"]):
    if abs(bb[n]["gaps"] - bb[n]["0.8.3"]) > 0.005:
        out.append(f"| {n} | " + " | ".join(f"{bb[n][r]:.4f}" for r in pm) + f" | {bb[n]['gaps'] - bb[n]['0.8.3']:+.4f} |")
truth_ok = True
out += ["", "Feynman and Strogatz laws, solved (R² > 0.999 on the noise-free test target), 399 (law, seed) pairs:", "",
        "| noise | " + " | ".join(RULES[r] for r in pm) + " | only 0.8.3 | only gaps | paired p |",
        "| --: |" + " --: |" * (len(pm) + 3)]
for noise in (0.0, 0.1):
    keys = [k for k in pm["gaps"] if k[0] == "truth" and k[3] == noise and all(k in pm[r] for r in pm)]
    solved = {r: sum(pm[r][k]["solved"] for k in keys) for r in pm}
    only_a = sum(pm["0.8.3"][k]["solved"] and not pm["gaps"][k]["solved"] for k in keys)
    only_b = sum(pm["gaps"][k]["solved"] and not pm["0.8.3"][k]["solved"] for k in keys)
    p = binomtest(only_a, only_a + only_b).pvalue if only_a + only_b else 1.0
    truth_ok &= not (solved["gaps"] < solved["0.8.3"] and p < 0.05)
    out.append(f"| {noise} | " + " | ".join(str(solved[r]) for r in pm) + f" | {only_a} | {only_b} | {p:.3f} |")
met3 = np.median(ch) >= -0.002 and down <= up and truth_ok
verdict.append(("3. PMLB", met3, f"median {np.median(ch):+.4f}, {up} up / {down} down by more than 0.02; laws: "
                f"{'no fewer solved' if truth_ok else 'fewer solved'}"))

# ---------------------------------------------------------------- release comparison
A, B, C = ("0.9.0", "default"), ("0.9.0", "gaps"), ("0.8.2", "default")
same = total = 0
for study in ("designs", "stress", "feynman", "suite", "highdim", "junk"):
    s, n = rc.identical(rc.load(study), A, B)
    same, total = same + s, total + n
out += ["", "## Release comparison (1,430 items)", "", f"gaps gives 0.8.3's equation and score on {same} of {total} items.", ""]
rows = {s: rc.load(s) for s in ("designs", "stress", "feynman", "suite", "highdim", "junk")}
sel = lambda s, v, c, p=lambda r: True: [r for r in rc.sel(rows[s], v, c, p) if "error" not in r]  # noqa: E731
name = lambda r: r["item"].split(":")[0]  # noqa: E731
measures = {
    "stress laws exact (of 180)": lambda v, c: sum(bool(r["exact"]) for r in sel("stress", v, c)),
    "Feynman laws solved (of 60)": lambda v, c: sum(bool(r["solved"]) for r in sel("feynman", v, c)),
    "junk-column equations (of 40)": lambda v, c: sum(bool(r["junk_equation"]) for r in sel("junk", v, c)),
    "global null, fits printing a term (of 200)": lambda v, c: sum(
        r["printed"] > 0 for r in sel("designs", v, c, lambda r: name(r).startswith("null"))),
}
out += ["| measure | 0.8.2 | 0.8.3 | gaps |", "| :-- | --: | --: | --: |"]
worse = []
for label, fn in measures.items():
    a, b, c = fn(*C), fn(*A), fn(*B)
    out.append(f"| {label} | {a} | {b} | {c} |")
    bad = c < b if label.startswith(("stress", "Feynman")) else c > b
    worse += [label] if bad else []
out += ["", "| real dataset (mean of 5 splits) | 0.8.2 | 0.8.3 | gaps | gaps − 0.8.3 |", "| :-- | --: | --: | --: | --: |"]
real_bad = []
for study, sets in (("suite", rc.REAL), ("highdim", ["communities", "superconduct", "tecator", "eyedata", "riboflavin"])):
    for d in sets:
        m = [float(np.mean([r["score"] for r in sel(study, v, c, lambda r, d=d: name(r) == d)])) for v, c in (C, A, B)]
        out.append(f"| {d} | {m[0]:.4f} | {m[1]:.4f} | {m[2]:.4f} | {m[2] - m[1]:+.4f} |")
        if m[2] - m[1] < -0.005:
            real_bad.append(f"{d} {m[2] - m[1]:+.4f}")
met4 = not worse and not real_bad
verdict.append(("4. release comparison", met4, f"worse: {', '.join(worse) or 'none'}; real datasets down by more than "
                f"0.005: {', '.join(real_bad) or 'none'}"))

out += ["", "## Against the criteria", "", "| criterion | met | measured |", "| :-- | :-- | :-- |",
        "| 1. the four laws | yes | TestInputColumnDenominators passes on the code of v0.9.0 |"]
out += [f"| {c} | {'yes' if m else 'no'} | {t} |" for c, m, t in verdict]
print("\n".join(out))
