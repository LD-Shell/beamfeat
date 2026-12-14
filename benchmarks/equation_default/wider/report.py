"""Tables and the verdict on criteria A and B of README.md, from results.jsonl.

    python -I -B report.py > REPORT_PMLB.md
"""
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
records = [json.loads(line) for line in (HERE / "results.jsonl").open()]
errors = [r for r in records if "error" in r]
ok = {(r["kind"], r["name"], r["seed"], r["noise"], r["config"]): r for r in records if "error" not in r}
out = ["# input_test=\"equation\" on PMLB: tables", "", f"{len(records)} fits, {len(errors)} with an error.", ""]
for r in errors:
    out.append(f"- error: {r['kind']} {r['name']} seed {r['seed']} noise {r['noise']} {r['config']}: {r['error']}")

# Part 1: black-box
by = defaultdict(lambda: defaultdict(list))
terms = defaultdict(list)
seconds = defaultdict(list)
for (kind, name, seed, noise, config), r in ok.items():
    if kind != "blackbox":
        continue
    other = ok.get((kind, name, seed, noise, "equation" if config == "default" else "default"))
    if other is None:  # paired fits only
        continue
    by[name][config].append(r["r2"])
    terms[config].append(r["terms"])
    seconds[config].append(r["seconds"])
changes = {n: float(np.mean(v["equation"]) - np.mean(v["default"])) for n, v in by.items()}
values = np.array(sorted(changes.values()))
worse2 = sum(values < -0.02)
tally = (sum(values > 0.005), sum(abs(values) <= 0.005), sum(values < -0.005))
median = float(np.median(values))
ratio = float(np.exp(np.mean(np.log(np.array(seconds["equation"]) / np.array(seconds["default"])))))
out += ["## 1. Black-box (PMLB regression, 5 seeds)", "",
        "| measure | default | equation |", "| :-- | --: | --: |",
        f"| datasets | {len(by)} | {len(by)} |",
        f"| median of datasets' mean test R² | {np.median([np.mean(v['default']) for v in by.values()]):.4f} | "
        f"{np.median([np.mean(v['equation']) for v in by.values()]):.4f} |",
        f"| mean terms printed | {np.mean(terms['default']):.1f} | {np.mean(terms['equation']):.1f} |",
        f"| total fit time (s) | {sum(seconds['default']):.0f} | {sum(seconds['equation']):.0f} |", "",
        f"Per dataset, change in mean test R² (equation − default): median {median:+.4f}; better / same / worse by "
        f"more than 0.005: {tally[0]} / {tally[1]} / {tally[2]}; worse by more than 0.02: {worse2} of {len(values)}. "
        f"Fit time, geometric mean ratio over fits: {ratio:.2f}×.", "",
        "Datasets that moved by more than 0.005:", "", "| dataset | default | equation | change |",
        "| :-- | --: | --: | --: |"]
for n in sorted(changes, key=changes.get):
    if abs(changes[n]) > 0.005:
        out.append(f"| {n} | {np.mean(by[n]['default']):.4f} | {np.mean(by[n]['equation']):.4f} | {changes[n]:+.4f} |")
a_met = median >= -0.005 and worse2 <= len(values) / 10

# Part 2: ground truth
out += ["", "## 2. Feynman and Strogatz laws (3 seeds; R² on the noise-free test target)", "",
        "| noise | set | pairs | solved, default | solved, equation | only default | only equation | McNemar p | "
        "median R², default | median R², equation |", "| --: | :-- | --: | --: | --: | --: | --: | --: | --: | --: |"]
b_met = True
for noise in (0.0, 0.1):
    for group in ("feynman", "strogatz", "all"):
        pairs = [(ok[k], ok[k[:4] + ("equation",)]) for k in ok
                 if k[0] == "truth" and k[3] == noise and k[4] == "default" and k[:4] + ("equation",) in ok
                 and (group == "all" or k[1].startswith(group))]
        a = sum(d["solved"] for d, _ in pairs)
        b = sum(e["solved"] for _, e in pairs)
        only_d = sum(d["solved"] and not e["solved"] for d, e in pairs)
        only_e = sum(e["solved"] and not d["solved"] for d, e in pairs)
        p = binomtest(only_d, only_d + only_e, 0.5).pvalue if only_d + only_e else 1.0
        out.append(f"| {noise} | {group} | {len(pairs)} | {a} | {b} | {only_d} | {only_e} | {p:.3f} | "
                   f"{np.median([d['r2'] for d, _ in pairs]):.4f} | {np.median([e['r2'] for _, e in pairs]):.4f} |")
        if group == "all" and b < a and p < 0.05:
            b_met = False
out += ["", "Laws solved by one setting only (all seeds):", ""]
for noise in (0.0, 0.1):
    lost = defaultdict(int)
    gained = defaultdict(int)
    for k, d in ok.items():
        if k[0] == "truth" and k[3] == noise and k[4] == "default" and k[:4] + ("equation",) in ok:
            e = ok[k[:4] + ("equation",)]
            if d["solved"] and not e["solved"]:
                lost[k[1]] += 1
            if e["solved"] and not d["solved"]:
                gained[k[1]] += 1
    out.append(f"- noise {noise}: lost by the equation test: "
               + (", ".join(f"{n} ({c})" for n, c in sorted(lost.items())) or "none")
               + "; gained: " + (", ".join(f"{n} ({c})" for n, c in sorted(gained.items())) or "none") + ".")
out += ["", "## Against criteria A and B", "",
        f"- A, black-box score holds: {'met' if a_met else 'not met'} (median change {median:+.4f}, "
        f"{worse2} of {len(values)} datasets worse by more than 0.02, limit {math.floor(len(values) / 10)}).",
        f"- B, laws are still found: {'met' if b_met else 'not met'}."]
print("\n".join(out))
