"""Score the candidate warning rules on the study's held-out rows (study.py).

For each rule: the rows it flags, how many of them have an ordinary error (at
most 2 s, s the fit's RMSE on its held-out rows with every term inside its
training range) and how many a large one (above 3 s), and whether it flags the
tips row. Rows where a term is undefined are left out.

    python -I -B report.py results/fits_0.8.3.jsonl.gz
"""

import gzip
import json
import sys
from collections import defaultdict

import numpy as np

REAL = {"diabetes", "mpg", "diamonds", "penguins", "tips", "california_housing",
        "communities", "superconduct", "tecator", "eyedata", "riboflavin"}


def arr(values, missing):
    return np.array([missing if v is None else v for v in values], dtype=float)


RULES = {
    "now (1.0 widths)": lambda r: r["beyond"] > 1.0,
    "(a) 0.5 widths": lambda r: r["beyond"] > 0.5,
    "(b) 0.5 widths on division terms": lambda r: (r["beyond_div"] > 0.5) | (r["beyond"] > 1.0),
    "(c) a third closer to zero": lambda r: (r["pole_ratio"] < 2 / 3) | (r["beyond"] > 1.0),
}


def load(path):
    fits = []
    opener = gzip.open if str(path).endswith(".gz") else open
    for line in opener(path, "rt"):
        rec = json.loads(line)
        if rec.get("empty") or "error_message" in rec:
            continue
        rows = {
            "beyond": arr(rec["beyond"], -np.inf),
            "beyond_div": arr(rec["beyond_div"], -np.inf),
            "pole_ratio": arr(rec["pole_ratio"], np.inf),
            "error": arr(rec["error"], np.nan),
        }
        defined = np.isfinite(rows["error"])
        inside = defined & (rows["beyond"] <= 0)
        base = rows["error"][inside] if inside.sum() >= 5 else rows["error"][defined]
        rec["s"] = float(np.sqrt(np.mean(base**2)))
        rec["rows"] = {k: v[defined] for k, v in rows.items()}
        if "x0" in rec:
            rec["x0"] = arr(rec["x0"], np.nan)[defined]
        fits.append(rec)
    return fits


def score(fits, keep=lambda rec: True):
    table = {}
    for name, rule in RULES.items():
        flagged = ordinary = large = total = 0
        datasets = defaultdict(int)
        for rec in fits:
            if not keep(rec):
                continue
            rows = rec["rows"]
            flag = rule(rows)
            err = np.abs(rows["error"])
            total += len(err)
            flagged += int(flag.sum())
            ordinary += int((flag & (err <= 2 * rec["s"])).sum())
            large += int((flag & (err > 3 * rec["s"])).sum())
            if flag.any():
                datasets[rec["item"].split(":")[0]] += int(flag.sum())
        table[name] = {"rows": total, "flagged": flagged, "ordinary": ordinary, "large": large,
                       "datasets": dict(sorted(datasets.items(), key=lambda kv: -kv[1]))}
    return table


def tips_row(fits):
    out = {}
    for rec in fits:
        if rec["item"] != "tips:1":
            continue
        i = int(np.nanargmin(rec["x0"]))
        rows = {k: v[i : i + 1] for k, v in rec["rows"].items()}
        out[rec["setting"]] = {
            "x0": float(rec["x0"][i]), "error": float(rows["error"][0]), "s": rec["s"],
            "beyond": float(rows["beyond"][0]), "pole_ratio": float(rows["pole_ratio"][0]),
            "flagged_by": [name for name, rule in RULES.items() if bool(rule(rows)[0])],
        }
    return out


def main():
    fits = load(sys.argv[1])
    print(f"{len(fits)} fits, {sum(len(f['rows']['error']) for f in fits)} held-out rows")
    for label, keep in (("all", lambda r: True), ("default", lambda r: r["setting"] == "default"),
                        ("parsimony_alpha", lambda r: r["setting"] == "parsimony_alpha"),
                        ("real datasets", lambda r: r["item"].split(":")[0] in REAL),
                        ("synthetic", lambda r: r["item"].split(":")[0] not in REAL)):
        print(f"\n== {label}")
        print(f"{'rule':36} {'flagged':>8} {'ordinary':>9} {'large':>6}  datasets (rows flagged)")
        for name, t in score(fits, keep).items():
            shown = ", ".join(f"{k} {v}" for k, v in list(t["datasets"].items())[:6])
            print(f"{name:36} {t['flagged']:8d} {t['ordinary']:9d} {t['large']:6d}  {shown}")
    print("\n== the tips row (split 1, smallest bill)")
    for setting, row in tips_row(fits).items():
        print(f"{setting:16} {row}")


if __name__ == "__main__":
    main()
