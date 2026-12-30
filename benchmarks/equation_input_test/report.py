"""REPORT.md: the default, input_test=True and input_test="equation", from results/*.jsonl."""
import glob
import json
import math
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG = ["default", "input_test", "equation"]
REAL_SUITE = ["diabetes", "breast_cancer", "mpg", "diamonds", "penguins", "tips", "california_housing"]
HIGHDIM = ["communities", "superconduct", "tecator", "eyedata", "riboflavin"]

rows = defaultdict(dict)
for f in glob.glob(str(HERE / "results" / "*of*.jsonl")):
    if Path(f).name.startswith("classification_"):
        continue
    for line in open(f):
        r = json.loads(line)
        rows[(r["study"], r["item"])][r["config"]] = r
errors = [(k, c) for k, d in rows.items() for c, r in d.items() if "error" in r]


def ok(r):
    return r is not None and "error" not in r and "skipped" not in r


def ms(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not xs:
        return "—"
    m = sum(xs) / len(xs)
    se = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1) / len(xs)) if len(xs) > 1 else 0.0
    return f"{m:.3f} ± {se:.3f}"


def mean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(xs) / len(xs) if xs else float("nan")


def table(header, body):
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join([":--"] + ["--:"] * (len(header) - 1)) + " |"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in body]
    return "\n".join(out)


def fdp(r, key):
    return r[key] / r["printed"] if r["printed"] else 0.0


def pick(study, pred=lambda name: True):
    return {k[1]: d for k, d in rows.items() if k[0] == study and pred(k[1])}


lines = ["# input_test=\"equation\" against the default and input_test=True", "",
         "The studies of `benchmarks/release_comparison/` (its data, rows, splits, seeds and measures), each "
         "item fitted with the three settings on one shared search, at beamfeat 0.8.2 plus the option. "
         "`equation` is for regression only, so it is not fitted on breast_cancer. Values are mean ± SE over "
         "items. `python report.py` writes this file from `results/`; `PROVENANCE.md` says how they were made.", ""]
if errors:
    lines += [f"**Errors: {len(errors)}** (first: {errors[0]})", ""]

# ---- designs
lines += ["## 1. Planted-law designs (20 cells x 50 seeds)", "",
          "FDR marginal = terms built only from columns outside a*b/c (the guarantee's sense); conditional = "
          "terms using any column outside it (riders), the proxy included, which is associated with y. Power = a term whose correlation with a*b/c is at least 0.999 printed. R² on 2,000 held-out rows.", ""]
body = []
D = pick("designs")
for fam in ("planted_snr1", "planted_snr3", "proxy_snr1", "proxy_snr3"):
    for n in ("n300", "n1000"):
        items = [d for name, d in D.items() if name.startswith(fam) and f"_{n}_" in name]
        for c in CFG:
            rs = [d[c] for d in items if ok(d.get(c))]
            body.append([f"{fam} {n}", c, ms([r["printed"] for r in rs]), ms([fdp(r, "marginal_false") for r in rs]),
                         ms([fdp(r, "conditional_false") for r in rs]), ms([r["true_term"] for r in rs]),
                         ms([r["score"] for r in rs])])
lines += [table(["design", "setting", "terms", "FDR marginal", "FDR conditional", "power", "held-out R²"], body), ""]
nulls = [d for name, d in D.items() if name.startswith("null")]
lines += ["Global null, fits printing any term: " + "; ".join(
    f"**{c}** {sum(1 for d in nulls if ok(d.get(c)) and d[c]['printed'] > 0)}/{sum(1 for d in nulls if ok(d.get(c)))}"
    for c in CFG), ""]

# ---- stress
S = pick("stress")
body = []
for law in ("pair", "pair_plus", "triple"):
    for p in (20, 100):
        items = [d for name, d in S.items() if name.split(":")[0].rsplit("_p", 1)[0].rsplit("_", 1)[0] == law
                 and name.split(":")[0].endswith(f"_p{p}")]
        for c in CFG:
            rs = [d[c] for d in items if ok(d.get(c))]
            body.append([f"{law} p={p}", c, ms([float(r["exact"]) for r in rs]), ms([r["distractor_terms"] for r in rs]),
                         ms([r["printed"] for r in rs]), ms([r["score"] for r in rs])])
lines += ["## 2. Search stress (3 laws x 3 input kinds x p in {20, 100}, 10 seeds)", "",
          table(["law", "setting", "exact", "distractor terms", "terms", "R² vs law"], body), ""]

# ---- feynman
F = pick("feynman")
body = [[c, ms([float(d[c]["solved"]) for d in F.values() if ok(d.get(c))]),
         ms([float(d[c]["exact"]) for d in F.values() if ok(d.get(c)) and d[c]["exact"] is not None]),
         ms([d[c]["printed"] for d in F.values() if ok(d.get(c))]), ms([d[c]["score"] for d in F.values() if ok(d.get(c))])]
        for c in CFG]
lines += ["## 3. Feynman panel (12 laws x 5 draws)", "", table(["setting", "solved", "exact", "terms", "R²"], body), ""]

# ---- suite
U = pick("suite")
by_ds = defaultdict(lambda: defaultdict(list))
for name, d in U.items():
    for c in CFG:
        if ok(d.get(c)):
            by_ds[name.split(":")[0]][c].append(d[c])
body = []
for ds in sorted(by_ds, key=lambda s: (s in REAL_SUITE, s)):
    cells = [ds, "real" if ds in REAL_SUITE else "synthetic"]
    for c in CFG:
        rs = by_ds[ds][c]
        cells.append(f"{mean([r['score'] for r in rs]):.3f} ({mean([r['printed'] for r in rs]):.1f})" if rs else "—")
    syn = by_ds[ds]
    cells.append(" / ".join(f"{mean([r.get('false_feature_rate') for r in syn[c]]):.2f}" if syn[c] else "—" for c in CFG)
                 if ds not in REAL_SUITE else "")
    body.append(cells)
lines += ["## 4. Suite (25 datasets x 5 splits): held-out score (terms)", "",
          table(["dataset", "kind"] + CFG + ["false-feature rate " + " / ".join(CFG)], body), ""]

# ---- highdim
H = pick("highdim")
body = []
for ds in HIGHDIM:
    cells = [ds]
    for c in CFG:
        rs = [d[c] for name, d in H.items() if name.startswith(ds + ":") and ok(d.get(c))]
        cells.append(f"{mean([r['score'] for r in rs]):.3f} ({mean([r['printed'] for r in rs]):.1f})" if rs else "—")
    body.append(cells)
lines += ["## 5. High-dimensional real data (5 splits): held-out score (terms)", "",
          table(["dataset"] + CFG, body), ""]

# ---- junk
J = pick("junk")
body = []
for kind in ("independent", "correlated"):
    for c in CFG:
        rs = [d[c] for name, d in J.items() if name.startswith(kind) and ok(d.get(c))]
        body.append([kind, c, ms([float(r["junk_equation"]) for r in rs]), ms([r["junk_terms"] for r in rs]),
                     ms([r["printed"] for r in rs]), ms([r["score"] for r in rs])])
lines += ["## 6. Junk columns (y = x0*x1 + noise, 10 junk columns, 20 seeds)", "",
          table(["junk", "setting", "junk equation", "junk terms", "terms", "R²"], body), ""]


# ---- paired effects
def paired(study, metric, pred=lambda n: True, c="equation"):
    diffs = []
    for name, d in pick(study, pred).items():
        if ok(d.get(c)) and ok(d.get("default")):
            a, b = metric(d[c]), metric(d["default"])
            if a is not None and b is not None and not (math.isnan(a) or math.isnan(b)):
                diffs.append(a - b)
    return ms(diffs)


body = []
for c in ("input_test", "equation"):
    body.append([c,
                 paired("designs", lambda r: fdp(r, "conditional_false"), lambda n: "_snr1_" in n, c),
                 paired("designs", lambda r: fdp(r, "conditional_false"), lambda n: "_snr3_" in n, c),
                 paired("designs", lambda r: r["score"], lambda n: "_snr1_" in n, c),
                 paired("designs", lambda r: float(r["true_term"]) if r["true_term"] is not None else None, lambda n: "_snr1_" in n, c),
                 paired("stress", lambda r: float(r["exact"]), c=c),
                 paired("feynman", lambda r: float(r["exact"]) if r["exact"] is not None else None, c=c),
                 paired("suite", lambda r: r["score"], lambda n: n.split(":")[0] not in REAL_SUITE, c),
                 paired("suite", lambda r: r["score"], lambda n: n.split(":")[0] in REAL_SUITE, c),
                 paired("highdim", lambda r: r["score"], c=c),
                 paired("junk", lambda r: float(r["junk_equation"]), c=c)])
lines += ["## 7. Paired effects against the default (same items; mean difference ± SE)", "",
          table(["setting", "Δ cond. FDR (snr 1)", "Δ cond. FDR (snr 3)", "Δ R² (snr 1)", "Δ power (snr 1)",
                 "stress Δ exact", "feynman Δ exact", "suite Δ score (synthetic)", "suite Δ score (real)",
                 "highdim Δ score", "junk Δ junk eqs"], body), ""]

# ---- option table (as REPORT.md)
real = {}
for ds in REAL_SUITE:
    real[ds] = {c: [d[c] for n, d in U.items() if n.startswith(ds + ":") and ok(d.get(c))] for c in CFG}
for ds in HIGHDIM:
    real[ds] = {c: [d[c] for n, d in H.items() if n.startswith(ds + ":") and ok(d.get(c))] for c in CFG}
perf = defaultdict(lambda: defaultdict(list))
pf = HERE / "results" / "perf.jsonl"
if pf.exists():
    for r in map(json.loads, pf.open()):
        if "error" not in r:
            perf[r["item"]][r["config"]].append(r)


def geo_ratio(c, key):
    ratios = []
    for item, d in perf.items():
        if d.get(c) and d.get("default"):
            a, b = mean([r[key] for r in d[c]]), mean([r[key] for r in d["default"]])
            if a > 0 and b > 0:
                ratios.append(math.log(a / b))
    return f"{math.exp(sum(ratios) / len(ratios)):.2f}" if ratios else "—"


body = []
for c in ("input_test", "equation"):
    diffs = {ds: mean([r["score"] for r in v[c]]) - mean([r["score"] for r in v["default"]])
             for ds, v in real.items() if v[c] and len(v[c]) == len(v["default"])}
    worst = min(diffs, key=diffs.get)
    terms_d = mean([mean([r["printed"] for r in v["default"]]) for ds, v in real.items() if ds in diffs])
    terms_c = mean([mean([r["printed"] for r in v[c]]) for ds, v in real.items() if ds in diffs])
    rider = paired("designs", lambda r: fdp(r, "conditional_false"), lambda n: "_snr1_" in n, c).split(" ±")[0]
    body.append([c, f"{sum(x > 0.005 for x in diffs.values())} / {sum(abs(x) <= 0.005 for x in diffs.values())} / "
                    f"{sum(x < -0.005 for x in diffs.values())} (of {len(diffs)})",
                 f"{worst} {diffs[worst]:+.3f}", f"{terms_d:.1f} → {terms_c:.1f}", rider,
                 geo_ratio(c, "seconds"), geo_ratio(c, "fit_mb")])
lines += ["## 8. Summary", "",
          "Real datasets: the 7 real suite sets and the 5 high-dimensional sets; better / same / worse = 5-split mean "
          "held-out score moved by more than 0.005. Time and memory: geometric means over the 8 perf items, 3 "
          "repetitions, each fit in a fresh process.", "",
          table(["option", "real datasets: better / same / worse", "worst real change", "mean terms on real data",
                 "riders at snr 1 (Δ cond. FDR)", "time (× default)", "memory (× default)"], body), ""]

(HERE / "REPORT.md").write_text("\n".join(lines))

