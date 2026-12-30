"""CLASSIFICATION.md: the classification study, from results/classification_*.jsonl."""
import glob
import json
import math
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG = ["default", "input_test", "equation"]
rows = defaultdict(dict)
for f in glob.glob(str(HERE / "results" / "classification_*of*.jsonl")):
    for line in open(f):
        r = json.loads(line)
        rows[(r["study"], r["item"])][r["config"]] = r
errors = [(k, c, r["error"][-300:]) for k, d in rows.items() for c, r in d.items() if "error" in r]
def ok(r):
    return r is not None and "error" not in r


def ms(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not xs:
        return "—"
    m = sum(xs) / len(xs)
    se = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1) / len(xs)) if len(xs) > 1 else 0.0
    return f"{m:.3f} ± {se:.3f}"


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")
def fdp(r, k):
    return r[k] / r["printed"] if r["printed"] else 0.0


def table(h, body):
    return "\n".join(["| " + " | ".join(h) + " |", "| " + " | ".join([":--"] + ["--:"] * (len(h) - 1)) + " |"]
                     + ["| " + " | ".join(map(str, b)) + " |" for b in body])


L = ["# The equation input test on classification", "",
     "Why `input_test=\"equation\"` is for regression only. `equation` here is the same test with a frozen "
     "logistic model, as beamfeat prints it, and log-loss on the selection rows as the statistic (`prototype.py`); "
     "beamfeat does not offer it. The three settings are fitted on the same rows, splits and seeds, the search "
     "shared. Accuracy and log-loss on 2,000 held-out rows (designs) or 30% test rows (real). Mean ± SE.", ""]
if errors:
    L += [f"**Errors: {len(errors)}** first: {errors[0]}", ""]
D = {k[1]: d for k, d in rows.items() if k[0] == "designs"}
nulls = [d for n, d in D.items() if n.startswith("null")]
L += ["## Global null (labels independent of X; 5 cells x 30 seeds)", "",
      "Fits printing any term: " + "; ".join(
          f"**{c}** {sum(1 for d in nulls if ok(d.get(c)) and d[c]['printed'] > 0)}/{sum(1 for d in nulls if ok(d.get(c)))}" for c in CFG), ""]
body = []
for fam in ("planted_a1", "planted_a4", "proxy_a1", "proxy_a4", "three_a1", "three_a4"):
    for n in ("n300", "n1000"):
        items = [d for name, d in D.items() if name.startswith(fam + "_") and f"_{n}_" in name]
        for c in CFG:
            rs = [d[c] for d in items if ok(d.get(c))]
            if rs:
                body.append([f"{fam} {n}", c, ms([r["printed"] for r in rs]), ms([fdp(r, "marginal_false") for r in rs]),
                             ms([fdp(r, "conditional_false") for r in rs]), ms([r["true_term"] for r in rs]),
                             ms([r["score"] for r in rs]), ms([r["log_loss"] for r in rs])])
L += ["## Planted designs (a = 1 weak, a = 4 strong; k = 5 and 20 junk pooled; 30 seeds)", "",
      "FDR marginal counts the terms built only from columns outside the law; the three terms behind its two nonzero "
      "entries read the proxy, which is associated with the label. The labels' cut-off is a quantile of the training "
      "and test signal together.", "",
      table(["design", "setting", "terms", "FDR marginal", "FDR conditional (riders)", "true term", "accuracy", "log-loss"], body), ""]
body = []
for c in CFG[1:]:
    def pd(metric, pred):
        diffs = [metric(d[c]) - metric(d["default"]) for n, d in D.items() if pred(n) and ok(d.get(c)) and ok(d.get("default"))
                 and metric(d[c]) is not None and metric(d["default"]) is not None]
        return ms(diffs)
    body.append([c, pd(lambda r: fdp(r, "conditional_false"), lambda n: not n.startswith("null")),
                 pd(lambda r: r["score"], lambda n: not n.startswith("null")),
                 pd(lambda r: r["log_loss"], lambda n: not n.startswith("null")),
                 pd(lambda r: float(r["true_term"]) if r["true_term"] is not None else None, lambda n: not n.startswith("null"))])
L += ["## Paired effects against the default, all planted cells", "",
      table(["setting", "Δ riders", "Δ accuracy", "Δ log-loss", "Δ true term"], body), ""]
R = {k[1]: d for k, d in rows.items() if k[0] == "real"}
names = sorted({n.split(":")[0] for n in R})
body, diffs = [], defaultdict(dict)
for ds in names:
    cells = [ds]
    for c in CFG:
        rs = [d[c] for n, d in R.items() if n.startswith(ds + ":") and ok(d.get(c))]
        cells.append(f"{mean([r['score'] for r in rs]):.3f} / {mean([r['log_loss'] for r in rs]):.3f} ({mean([r['printed'] for r in rs]):.1f})" if rs else "—")
        if rs and c != "default":
            base = [d["default"]["score"] for n, d in R.items() if n.startswith(ds + ":") and ok(d.get("default"))]
            diffs[c][ds] = mean([r["score"] for r in rs]) - mean(base)
    body.append(cells)
L += ["## Real classification data (5 splits): accuracy / log-loss (terms)", "", table(["dataset"] + CFG, body), ""]
body = []
for c in CFG[1:]:
    d = diffs[c]
    if d:
        w = min(d, key=d.get)
        body.append([c, f"{sum(x > 0.005 for x in d.values())} / {sum(abs(x) <= 0.005 for x in d.values())} / {sum(x < -0.005 for x in d.values())}", f"{w} {d[w]:+.3f}"])
L += ["Accuracy against the default, better / same / worse (5-split mean moved by more than 0.005):", "",
      table(["setting", "better / same / worse", "worst"], body), ""]
secs = defaultdict(float)
for d in rows.values():
    for c, r in d.items():
        secs[c] += r.get("seconds", 0)
L += ["Total fit seconds (shared search, busy machine): " + ", ".join(f"{c} {secs[c]:.0f}" for c in CFG), ""]
(HERE / "CLASSIFICATION.md").write_text("\n".join(L))
