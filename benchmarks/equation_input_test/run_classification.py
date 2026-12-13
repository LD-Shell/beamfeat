"""Classification study for the equation input test: the default, input_test=True and the test
with a frozen logistic model (prototype.py), on the same rows, splits and seeds, the search shared
within an item.

Designs (inputs uniform on [1, 3], a held-out 2,000 rows), signal s = x0*x1/x2:
    null         labels independent of X: 2 classes at n in {300, 1000} x p in {5, 20}; 3 classes at n=1000, p=5
    planted      2 classes, P(y=1) = logistic(a*(s - median s)), a = 1 (weak) or 4 (strong), k in {5, 20} junk
    proxy        planted, plus a column x0 + U(-h, h) correlated 0.9 with x0
    three        3 classes from tertiles of a*(s - median s) + Logistic(0, 1), k = 5
Real: breast_cancer, wine, iris, digits (scikit-learn); penguins species, mpg origin, diamonds cut
(seaborn-data cache, diamonds capped at 1,400 rows as in the harness); 5 splits of 30% test rows.

    python run_classification.py --study designs --part 1/6
"""
import argparse
import json
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "release_comparison"))
sys.path.insert(0, str(HERE))
import harness  # noqa: E402

warnings.filterwarnings("ignore")
from prototype import EquationTestClassifier  # noqa: E402

from beamfeat import BeamFeatClassifier  # noqa: E402
from beamfeat.expression import Evaluator  # noqa: E402

CONFIGS = {"default": (BeamFeatClassifier, {}), "input_test": (BeamFeatClassifier, {"input_test": True}),
           "equation": (EquationTestClassifier, {})}
SEEDS = 30
HALF = harness.PROXY_HALF_WIDTH
CELLS = ([("null", 2, n, p, None) for n in (300, 1000) for p in (5, 20)] + [("null", 3, 1000, 5, None)]
         + [(d, 2, n, k, a) for d in ("planted", "proxy") for a in (1, 4) for n in (300, 1000) for k in (5, 20)]
         + [("three", 3, n, 5, a) for a in (1, 4) for n in (300, 1000)])


def cell_name(d, c, n, w, a):
    return f"null{c}_n{n}_p{w}" if d == "null" else f"{d}_a{a}_n{n}_k{w}"


def design_data(d, c, n, w, a, seed):
    total = n + 2000
    rng = np.random.default_rng([21, ["null", "planted", "proxy", "three"].index(d), c, n, w, a or 0, seed])
    if d == "null":
        X = rng.uniform(1.0, 3.0, (total, w))
        y = rng.integers(0, c, total)
    else:
        X = rng.uniform(1.0, 3.0, (total, 3 + w))
        s = X[:, 0] * X[:, 1] / X[:, 2]
        z = a * (s - np.median(s))
        if d == "three":
            z = z + rng.logistic(0.0, 1.0, total)
            y = np.digitize(z, np.quantile(z, [1 / 3, 2 / 3]))
        else:
            y = (rng.random(total) < 1.0 / (1.0 + np.exp(-z))).astype(int)
        if d == "proxy":
            X = np.column_stack([X, X[:, 0] + rng.uniform(-HALF, HALF, total)])
    return X[:n], y[:n], X[n:], y[n:]


def design_measure(model, d, Xt, yt):
    truth = frozenset() if d == "null" else frozenset({"x0", "x1", "x2"})
    used = [frozenset(node.columns()) for node in model.features_]
    true_term = None
    if d != "null":
        true_term = 0
        ev = Evaluator({f"x{j}": Xt[:, j] for j in range(Xt.shape[1])})
        s = Xt[:, 0] * Xt[:, 1] / Xt[:, 2]
        for node, cols in zip(model.features_, used):
            v = ev.transform_values(node) if cols == truth else None
            if v is not None and np.std(v) > 0 and abs(np.corrcoef(v, s)[0, 1]) >= 0.999:
                true_term = 1
                break
    return {"printed": len(used), "marginal_false": sum(1 for c in used if not c & truth),
            "conditional_false": sum(1 for c in used if not c <= truth), "true_term": true_term,
            **scores(model, Xt, yt)}


def scores(model, Xt, yt):
    from sklearn.metrics import log_loss
    out = {"score": float("nan"), "log_loss": float("nan")}
    try:
        out["score"] = float(model.score(Xt, yt))
        P = model.predict_proba(Xt)
        out["log_loss"] = float(log_loss(yt, np.clip(P, 1e-15, 1), labels=model.classes_))
    except Exception:
        pass
    return out


def real_datasets():
    from sklearn.datasets import load_breast_cancer, load_digits, load_iris, load_wine
    out = {}
    for name, loader in (("breast_cancer", load_breast_cancer), ("wine", load_wine), ("iris", load_iris),
                         ("digits", load_digits)):
        d = loader()
        out[name] = (d.data.astype(float), d.target)
    pen = harness.seaborn_frame("penguins").dropna(subset=["bill_length_mm", "bill_depth_mm", "flipper_length_mm",
                                                           "body_mass_g", "species"])
    out["penguins_species"] = (pen[["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]].to_numpy(float),
                               pen["species"].to_numpy())
    mpg = harness.seaborn_frame("mpg").dropna(subset=["horsepower"])
    out["mpg_origin"] = (mpg[["cylinders", "displacement", "horsepower", "weight", "acceleration", "model_year", "mpg"]]
                         .to_numpy(float), mpg["origin"].to_numpy())
    dia = harness.seaborn_frame("diamonds").sample(1400, random_state=0)
    out["diamonds_cut"] = (dia[["carat", "depth", "table", "price", "x", "y", "z"]].to_numpy(float), dia["cut"].to_numpy())
    return out


REAL = ["breast_cancer", "wine", "iris", "digits", "penguins_species", "mpg_origin", "diamonds_cut"]


def items(study):
    if study == "designs":
        return [f"{cell_name(*c)}:{s}" for c in CELLS for s in range(SEEDS)]
    return [f"{name}:{s}" for name in REAL for s in range(5)]


_REAL = {}


def load(study, item):
    key, rep = item.rsplit(":", 1)
    rep = int(rep)
    if study == "designs":
        cell = [c for c in CELLS if cell_name(*c) == key][0]
        X, y, Xt, yt = design_data(*cell, rep)
        return X, y, {"target_fdr": 0.1, "random_state": rep}, lambda m: design_measure(m, cell[0], Xt, yt)
    if not _REAL:
        _REAL.update(real_datasets())
    Xa, ya = _REAL[key]
    train, test = harness.split_rows(len(ya), rep)
    return Xa[train], ya[train], {"random_state": rep}, lambda m: {"printed": len(m.features_), **scores(m, Xa[test], ya[test])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", required=True)
    ap.add_argument("--part", default="1/1")
    args = ap.parse_args()
    (HERE / "results").mkdir(exist_ok=True)
    out = HERE / "results" / f"classification_{args.study}_{args.part.replace('/', 'of')}.jsonl"
    done = {(r["item"], r["config"]) for r in map(json.loads, out.open())} if out.exists() else set()
    i, k = map(int, args.part.split("/"))
    with out.open("a") as fh:
        for item in items(args.study)[i - 1::k]:
            if all((item, c) in done for c in CONFIGS):
                continue
            X, y, base, measure = load(args.study, item)
            with harness.SearchMemo():
                for config, (cls, extra) in CONFIGS.items():
                    if (item, config) in done:
                        continue
                    rec = {"study": args.study, "item": item, "config": config}
                    t = time.perf_counter()
                    try:
                        m = cls(**base, **extra).fit(X, y)
                        rec.update(measure(m))
                        rec["formulas"] = list(m.feature_formulas_)
                        rec["equation_test_status"] = getattr(m, "equation_test_status_", None)
                        rec["equation_test_dropped_inputs"] = getattr(m, "equation_test_dropped_inputs_", None)
                    except Exception:
                        rec["error"] = traceback.format_exc(limit=3)
                    rec["seconds"] = time.perf_counter() - t
                    fh.write(json.dumps(rec, default=str) + "\n")
                    fh.flush()


if __name__ == "__main__":
    main()
