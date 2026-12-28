"""The new laws, laws.json: name -> formula and input ranges. `python laws.py` rebuilds it and left_out.txt.

It reads two published files from sources/ (links and checksums in README.md).
"""
import csv
import itertools
import json
import re
from pathlib import Path

import numpy as np
import sympy as sp

HERE = Path(__file__).resolve().parent
GT = HERE.parents[1] / "srbench_2021_gt/gt2021_true_models.json"
FUNCS = {"div": lambda a, b: a / b, "pow": lambda a, b: a**b, "abs": sp.Abs}


def parse(text, n=10):
    return sp.sympify(text.replace("^", "**"), locals={**FUNCS, **{f"x{i}": sp.Symbol(f"x{i}") for i in range(n)}})


def form(expression):
    """The law's shape: constants (not exponents) dropped, inputs in the order that sorts first."""
    def strip(e):
        if e.is_Symbol:
            return e
        if e.is_number:
            return sp.Integer(1)
        if e.is_Pow:
            return sp.Pow(strip(e.base), e.exp if e.exp.is_number else strip(e.exp), evaluate=False)
        if e.is_Mul:
            return sp.Mul(*[strip(a) for a in e.args if not a.is_number])
        if e.is_Add:
            parts = {strip(a) for a in e.args if not a.is_number}
            constant = any(a.is_number for a in e.args)
            return sp.Function("S")(*sorted(parts, key=str)) if constant or len(parts) > 1 else parts.pop()
        return e.func(*[strip(a) for a in e.args])
    best = []
    for variant in {sp.nsimplify(expression, rational=True), sp.expand(sp.nsimplify(expression, rational=True))}:
        symbols = sorted(variant.free_symbols, key=str)
        orders = itertools.permutations(range(len(symbols))) if len(symbols) <= 5 else [range(len(symbols))]
        texts = []
        for order in orders:
            named = variant.subs({s: sp.Symbol(f"v{k}") for s, k in zip(symbols, order)}, simultaneous=True)
            texts.append(str(strip(named)))
        best.append(min(texts))
    return set(best)


def published():
    for row in csv.DictReader(open(HERE / "sources/dso_benchmarks.csv")):
        n, spec = int(row["variables"]), json.loads(row["train_spec"])
        text = re.sub(r"\bx(\d+)\b", lambda m: f"x{int(m[1]) - 1}", row["expression"])
        ranges = [list(spec.get("all", spec.get(f"x{i + 1}")).values())[0][:2] for i in range(n)]
        yield "classic", row["name"], text, ranges
    for system in json.load(open(HERE / "sources/odebench.json")):
        states = np.concatenate([np.array(s["y"]) for s in system["solutions"][0]], axis=1)
        ranges = [[float(v.min()), float(v.max())] for v in states]
        for i, text in enumerate(system["substituted"][0]):
            yield "odebench", f"ode{system['id']}_{i}", re.sub(r"x_(\d)", r"x\1", text), ranges


def sample(text, ranges, n, seed):
    """n finite rows, uniform over the ranges, and the law's values; None when fewer than 5% are finite."""
    symbols = [sp.Symbol(f"x{i}") for i in range(len(ranges))]
    law = sp.lambdify(symbols, parse(text), "numpy")
    rng = np.random.default_rng(seed)
    low, high = np.array(ranges, float).T
    X = rng.uniform(low, high, (20 * n, len(ranges)))
    with np.errstate(all="ignore"):
        y = np.broadcast_to(np.asarray(law(*X.T)), (len(X),))
    if np.iscomplexobj(y):
        y = np.where(np.abs(y.imag) < 1e-12, y.real, np.nan)
    keep = np.flatnonzero(np.isfinite(y.astype(float)))[:n]
    return (X[keep], y[keep].astype(float)) if len(keep) == n else None


def build():
    seen = {}
    for name, record in json.loads(GT.read_text()).items():
        text = record["true_model"]
        text = re.sub(r"\b(gamma|beta|zeta|Q|S|N|E|I|O|C)\b", r"\1_", text)  # names sympy keeps for itself
        names = {str(symbol): sp.Symbol(str(symbol)) for symbol in sp.sympify(text).free_symbols}
        for f in form(sp.sympify(text, locals=names)):
            seen.setdefault(f, f"SRBench {name}")
    laws, left_out = {}, []
    for source, name, text, ranges in published():
        if "harmonic" in text:
            left_out.append((name, "harmonic"))
            continue
        expression = parse(text)
        if expression.is_Symbol:
            left_out.append((name, "y = x"))
            continue
        shapes = form(expression)
        same = next((seen[f] for f in shapes if f in seen), None)
        if same:
            left_out.append((name, f"form of {same}"))
            continue
        if sample(text, ranges, 1000, 0) is None:
            left_out.append((name, "rarely finite"))
            continue
        for f in shapes:
            seen[f] = name
        laws[name] = {"source": source, "text": text, "ranges": ranges}
    return laws, left_out


if __name__ == "__main__":
    laws, left_out = build()
    (HERE / "laws.json").write_text(json.dumps(laws, indent=1))
    lines = [f"{len(laws)} laws kept, {len(left_out)} left out", ""] + [f"{n}: {why}" for n, why in left_out]
    (HERE / "left_out.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
