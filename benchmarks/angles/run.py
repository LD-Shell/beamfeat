"""Laws with an angle: the sin and cos operators, and angle_columns.

A targeted study of the options 0.8.2 adds, both off by default: ``sin`` and
``cos`` listed in ``unary_ops`` (setting ``sin_cos``), which applies them to
every expression, and ``angle_columns``, which applies them to the input
columns it names only. Each release runs in its own environment
(``benchmarks/release_comparison/venvs/<version>``).

``laws``: the 19 laws of the AI Feynman database (FeynmanEquations.csv) that
use sin, cos, arcsin or tanh, with the database's variable order and sampling
ranges, written out here. 500 training and 500 probe rows, 0.1% noise on the
training target, five draws per law, fitted as the release comparison fits
its Feynman panel (``max_depth=3, beam_width=40, random_state=0``). Recorded:
probe R^2, solved (R^2 > 0.999), the exact form (``feynman_panel.py``'s
criterion) for the 12 laws whose terms sin and cos can build, and the
argument of every printed sin and cos. ``angle_columns`` names each law's
input columns that are angles; a law whose angle is a product of inputs
(``omega*t``, ``k*d``), or whose output is the angle, names none.

``california``: California housing with latitude and longitude converted to
radians, on the release comparison's five 70/30 splits (its ``suite`` study),
with nothing named and with both named. Recorded: held-out R^2 and the
printed formulas.

Usage, from this folder::

    ../release_comparison/venvs/0.8.0/bin/python -I run.py --version 0.8.0
    ../release_comparison/venvs/0.8.2/bin/python -I run.py --version 0.8.2
    python run.py --report > TABLES.md
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "release_comparison"))
warnings.filterwarnings("ignore")

DEFAULT_UNARY = ("log", "sqrt", "reciprocal", "square", "abs")
SETTINGS = {
    "0.8.0": ("default",),
    "0.8.2": ("default", "sin_cos", "angle_columns"),
    "0.8.3": ("default", "sin_cos", "angle_columns"),
    "0.11.0": ("default", "angle_columns"),
}
DRAWS = range(5)
U15, U13 = (1.0, 5.0), (1.0, 3.0)
LATITUDE, LONGITUDE = 6, 7  # California housing's columns, in degrees as shipped

# Each law's input columns that are angles (theta, delta), for angle_columns.
ANGLES = {
    "I.12.11": [4], "I.18.12": [2], "I.18.14": [3], "I.26.2": [1], "I.29.16": [2, 3], "I.30.3": [1],
    "I.30.5": [], "I.37.4": [2], "I.50.26": [], "II.6.11": [2], "II.6.15b": [2], "II.11.17": [3],
    "II.15.4": [2], "II.15.5": [2], "II.35.21": [], "III.8.54": [], "III.9.52": [], "III.15.12": [],
    "III.17.37": [2],
}


def laws():
    """(name, column ranges, law(X), expected sympy terms or None, the law in words)."""
    import sympy

    x = sympy.symbols("x0:6")
    s, c, sq = sympy.sin, sympy.cos, sympy.sqrt
    pi = np.pi
    return [
        ("I.12.11", [U15] * 5, lambda X: X[:, 0] * (X[:, 1] + X[:, 2] * X[:, 3] * np.sin(X[:, 4])),
         [x[0] * x[1], x[0] * x[2] * x[3] * s(x[4])], "q (Ef + B v sin θ)"),
        ("I.18.12", [U15, U15, (0.0, 5.0)], lambda X: X[:, 0] * X[:, 1] * np.sin(X[:, 2]),
         [x[0] * x[1] * s(x[2])], "r F sin θ"),
        ("I.18.14", [U15] * 4, lambda X: X[:, 0] * X[:, 1] * X[:, 2] * np.sin(X[:, 3]),
         [x[0] * x[1] * x[2] * s(x[3])], "m r v sin θ"),
        ("I.26.2", [(0.0, 1.0), U15], lambda X: np.arcsin(X[:, 0] * np.sin(X[:, 1])),
         None, "arcsin(n sin θ2)"),
        ("I.29.16", [U15] * 4,
         lambda X: np.sqrt(X[:, 0] ** 2 + X[:, 1] ** 2 - 2 * X[:, 0] * X[:, 1] * np.cos(X[:, 2] - X[:, 3])),
         None, "sqrt(x1² + x2² − 2 x1 x2 cos(θ1 − θ2))"),
        ("I.30.3", [U15] * 3, lambda X: X[:, 0] * np.sin(X[:, 2] * X[:, 1] / 2) ** 2 / np.sin(X[:, 1] / 2) ** 2,
         None, "I0 sin²(n θ/2) / sin²(θ/2)"),
        ("I.30.5", [(1.0, 2.0), (2.0, 5.0), U15], lambda X: np.arcsin(X[:, 0] / (X[:, 2] * X[:, 1])),
         None, "arcsin(λ / (n d))"),
        ("I.37.4", [U15] * 3, lambda X: X[:, 0] + X[:, 1] + 2 * np.sqrt(X[:, 0] * X[:, 1]) * np.cos(X[:, 2]),
         [x[0], x[1], 2 * sq(x[0] * x[1]) * c(x[2])], "I1 + I2 + 2 sqrt(I1 I2) cos δ"),
        ("I.50.26", [U13] * 4,
         lambda X: X[:, 0] * (np.cos(X[:, 1] * X[:, 2]) + X[:, 3] * np.cos(X[:, 1] * X[:, 2]) ** 2),
         [x[0] * c(x[1] * x[2]), x[0] * x[3] * c(x[1] * x[2]) ** 2], "x1 (cos ωt + α cos² ωt)"),
        ("II.6.11", [U13] * 4, lambda X: X[:, 1] * np.cos(X[:, 2]) / (4 * pi * X[:, 0] * X[:, 3] ** 2),
         [x[1] * c(x[2]) / (x[0] * x[3] ** 2)], "p cos θ / (4π ε r²)"),
        ("II.6.15b", [U13] * 4,
         lambda X: 3 * X[:, 1] * np.cos(X[:, 2]) * np.sin(X[:, 2]) / (4 * pi * X[:, 0] * X[:, 3] ** 3),
         [x[1] * c(x[2]) * s(x[2]) / (x[0] * x[3] ** 3)], "3 p cos θ sin θ / (4π ε r³)"),
        ("II.11.17", [U13] * 6, lambda X: X[:, 0] * (1 + X[:, 4] * X[:, 5] * np.cos(X[:, 3]) / (X[:, 1] * X[:, 2])),
         [x[0], x[0] * x[4] * x[5] * c(x[3]) / (x[1] * x[2])], "n0 (1 + p E cos θ / (k T))"),
        ("II.15.4", [U15] * 3, lambda X: -X[:, 0] * X[:, 1] * np.cos(X[:, 2]),
         [x[0] * x[1] * c(x[2])], "−μ B cos θ"),
        ("II.15.5", [U15] * 3, lambda X: -X[:, 0] * X[:, 1] * np.cos(X[:, 2]),
         [x[0] * x[1] * c(x[2])], "−p E cos θ"),
        ("II.35.21", [U15] * 5, lambda X: X[:, 0] * X[:, 1] * np.tanh(X[:, 1] * X[:, 2] / (X[:, 3] * X[:, 4])),
         None, "n μ tanh(μ B / (k T))"),
        ("III.8.54", [(1.0, 2.0), (1.0, 2.0), (1.0, 4.0)],
         lambda X: np.sin(X[:, 0] * X[:, 1] / (X[:, 2] / (2 * pi))) ** 2,
         None, "sin²(E t / ħ)"),
        ("III.9.52", [U13, U13, U13, U13, U15, U15],
         lambda X: (X[:, 0] * X[:, 1] * X[:, 2] / (X[:, 3] / (2 * pi)))
         * np.sin((X[:, 4] - X[:, 5]) * X[:, 2] / 2) ** 2 / ((X[:, 4] - X[:, 5]) * X[:, 2] / 2) ** 2,
         None, "transition probability, sin²(u)/u²"),
        ("III.15.12", [U15] * 3, lambda X: 2 * X[:, 0] * (1 - np.cos(X[:, 1] * X[:, 2])),
         [x[0], -x[0] * c(x[1] * x[2])], "2U (1 − cos k d)"),
        ("III.17.37", [U15] * 3, lambda X: X[:, 0] * (1 + X[:, 1] * np.cos(X[:, 2])),
         [x[0], x[0] * x[1] * c(x[2])], "β (1 + α cos θ)"),
    ]


def law_data(name, ranges, law, draw):
    rng = np.random.default_rng(zlib.crc32(f"{name}:{draw}".encode()))
    lows, highs = np.array([r[0] for r in ranges]), np.array([r[1] for r in ranges])
    X = rng.uniform(lows, highs, (500, len(ranges)))
    X_test = rng.uniform(lows, highs, (500, len(ranges)))
    signal = law(X)
    return X, signal + rng.normal(0, 1e-3 * np.std(signal), 500), X_test, law(X_test)


def trig_arguments(formula):
    """The argument of every sin and cos in a printed formula."""
    found = []
    for start in range(len(formula) - 3):
        if formula[start:start + 4] in ("sin(", "cos(") and (start == 0 or not formula[start - 1].isalnum()):
            depth, end = 0, start + 3
            for end in range(start + 3, len(formula)):
                depth += {"(": 1, ")": -1}.get(formula[end], 0)
                if depth == 0:
                    break
            found.append(formula[start + 4:end])
    return found


def options(config, name):
    if config == "sin_cos":
        return {"unary_ops": DEFAULT_UNARY + ("sin", "cos")}
    if config == "angle_columns":
        return {"angle_columns": ANGLES[name]}
    return {}


def run(version, out):
    import feynman_panel as fp
    import harness

    from beamfeat import BeamFeatRegressor

    done = set()
    if out.exists():
        done = {(r["study"], r["item"], r["config"]) for r in map(json.loads, out.open())}
    with out.open("a") as handle:
        def write(record):
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            print(record["study"], record["item"], record["config"], record.get("score"), flush=True)

        for name, ranges, law, expected, words in laws():
            for draw in DRAWS:
                item = f"{name}:{draw}"
                X, y, X_test, truth = law_data(name, ranges, law, draw)
                for config in SETTINGS[version]:
                    if ("laws", item, config) in done:
                        continue
                    started = time.perf_counter()
                    model = BeamFeatRegressor(max_depth=3, beam_width=40, random_state=0,
                                              **options(config, name)).fit(X, y)
                    seconds = time.perf_counter() - started
                    score = float(1 - np.mean((model.predict(X_test) - truth) ** 2) / np.var(truth))
                    formulas = list(model.feature_formulas_)
                    write({"version": version, "study": "laws", "item": item, "config": config, "score": score,
                           "solved": bool(score > 0.999),
                           "exact": bool(fp._exact_form(model, expected)) if expected is not None else None,
                           "printed": len(formulas), "formulas": formulas,
                           "trig": [a for f in formulas for a in trig_arguments(f)], "seconds": seconds})
        for split in range(5):
            item = f"california_housing:{split}"
            X, y, X_test, y_test, _, base, _ = harness.load_item("suite", item)
            X, X_test = X.copy(), X_test.copy()
            X[:, [LATITUDE, LONGITUDE]] = np.radians(X[:, [LATITUDE, LONGITUDE]])
            X_test[:, [LATITUDE, LONGITUDE]] = np.radians(X_test[:, [LATITUDE, LONGITUDE]])
            for config in SETTINGS[version]:
                if config == "sin_cos" or ("california", item, config) in done:
                    continue
                kwargs = {"angle_columns": [LATITUDE, LONGITUDE]} if config == "angle_columns" else {}
                started = time.perf_counter()
                model = BeamFeatRegressor(**base, **kwargs).fit(X, y)
                seconds = time.perf_counter() - started
                formulas = list(model.feature_formulas_)
                write({"version": version, "study": "california", "item": item, "config": config,
                       "score": harness.safe_score(model, X_test, y_test), "printed": len(formulas),
                       "formulas": formulas, "trig": [a for f in formulas for a in trig_arguments(f)],
                       "seconds": seconds})


def report(folder):
    rows = []
    for path in sorted(folder.glob("records_*.jsonl")):
        rows += [json.loads(line) for line in path.open()]
    pick = {(r["study"], r["item"], r["version"], r["config"]): r for r in rows}
    settings = [("0.8.0", "default"), ("0.8.2", "default"), ("0.8.2", "sin_cos"), ("0.8.2", "angle_columns"),
                ("0.11.0", "default"), ("0.11.0", "angle_columns")]
    names = {("0.8.0", "default"): "0.8.0", ("0.8.2", "default"): "0.8.2",
             ("0.8.2", "sin_cos"): "0.8.2 `sin`, `cos` in `unary_ops`",
             ("0.8.2", "angle_columns"): "0.8.2 `angle_columns`",
             ("0.11.0", "default"): "0.11.0", ("0.11.0", "angle_columns"): "0.11.0 `angle_columns`"}
    table = laws()

    def fits(name, version, config):
        return [pick[("laws", f"{name}:{d}", version, config)] for d in DRAWS
                if ("laws", f"{name}:{d}", version, config) in pick]

    print("## The 19 laws, five draws each\n")
    print("Solved (probe R² > 0.999) and exact form, of 5 fits; `—` where no exact form is expected.\n")
    print("| law | the law | columns named | " + " | ".join(names[s] for s in settings) + " |")
    print("| :-- | :-- | :-- |" + " :-- |" * len(settings))
    for name, _, _, expected, words in table:
        line = [name, words, ", ".join(f"x{j}" for j in ANGLES[name]) or "none"]
        for version, config in settings:
            f = fits(name, version, config)
            exact = "—" if expected is None else f"{sum(bool(r['exact']) for r in f)}"
            line.append(f"solved {sum(r['solved'] for r in f)}, exact {exact}" if f else "—")
        print("| " + " | ".join(line) + " |")
    print()
    print("## Totals\n")
    print("| | " + " | ".join(names[s] for s in settings) + " |")
    print("| :-- |" + " --: |" * len(settings))
    with_form = [e[0] for e in table if e[3] is not None]
    boundary = [e[0] for e in table if e[3] is None]
    for label, group, key in ((f"{len(with_form)} laws with an exact sin/cos form: exact", with_form, "exact"),
                              (f"{len(with_form)} laws with an exact sin/cos form: solved", with_form, "solved"),
                              (f"{len(boundary)} boundary laws: solved", boundary, "solved")):
        line = [label]
        for version, config in settings:
            f = [r for name in group for r in fits(name, version, config)]
            line.append(f"{sum(bool(r[key]) for r in f)} of {len(f)}")
        print("| " + " | ".join(line) + " |")
    line = ["fits printing sin or cos"]
    for version, config in settings:
        f = [r for name, *_ in table for r in fits(name, version, config)]
        line.append(f"{sum(bool(r['trig']) for r in f)} of {len(f)}")
    print("| " + " | ".join(line) + " |")
    line = ["sin or cos of anything but a named column (occurrences)"]
    for version, config in settings:
        f = [(name, r) for name, *_ in table for r in fits(name, version, config)]
        stray = sum(a not in {f"x{j}" for j in ANGLES[name]} for name, r in f for a in r["trig"])
        line.append(str(stray))
    print("| " + " | ".join(line) + " |")
    print()
    pairs = [(pick[k], pick[(k[0], k[1], "0.8.2", "default")]) for k in pick
             if k[2:] == ("0.8.0", "default") and (k[0], k[1], "0.8.2", "default") in pick]
    identical = sum(a["formulas"] == b["formulas"] and a["score"] == b["score"] for a, b in pairs)
    print(f"0.8.2's default against 0.8.0's: {identical} of {len(pairs)} records identical "
          "(formulas and score).\n")
    print("## California housing, latitude and longitude in radians\n")
    print("Held-out R² by split; formulas compared with the 0.8.2 default's.\n")
    print("| split | 0.8.0 | 0.8.2 | 0.8.2 `angle_columns=[6, 7]` | 0.11.0 | 0.11.0 `angle_columns=[6, 7]` | "
          "same formulas with and without them, 0.8.2 |")
    print("| :-- | --: | --: | --: | --: | --: | :-- |")
    for split in range(5):
        item = f"california_housing:{split}"
        cells = [pick.get(("california", item, v, c)) for v, c in settings if c != "sin_cos"]
        line = [str(split)] + [f"{r['score']:.4f}" if r else "—" for r in cells]
        line.append("yes" if cells[1] and cells[2] and cells[1]["formulas"] == cells[2]["formulas"] else "no")
        print("| " + " | ".join(line) + " |")
    print()
    print("Every record, with its printed formulas, is in `results/records_<version>.jsonl`.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", choices=sorted(SETTINGS))
    parser.add_argument("--report", action="store_true", help="tables from results/, as Markdown on stdout")
    args = parser.parse_args()
    if args.report:
        report(HERE / "results")
        return
    if args.version is None:
        parser.error("--version or --report")
    import beamfeat

    print(f"{args.version}: beamfeat {beamfeat.__version__} from {Path(beamfeat.__file__).parent}", flush=True)
    (HERE / "results").mkdir(exist_ok=True)
    run(args.version, HERE / "results" / f"records_{args.version}.jsonl")


if __name__ == "__main__":
    main()
