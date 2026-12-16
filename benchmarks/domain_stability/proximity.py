"""A reporting-only distance to domain boundaries, measured on search rows."""

from __future__ import annotations

import csv
import gzip
import json
import math
import warnings

import numpy as np
from _domain import TRIG
from pilot import LAWS, OPS, REAL, ROOT, datasets, metrics, observed, simulated

from beamfeat import BeamFeatRegressor, Evaluator, combine, leaf, transform


def nearest_roots(op, scale, lo, hi):
    """Bracket the observation interval and include one interior root, if present.

    For reporting only. The interval checker handles decisions near a boundary.
    """
    if scale == 0 or not math.isfinite(scale):
        return ()
    step = math.pi / abs(scale)
    if not math.isfinite(step) or max(abs(lo), abs(hi)) / step > 1e14:
        return ()
    offset = 0.5 if op.startswith("cos") else 0.0
    first = math.floor(lo / step - offset)
    last = math.ceil(hi / step - offset)
    return tuple(sorted({(k + offset) * step for k in (first, min(first + 1, last), last)}))


def distance(lo, hi, sd, boundary):
    if sd <= 0 or not all(map(math.isfinite, (lo, hi, sd, boundary))):
        return None
    return max(lo - boundary, boundary - hi, 0.0) / sd


def restrictions(node):
    if node.op in {"div", "reciprocal", "inv_shift"}:
        divisor = node.children[-1]
        if node.op == "inv_shift":
            yield "pole", divisor, -node.const, None
        elif divisor.op in TRIG:
            yield "pole", divisor.children[0], None, divisor
        else:
            yield "pole", divisor, 0.0, None
    elif node.op in {"log", "log_shift", "sqrt", "pow"}:
        condition = "nonnegative" if node.op == "sqrt" else "positive"
        if node.op == "pow" and node.const < 0:
            condition = "pole"
        yield condition, node.children[0], (-node.const if node.op == "log_shift" else 0.0), None
    for child in node.children:
        yield from restrictions(child)


def describe(node, evaluator):
    for kind, operand, boundary, trig in restrictions(node):
        values = evaluator.transform_values(operand)
        if values is None:
            continue
        lo, hi = float(values.min()), float(values.max())
        sd = float(values.std())
        roots = (boundary,)
        if trig is not None:
            scale = 1.0 if trig.const is None else trig.const
            roots = nearest_roots(trig.op, scale, lo, hi)
        for root in roots:
            yield dict(
                kind=kind,
                operand=operand.name,
                direct=operand.is_leaf,
                low=lo,
                high=hi,
                sd=sd,
                boundary=root,
                distance=distance(lo, hi, sd, root),
            )


def guard_examples():
    # Change the unit of the input and the reciprocal unit of the frequency together.
    for unit in (1, 100):
        for end in (2.00, 2.12, 2.20):
            for n in (50, 500, 5000):
                x = leaf("x")
                den = transform("cos_scaled", x, 0.72 / unit)
                expr = combine("div", leaf("a"), den)
                evaluator = Evaluator({"x": np.linspace(-end, end, n) * unit, "a": np.linspace(1, 2, n)})
                allowed = evaluator.evaluate(expr) is not None
                found = list(describe(expr, evaluator))
                row = min(found, key=lambda r: r["distance"])
                yield dict(unit=unit, end=end, n=n, admissible=allowed, **row)


def replay(record):
    name, seed = record["family"], record["seed"]
    samples, _ = simulated(name, seed) if name in LAWS else observed(name, seed)
    (X, y), inside, outside = samples
    reference = record["fits"]["A"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = BeamFeatRegressor(random_state=seed, fitted_ops=OPS).fit(X, y)
        for sample, part in [(inside, "inside"), (outside, "outside")]:
            assert metrics(model, sample, y)["prediction"] == reference[part]["prediction"]
    assert model.formulas() == reference["features"]
    search = BeamFeatRegressor(random_state=seed)._split_rows(len(X)).search
    ev = Evaluator({f"x{i}": X[search, i] for i in range(X.shape[1])})
    boundaries = [r for n in model.features_ for r in describe(n, ev)]

    def closest(kind):
        return min(
            (r["distance"] for r in boundaries if r["kind"] == kind and r["distance"] is not None),
            default=None,
        )

    return dict(
        panel=record["panel"],
        family=name,
        seed=seed,
        restrictions=len(boundaries),
        pole=closest("pole"),
        positive=closest("positive"),
        nonnegative=closest("nonnegative"),
        outside_r2=reference["outside"]["r2"],
        undefined=reference["outside"]["undefined"],
        extreme=reference["outside"]["extreme"],
    )


def save(filename, rows):
    with (ROOT / filename).open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def eye_example():
    """Measure the divisor identified in the earlier post hoc error audit."""
    from historical_checks import historical

    historical.load_reference("real")
    X, y, Xt, yt, params = historical.load("highdim", "eyedata", 2, reserve=False)
    search = BeamFeatRegressor(**params)._split_rows(len(X)).search
    values = X[search, 41] - X[search, 123]
    lo, hi, sd = values.min(), values.max(), values.std()
    print("Search range", lo, hi, "SD", sd, "distance to zero", distance(lo, hi, sd, 0.0))
    print("Worst test row", Xt[27, 41] - Xt[27, 123])


if __name__ == "__main__":
    import argparse
    from multiprocessing import get_context

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eye", action="store_true")
    if parser.parse_args().eye:
        eye_example()
        raise SystemExit

    REAL.update(datasets())
    save("cosine.csv", list(guard_examples()))
    with gzip.open(ROOT / "paired.jsonl.gz", "rt") as f:
        records = list(map(json.loads, f))
    with get_context("fork").Pool(6) as pool:
        save("proximity.csv", pool.map(replay, records))
