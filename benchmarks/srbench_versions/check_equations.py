"""Audit the saved equations after all model choices and scoring."""

from __future__ import annotations

import csv
import gzip
import json
import sys
from pathlib import Path

import sympy as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "equation_complexity"))
from factoring import nodes, parse_formula  # noqa: E402

# The supplied metadata writes these three equations in the observed coordinates.
x = sp.Symbol("x0")
SHAPES = {
    "first_principles_bode": 2**x,
    "first_principles_hubble": x,
    "first_principles_kepler": x ** sp.Rational(3, 2),
}


def affine_match(expr, shape):
    """Sufficient check for scale times shape plus offset. Never round an exponent."""
    if expr.free_symbols != {x}:
        return False
    exact = expr.xreplace({v: sp.Rational(v) for v in expr.atoms(sp.Float)})
    _, varying = exact.as_independent(x, as_Add=True)
    scale = sp.cancel(varying / shape)
    return scale.is_number and scale.is_finite is True and scale.is_zero is False


def audit(payload):
    checked = changed = 0
    for record in payload["records"]:
        values = {}
        for fit in record["test"]:
            expr = parse_formula(fit["formula"])
            # Reading c*(x+y)*z left to right can distribute c over the sum.
            # This is a sensitivity check on serialization, independent of selection.
            after = nodes(expr)
            changed += int(after != fit["nodes"])
            checked += 1
            target = SHAPES.get(fit["dataset"])
            match = None if target is None else int(affine_match(expr, target))
            values[fit["index"]] = dict(original=fit["nodes"], reparsed=after, affine_match=match)
        for rule, choice in record["choices"].items():
            yield dict(
                dataset=record["part"]["dataset"],
                seed=record["part"]["seed"],
                method=record["version"] + "_" + rule,
                **values[choice["index"]],
            )
    print(checked, "distinct equations checked,", changed, "changed size on reading back")


if __name__ == "__main__":
    rows = list(audit(json.loads(gzip.decompress((HERE / "results.json.gz").read_bytes()))))
    assert len(rows) == 125 * 9 and sum(r["affine_match"] is not None for r in rows) == 3 * 5 * 9
    with (HERE / "equations.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
