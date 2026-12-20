"""Supplementary check for formulas spanning the target up to a free intercept."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import warnings
from multiprocessing import get_context

import numpy as np
import sympy as sp
from fresh_laws import data, jobs, law
from run_path import ARMS, HERE, archive, digest, fit, key

from beamfeat._rendering import _linear_terms

OUT = HERE / "proofs"
FILE = HERE / "recovery_check.csv"


def relation(features, target):
    """Prove a unique affine representation over the rationals, if possible.

    Only shared subexpressions may use the same placeholder. Functions and
    noninteger powers remain opaque. The identity holds on the common domain.
    Coefficients of the fitted model are never altered.
    """
    atoms = {}

    def formal(expr):
        if expr.is_Rational:
            return expr
        if expr.is_Float:
            return sp.Rational(expr)
        if expr.is_Add or expr.is_Mul:
            return expr.func(*(formal(x) for x in expr.args))
        if expr.is_Pow and expr.exp.is_Integer:
            return formal(expr.base) ** expr.exp
        if expr not in atoms:
            atoms[expr] = sp.Dummy()
        return atoms[expr]

    parts = [formal(expr).as_numer_denom() for expr in (sp.S.One, *features, target)]
    if not atoms:
        return None
    polynomials = []
    for i, (numerator, _) in enumerate(parts):
        cleared = numerator * sp.prod(den for j, (_, den) in enumerate(parts) if j != i)
        polynomials.append(sp.Poly(cleared, *atoms.values(), domain=sp.QQ).as_dict())
    powers = sorted(set().union(*polynomials))
    system = sp.Matrix([[p.get(power, 0) for p in polynomials] for power in powers])
    kernel = system.nullspace()
    if len(kernel) != 1 or not all(kernel[0][1:]):
        return None
    vector = -kernel[0] / kernel[0][-1]
    assert system * vector == sp.zeros(system.rows, 1)
    return [str(c) for c in vector[:-1]]


def eligible(row, arm):
    terms = law(row["family"], row["strength"])[0]
    result = row[arm]
    names = set(re.findall(r"\bx\d+\b", " ".join(result["features"])))
    target = {str(x) for term in terms for x in term.free_symbols}
    return 1 <= result["terms"] <= len(terms) and names == target


def audit(task):
    job, previous = task
    file = OUT / f"{key(job)}.json"
    if file.exists():
        return file.name
    X, y, Xt, _, seed, terms, _ = data(job)
    cache = {}
    records = []
    for m, old in previous.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = fit(m, X, y, seed, cache)
            pred = model.predict(Xt)
        assert model.formulas() == old["features"]
        assert digest(np.where(np.isfinite(pred), pred, y.mean()).tolist()) == old["prediction"]
        weights = relation(model.to_sympy(), sum(terms))
        assert not old["structure"] or weights is not None
        actual, literal = [], None
        if weights is not None:
            coefficients, offset = _linear_terms(
                model.coef_, model.intercept_, model.scaler_, None, include_zeros=True
            )
            actual = [offset, *(value for _, value in sorted(coefficients))]
            literal = [sp.Rational(v) for v in actual] == [sp.Rational(v) for v in weights]
        records.append(
            dict(
                case=key(job),
                family=job["family"],
                arm=m,
                original=old["structure"],
                proven=weights is not None,
                offset_and_weights=" | ".join(weights or []),
                fitted_offset_and_weights=" | ".join(map(repr, actual)),
                literal=literal,
                features=" | ".join(model.formulas()),
            )
        )
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(records, allow_nan=False))
    tmp.replace(file)
    return file.name


def plan(rows):
    cases = {key(j): j for j in jobs("fresh")}
    for r in rows:
        choices = {m: r[m] for m in ARMS if eligible(r, m)}
        assert all(not r[m]["structure"] or m in choices for m in ARMS)
        if choices:
            yield cases[key(r)], choices


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    logging.getLogger("beamfeat").setLevel(logging.ERROR)
    tasks = list(plan(archive("fresh")))
    if args.run:
        OUT.mkdir(exist_ok=True)
        tasks.sort(key=lambda t: -t[0]["n"] * t[0]["p"] * len(t[1]))
        with get_context("fork").Pool(args.workers, maxtasksperchild=25) as pool:
            for name in pool.imap_unordered(audit, tasks):
                print(name, flush=True)
        records = [r for file in sorted(OUT.glob("*.json")) for r in json.loads(file.read_text())]
        with FILE.open("w", newline="") as f:
            writer = csv.DictWriter(f, records[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    with FILE.open() as f:
        records = list(csv.DictReader(f))
    expected = {(key(job), m) for job, subset in tasks for m in subset}
    assert len(records) == len(expected) and {(r["case"], r["arm"]) for r in records} == expected
    for m in ARMS:
        checked = [r for r in records if r["arm"] == m]
        print(
            m,
            len(checked),
            sum(r["proven"] == "True" for r in checked),
            sum(r["literal"] == "True" for r in checked),
        )
