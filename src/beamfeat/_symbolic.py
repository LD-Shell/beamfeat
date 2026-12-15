"""Whole regression equations and conservative common-factor extraction."""

from __future__ import annotations

from collections import Counter, defaultdict
from functools import reduce

from beamfeat._rendering import _linear_terms
from beamfeat.expression import _import_sympy, _sympy_builders, _sympy_symbols


def _factors(term):
    """Read positive integer powers of variables without expanding powers.

    Every other power, including a reciprocal or root, is a single factor.
    Functions and sums are also indivisible. Nothing is divided out.
    """
    if term.is_Mul:
        parts = Counter()
        for arg in term.args:
            parts.update(_factors(arg))
        return parts
    if term.is_Pow and term.base.is_Symbol and term.exp.is_Integer and term.exp.is_positive:
        return Counter({term.base: int(term.exp)})
    return Counter({term: 1})


def _product(sp, parts, *, coefficient=None, inner=None):
    factors = [] if coefficient is None else [coefficient]
    for part, count in parts.items():
        if part.is_Symbol and count > 1:
            factors.append(sp.Pow(part, count, evaluate=False))
        else:
            factors.extend([part] * count)
    if inner is not None:
        factors.append(inner)
    return sp.Mul(*factors, evaluate=False)


def _best_group(sp, terms):
    """Find the largest strict saving, breaking ties in traversal order."""
    parts = [_factors(t) for t in terms]
    groups = defaultdict(list)
    for i, counts in enumerate(parts):
        for part in counts:
            if not part.is_Number:
                groups[part].append(i)
    sizes = [sum(1 for _ in sp.preorder_traversal(t)) for t in terms]
    best, saving = None, 0
    for indices in dict.fromkeys(tuple(ids) for ids in groups.values() if len(ids) > 1):
        common = reduce(Counter.__and__, (parts[i] for i in indices))
        common = Counter({p: count for p, count in common.items() if not p.is_Number})
        inner = sp.Add(*(_product(sp, parts[i] - common) for i in indices), evaluate=False)
        candidate = _product(sp, common, inner=inner)
        # The outer addition also disappears if it has only one term left.
        before = sum(sizes[i] for i in indices) + int(len(indices) == len(terms))
        gain = before - sum(1 for _ in sp.preorder_traversal(candidate))
        if gain > saving:
            best, saving = (indices, common, inner), gain
    return best


def factor_equation(expr):
    """Factor repeated products in a sum using only distributivity.

    Work on real expressions from the exporter. Leave opaque subtrees intact
    and retain all coefficients, even when a sum would cancel to zero.
    """
    if not expr.is_Add:
        return expr
    sp = _import_sympy()
    terms = list(expr.args)
    while len(terms) > 1 and (group := _best_group(sp, terms)) is not None:
        indices, common, inner = group
        combined = _product(sp, common, inner=factor_equation(inner))
        terms = [t for i, t in enumerate(terms) if i not in indices] + [combined]
    return sp.Add(*terms, evaluate=False)


def regression_expression(model, *, simplify):
    """Build an unevaluated sum on the raw scale, before any cancellation."""
    sp = _import_sympy()
    if model.model_ is None:
        return sp.Float(float(model.intercept_), 17)
    weights, offset = _linear_terms(model.coef_, model.intercept_, model.scaler_, None, include_zeros=True)
    builders = _sympy_builders(evaluate=False)
    symbols = _sympy_symbols(set().union(*(node.columns() for node in model.features_)))
    terms = []
    for i, weight in weights:
        feature = model.features_[i]._to_sympy(symbols, builders)
        terms.append(_product(sp, _factors(feature), coefficient=sp.Float(weight, 17)))
    if offset != 0.0:
        terms.append(sp.Float(offset, 17))
    expr = sp.Add(*terms, evaluate=False)
    return factor_equation(expr) if simplify else expr
