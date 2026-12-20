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
        factors.extend(sp.Mul.make_args(inner))
    return sp.Mul(*factors, evaluate=False)


def _groups(parts, *, refine):
    """Group terms by a shared factor. Try higher powers on the second pass."""
    occurrences = defaultdict(list)
    for i, counts in enumerate(parts):
        for part in counts:
            occurrences[part].append(i)
    for part, indices in occurrences.items():
        if len(indices) < 2:
            continue
        yield tuple(indices)
        if not refine:
            continue
        # A lone x can hide the x**3 in a*x**3 + b*x**3 + c*x. Only
        # exponents present in the sum can produce distinct groups.
        powers = sorted({parts[i][part] for i in indices})
        for power in powers[1:]:
            subset = tuple(i for i in indices if parts[i][part] >= power)
            if len(subset) > 1:
                yield subset


def _best_group(sp, terms, *, refine):
    """Find the largest strict saving, breaking ties in traversal order."""
    parts = [_factors(t) for t in terms]
    keys = parts
    if not refine:
        keys = [Counter({p: n for p, n in term.items() if not p.is_Number}) for term in parts]
    sizes = [sum(1 for _ in sp.preorder_traversal(t)) for t in terms]
    best, saving = None, 0
    for indices in dict.fromkeys(_groups(keys, refine=refine)):
        common = reduce(Counter.__and__, (keys[i] for i in indices))
        rest = [_product(sp, parts[i] - common) for i in indices]
        candidate = _product(sp, common, inner=sp.Add(*rest, evaluate=False))
        # The outer addition also disappears if it has only one term left.
        before = sum(sizes[i] for i in indices) + int(len(indices) == len(terms))
        gain = before - sum(1 for _ in sp.preorder_traversal(candidate))
        if gain > saving:
            best, saving = (indices, common, rest), gain
    return best


def _factor_sum(sp, terms, *, refine):
    """Collect one group at a time, factoring its remaining sum too."""
    while len(terms) > 1 and (group := _best_group(sp, terms, refine=refine)) is not None:
        indices, common, rest = group
        combined = _product(sp, common, inner=_factor_sum(sp, rest, refine=refine))
        terms = [t for i, t in enumerate(terms) if i not in indices] + [combined]
    return sp.Add(*terms, evaluate=False)


def _refine(sp, expr):
    """Visit nested sums and products, leaving all other subtrees intact."""
    if expr.is_Add:
        return _factor_sum(sp, [_refine(sp, t) for t in expr.args], refine=True)
    if expr.is_Mul and any(arg.is_Add or arg.is_Mul for arg in expr.args):
        factors = [f for arg in expr.args for f in sp.Mul.make_args(_refine(sp, arg))]
        return sp.Mul(*factors, evaluate=False)
    return expr


def factor_equation(expr):
    """Collect symbolic factors first, then refine sums inside that result.

    Factoring a repeated scalar too early can separate x from x**2. Every
    rewrite must save nodes, so the refinement cannot undo an earlier saving.
    Only sums and products are traversed. Poles and functions stay intact.
    """
    sp = _import_sympy()
    if expr.is_Add:
        expr = _factor_sum(sp, list(expr.args), refine=False)
    return _refine(sp, expr)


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
