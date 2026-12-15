"""Check formal identities without assuming a denominator is nonzero."""

from __future__ import annotations

import sympy as sp


def nodes(expr):
    return sum(1 for _ in sp.preorder_traversal(expr))


def verify(original, simplified):
    """Compare exact polynomials in independent placeholders.

    In particular, x and 1/x are unrelated symbols. Even cancelling x/x
    or replacing a logarithm by a different one would fail this check.
    Treat each fitted floating-point value as an independent symbol too.
    """
    placeholders = {}

    def polynomial(expr):
        if expr.is_Add or expr.is_Mul:
            return expr.func(*(polynomial(arg) for arg in expr.args))
        if expr.is_Pow and expr.base.is_Symbol and expr.exp.is_Integer and expr.exp.is_positive:
            return polynomial(expr.base) ** expr.exp
        if expr.is_Integer:
            return expr
        if expr not in placeholders:
            placeholders[expr] = sp.Dummy()
        return placeholders[expr]

    assert nodes(simplified) <= nodes(original)
    assert simplified.free_symbols == original.free_symbols
    if original != simplified:
        assert nodes(simplified) < nodes(original)
        left = polynomial(original)
        count = len(placeholders)
        right = polynomial(simplified)
        assert len(placeholders) == count
        assert sp.expand(left - right) == 0
