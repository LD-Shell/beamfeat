"""Factor common polynomial factors in an exported formula without cancellation."""

from __future__ import annotations

import ast
import operator
from collections import defaultdict

import sympy as sp


def parse_formula(text):
    """Read only the numeric operators and functions used by the wrapper."""
    binary = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
    }
    functions = {
        k: getattr(sp, k) for k in ("exp", "log", "sqrt", "Abs", "Piecewise", "Eq", "sin", "cos", "sign")
    }

    def visit(t):
        if isinstance(t, ast.Constant):
            if isinstance(t.value, bool):
                return t.value
            if isinstance(t.value, int):
                return sp.Integer(t.value)
            if isinstance(t.value, float):
                return sp.Float(ast.get_source_segment(text, t))
        if isinstance(t, ast.Name):
            return sp.Symbol(t.id)
        if isinstance(t, ast.UnaryOp) and isinstance(t.op, ast.USub):
            return -visit(t.operand)
        if isinstance(t, ast.BinOp) and type(t.op) in binary:
            return binary[type(t.op)](visit(t.left), visit(t.right))
        if (
            isinstance(t, ast.Call)
            and isinstance(t.func, ast.Name)
            and t.func.id in functions
            and not t.keywords
        ):
            return functions[t.func.id](*(visit(a) for a in t.args))
        if isinstance(t, ast.Tuple):
            return tuple(visit(a) for a in t.elts)
        raise ValueError(f"Unknown syntax in equation: {ast.dump(t)}")

    return visit(ast.parse(text, mode="eval").body)


def nodes(expr):
    return sum(1 for _ in sp.preorder_traversal(expr))


def polynomial(expr):
    if expr.is_Symbol or (expr.is_Number and expr.is_finite and expr.is_real):
        return True
    if expr.is_Add or expr.is_Mul:
        return all(polynomial(arg) for arg in expr.args)
    if expr.is_Pow:
        return bool(expr.exp.is_Integer and expr.exp.is_positive and polynomial(expr.base))
    return False


def factor(expr):
    """Use distributivity on polynomial addends only, preserving every other subtree.

    Remove factors by occurrence, never by division. Construct sums and products
    without evaluation so no floating point coefficients are recomputed.
    """
    if not expr.is_Add:
        return expr
    terms = list(expr.args)
    while True:
        groups = defaultdict(list)
        for i, term in enumerate(terms):
            if term.is_Mul and polynomial(term):
                for part in term.args:
                    groups[part].append(i)
        improvements = []
        for part, ids in groups.items():
            if len(ids) < 2:
                continue
            pieces = []
            for i in ids:
                factors = list(terms[i].args)
                factors.remove(part)
                pieces.append(factors[0] if len(factors) == 1 else sp.Mul(*factors, evaluate=False))
            replacement = sp.Mul(part, sp.Add(*pieces, evaluate=False), evaluate=False)
            saving = sum(nodes(terms[i]) for i in ids) - nodes(replacement) + int(len(ids) == len(terms))
            if saving > 0:
                improvements.append((saving, ids, replacement))
        if not improvements:
            break
        _, ids, replacement = max(improvements, key=lambda item: item[0])
        terms = [t for i, t in enumerate(terms) if i not in ids] + [replacement]
    result = terms[0] if len(terms) == 1 else sp.Add(*terms, evaluate=False)
    return result if nodes(result) < nodes(expr) else expr


def verify_factorization(original, factored):
    """Check the untouched terms and compare polynomials in exact arithmetic."""

    def split(expr):
        terms = sp.Add.make_args(expr)
        opaque = sorted((t for t in terms if not polynomial(t)), key=sp.default_sort_key)
        block = sp.Add(*(t for t in terms if polynomial(t)), evaluate=False)
        return opaque, block

    before, left = split(original)
    after, right = split(factored)
    assert before == after
    constants = {c: sp.Rational(c) for c in left.atoms(sp.Float) | right.atoms(sp.Float)}
    assert sp.expand(left.xreplace(constants) - right.xreplace(constants)) == 0
