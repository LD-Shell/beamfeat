"""Checks for the optional display experiment."""

import pytest
import sympy as sp
from factoring import factor, nodes, parse_formula


def test_collect_shared_polynomial_factor():
    expr = parse_formula("2*x*y + 3*x*z + 4*x*t + 5*x*w + 3")
    simpler = factor(expr)
    assert nodes(simpler) < nodes(expr)
    assert sp.expand(simpler - expr) == 0
    assert factor(simpler) == simpler


@pytest.mark.parametrize(
    "text", ["log(x)", "sqrt(x)", "1/x", "exp(1/x)", "Piecewise((1, Eq(x, 2)), (0, True))"]
)
def test_preserve_sensitive_terms_verbatim(text):
    sensitive = parse_formula(text)
    expr = sensitive + parse_formula("2*a*b + 2*a*c + 2*a*d + 2*a*e")
    simpler = factor(expr)
    assert simpler.has(sensitive)
    assert nodes(simpler) < nodes(expr)
    assert sp.expand(simpler - expr) == 0


def test_shared_factor_zero_does_not_change_domain():
    expr = parse_formula("x*y + x*z + x*t + x*u + 1/y")
    simpler = factor(expr)
    x, y = sp.symbols("x y")
    assert sp.expand(simpler - expr) == 0
    assert simpler.subs(x, 0) == 1 / y
    assert simpler.subs(y, 0).has(sp.zoo)


def test_unrecognized_call_rejected():
    with pytest.raises(ValueError):
        parse_formula("unknown(x)")
