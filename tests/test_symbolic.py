"""Full precision symbolic export, domain retention and display-only factoring."""

from __future__ import annotations

import pickle
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import sympy as sp
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from beamfeat import BeamFeatRegressor, combine, leaf, transform
from beamfeat._symbolic import factor_equation
from beamfeat.expression import _sympy_builders, category_indicator


def nodes(expr):
    return sum(1 for _ in sp.preorder_traversal(expr))


def fixed(features, coefficients, intercept=0):
    """A specified raw-scale fit, including forms search might reasonably skip."""
    model = BeamFeatRegressor()
    model.features_ = features
    model.coef_ = np.array(coefficients)
    model.intercept_ = intercept
    model.model_ = object() if features else None
    model.scaler_ = SimpleNamespace(scale_=np.ones(len(features)), mean_=np.zeros(len(features)))
    return model


def test_contract_and_optional_dependency(monkeypatch):
    with pytest.raises(NotFittedError):
        BeamFeatRegressor().sympy_equation()
    model = fixed([], [], 1.25)
    assert float(model.sympy_equation(simplify=True)) == 1.25
    with pytest.raises(TypeError, match="bool"):
        model.sympy_equation(simplify="yes")
    monkeypatch.setitem(sys.modules, "sympy", None)
    with pytest.raises(ImportError, match=r"beamfeat\[display\]"):
        model.sympy_equation()


@pytest.mark.parametrize("node_penalty", [0.0, 0.0003])
def test_whole_model_export_is_read_only(node_penalty):
    X = np.random.default_rng(77).uniform(1, 2, (300, 4))
    a, b, c, d = X.T
    model = BeamFeatRegressor(node_penalty=node_penalty, beam_width=12, random_state=39)
    model.fit(X, a * b / c + 0.3 * d**2)
    before = model.predict(X)
    recorded = model.equation(), model.equation_nodes_, model.fdr_scope_, model.formulas()
    assert model.features_
    raw, short = model.sympy_equation(), model.sympy_equation(simplify=True)
    assert nodes(short) <= nodes(raw)
    for expr in raw, short:
        symbols = sorted(expr.free_symbols, key=str)
        values = sp.lambdify(symbols, expr, "numpy")(*(X[:, int(s.name[1:])] for s in symbols))
        np.testing.assert_allclose(values, before, atol=1e-12, rtol=1e-12)
    np.testing.assert_array_equal(model.predict(X), before)
    assert recorded == (model.equation(), model.equation_nodes_, model.fdr_scope_, model.formulas())
    assert pickle.loads(pickle.dumps(model)).sympy_equation(simplify=True) == short
    assert clone(model).get_params() == model.get_params()


def test_keep_small_coefficients_and_distinct_symbols():
    model = fixed([leaf("a b"), leaf("a-b"), leaf("a_b")], [1e-30, -0.1, 1.001])
    expr = model.sympy_equation(simplify=True)
    assert {x.name for x in expr.free_symbols} == {"a_b", "a_b_2", "a_b_3"}
    assert {float(v) for v in expr.atoms(sp.Float)} == {1e-30, -0.1, 1.001}


@pytest.mark.parametrize("operator", ["log", "sqrt", "reciprocal", "abs", "sign", "sin", "exp"])
def test_extract_repeated_function_without_changing_its_arguments(operator):
    a, b, x = map(leaf, "abx")
    common = transform(operator, x)
    model = fixed([combine("mul", v, common) for v in (a, b, leaf("c"))], [0.25, -1.5, 3.0], 0.7)
    raw, short = model.sympy_equation(), model.sympy_equation(simplify=True)
    assert nodes(short) < nodes(raw)
    assert short.has(common.to_sympy())
    assert sp.expand(raw - short) == 0
    assert factor_equation(short) == short
    assert raw.atoms(sp.Float) == short.atoms(sp.Float)


def test_ties_leave_the_original_tree_intact():
    x, y, z = sp.symbols("x y z")
    expr = 2 * x * sp.log(z) + 3 * y * sp.log(z) + 5
    assert factor_equation(expr) == expr


def test_shared_power_survives_a_lower_power_in_another_term():
    x, a, b, c = sp.symbols("x a b c")
    raw = a * x**3 + b * x**3 + c * x
    short = factor_equation(raw)
    assert nodes(short) == nodes(x**3 * (a + b) + c * x) < nodes(raw)
    assert sp.expand(short - raw) == 0
    assert factor_equation(short) == short


def test_export_factors_a_sum_inside_a_weighted_feature():
    x, a, b = map(leaf, "xab")
    term = combine("add", combine("mul", x, a), combine("mul", x, b))
    model = fixed([term], [0.125])
    raw, short = model.sympy_equation(), model.sympy_equation(simplify=True)
    assert nodes(short) < nodes(raw)
    assert sp.expand(short - raw) == 0
    # The same sum inside a function or a denominator must stay intact.
    for op in ("log", "sqrt", "reciprocal"):
        wrapped = fixed([transform(op, term)], [0.125])
        assert wrapped.sympy_equation(simplify=True) == wrapped.sympy_equation()


def test_only_identical_coefficients_can_be_shared():
    near = np.nextafter(0.25, 1.0)
    model = fixed(list(map(leaf, "xyz")), [0.25, 0.25, near])
    raw, short = model.sympy_equation(), model.sympy_equation(simplify=True)
    assert nodes(short) < nodes(raw)
    assert short.atoms(sp.Float) == raw.atoms(sp.Float)
    assert len(short.atoms(sp.Float)) == 2
    assert sp.expand(short - raw) == 0


def test_symbol_tie_leaves_both_quadratics_factorable():
    x, y = sp.symbols("x y")
    raw = 0.5 * x + 0.5 * y + 2 * x**2 + 3 * y**2
    short = factor_equation(raw)
    assert nodes(short) == nodes(x * (0.5 + 2 * x) + y * (0.5 + 3 * y))
    assert sp.expand(short - raw) == 0


def test_factor_repeated_indicator_and_shift():
    x, y, z = map(leaf, "xyz")
    for term in (
        category_indicator(x, 2),
        transform("log_shift", x, const=1.5),
        transform("sin_scaled", x, const=0.375),
        transform("inv_shift", x, const=-3),
    ):
        model = fixed([combine("mul", t, term) for t in (y, z)], [0.125, -0.25])
        raw, short = model.sympy_equation(), model.sympy_equation(simplify=True)
        assert nodes(raw) > nodes(short)
        assert sp.expand(raw - short) == 0


def test_export_prevents_eager_cancellation_before_factoring():
    x, y = leaf("x"), leaf("y")
    ratio = combine("div", combine("mul", x, y), x)
    root = transform("square", transform("sqrt", x))
    nested = transform("exp", transform("log", y))
    model = fixed([ratio, root, nested], [1, 3, 2])
    sx, sy = sp.symbols("x y", real=True)
    for expr in (model.sympy_equation(), model.sympy_equation(simplify=True)):
        assert expr.has(1 / sx) and expr.has(sp.sqrt(sx)) and expr.has(sp.log(sy))
        values = sp.lambdify((sx, sy), expr, "numpy")
        with np.errstate(all="ignore"):
            out = values(np.array([0.0, -1.0, 1.0, 2.0]), np.array([1.0, 1.0, -1.0, 3.0]))
        assert np.isnan(out[:3]).all()
        assert out[-1] == pytest.approx(15)


def test_zero_coefficient_keeps_pole_and_never_introduces_division():
    x, y = sp.symbols("x y", real=True)
    model = fixed([transform("reciprocal", leaf("x")), leaf("y")], [0, 2])
    expr = model.sympy_equation(simplify=True)
    assert expr.has(1 / x)
    assert expr.subs(x, 0).has(sp.nan)
    polynomial = 2 * x**2 + 3 * x + 4 * x * y
    short = factor_equation(polynomial)
    assert nodes(short) < nodes(polynomial)
    assert sp.expand(polynomial - short) == 0
    assert short.subs(x, 0) == 0
    assert factor_equation(x) is x


def test_both_builder_modes_agree_on_regular_inputs():
    eager, held = _sympy_builders(), _sympy_builders(evaluate=False)
    assert eager.keys() == held.keys()
    x, y = sp.symbols("x y", real=True)
    for op in eager:
        if op in {"add", "sub", "mul", "div"}:
            args = (x, y)
        elif op.endswith(("_scaled", "_shift")) or op in {"level", "pow"}:
            args = (x, sp.Rational(3, 2))
        else:
            args = (x,)
        left = eager[op](*args).subs({x: 2, y: 3})
        right = held[op](*args).subs({x: 2, y: 3})
        assert float(left) == pytest.approx(float(right)), op
