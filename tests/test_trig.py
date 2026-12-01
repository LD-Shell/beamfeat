"""The opt-in trigonometric transforms ``sin`` and ``cos``."""

from __future__ import annotations

import numpy as np
import pytest

from beamfeat.expression import OPERATORS, Evaluator, UnitError, combine, leaf, transform
from beamfeat.search import DEFAULT_UNARY


@pytest.fixture
def ureg():
    pint = pytest.importorskip("pint")
    return pint.UnitRegistry()


@pytest.mark.parametrize("op", ["sin", "cos"])
class TestTrig:
    def test_registered_and_off_by_default(self, op):
        assert OPERATORS[op].arity == 1
        assert not OPERATORS[op].parametric
        assert op not in DEFAULT_UNARY

    def test_formula_values_and_sympy(self, op):
        pytest.importorskip("sympy")
        node = transform(op, leaf("x0"))
        assert node.name == f"{op}(x0)"
        x = np.array([0.5, 1.0, 2.0, 4.0])
        np.testing.assert_allclose(Evaluator({"x0": x}).evaluate(node), getattr(np, op)(x))
        assert str(node.to_sympy()) == f"{op}(x0)"

    def test_of_a_product(self, op):
        pytest.importorskip("sympy")
        node = transform(op, combine("mul", leaf("x0"), leaf("x1")))
        x0, x1 = np.array([1.0, 2.0, 3.0]), np.array([0.5, 1.5, 2.5])
        np.testing.assert_allclose(Evaluator({"x0": x0, "x1": x1}).evaluate(node), getattr(np, op)(x0 * x1))
        assert str(node.to_sympy()) == f"{op}(x0*x1)"

    def test_requires_dimensionless(self, ureg, op):
        with pytest.raises(UnitError, match="dimensionless"):
            transform(op, leaf("d", 1.0 * ureg.meter))

    def test_allows_a_dimensionless_ratio(self, ureg, op):
        ratio = combine("div", leaf("a", 1.0 * ureg.meter), leaf("b", 1.0 * ureg.meter))
        assert transform(op, ratio).unit.dimensionless
