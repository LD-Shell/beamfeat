"""The trigonometric transforms ``sin`` and ``cos``, and ``angle_columns``, which applies them."""

from __future__ import annotations

import re
import warnings

import numpy as np
import pytest
from sklearn.base import clone

from beamfeat import BeamFeatRegressor
from beamfeat.expression import OPERATORS, Evaluator, UnitError, combine, leaf, transform
from beamfeat.search import ANGLE_OPS, DEFAULT_UNARY, BeamSearch

TRIG_ARGUMENT = re.compile(r"(?:sin|cos)\(([^()]*)\)")
PANEL = {"max_depth": 3, "beam_width": 40, "random_state": 0}


def _torque(seed, n=500):
    """``y = x0*x1*sin(x2)``, the torque law, at 0.1% noise."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(1, 5, (n, 3))
    signal = X[:, 0] * X[:, 1] * np.sin(X[:, 2])
    return X, signal, signal + rng.normal(0, 1e-3 * np.std(signal), n)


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


class TestAngleColumns:
    def test_search_applies_sin_and_cos_to_named_columns_only(self):
        search = BeamSearch(angle_columns=("b",))
        assert search._unary_for(leaf("b")) == DEFAULT_UNARY + ANGLE_OPS
        assert search._unary_for(leaf("a")) == DEFAULT_UNARY
        assert search._unary_for(transform("log", leaf("b"))) == DEFAULT_UNARY
        assert BeamSearch()._unary_for(leaf("b")) == DEFAULT_UNARY

    @pytest.mark.parametrize("seed", [0, 1])
    def test_finds_the_torque_law(self, seed):
        X, signal, y = _torque(seed)
        # exact_form has sines of its own, so it is off in both.
        model = BeamFeatRegressor(**PANEL, angle_columns=[2], exact_form=False).fit(X, y)
        arguments = [a for formula in model.feature_formulas_ for a in TRIG_ARGUMENT.findall(formula)]
        assert arguments and set(arguments) == {"x2"}
        assert model.score(X, signal) > 0.999
        plain = BeamFeatRegressor(**PANEL, exact_form=False).fit(X, y)
        assert plain.score(X, signal) < model.score(X, signal)

    def test_none_or_empty_changes_nothing(self):
        X, _, y = _torque(0)
        default = BeamFeatRegressor(**PANEL).fit(X, y)
        for value in (None, [], ()):
            model = BeamFeatRegressor(**PANEL, angle_columns=value).fit(X, y)
            assert model.feature_formulas_ == default.feature_formulas_
            np.testing.assert_array_equal(model.predict(X), default.predict(X))

    def test_names_from_a_dataframe(self):
        pd = pytest.importorskip("pandas")
        X, _, y = _torque(0)
        frame = pd.DataFrame(X, columns=["r", "F", "theta"])
        model = BeamFeatRegressor(**PANEL, angle_columns=["theta"]).fit(frame, y)
        assert any("sin(theta)" in formula for formula in model.feature_formulas_)

    @pytest.mark.parametrize(
        ("value", "error"),
        [([3], ValueError), (["nope"], ValueError), ([1.5], TypeError), ([True], TypeError), ("x2", TypeError)],
    )
    def test_rejects_what_names_no_column(self, value, error):
        X, _, y = _torque(0, n=100)
        with pytest.raises(error, match="angle_columns"):
            BeamFeatRegressor(angle_columns=value).fit(X, y)

    def test_get_params_and_clone(self):
        model = BeamFeatRegressor(angle_columns=[2])
        assert model.get_params()["angle_columns"] == [2]
        assert clone(model).angle_columns == [2]

    def test_warns_when_an_angle_looks_like_degrees(self):
        X, _, y = _torque(0, n=200)
        X[:, 2] = np.degrees(X[:, 2])
        with pytest.warns(UserWarning, match=r"likely degrees: x2 \(\|x\| up to [0-9.]+\)\. sin and cos take radians"):
            BeamFeatRegressor(max_depth=1, angle_columns=[2]).fit(X, y)

    def test_no_warning_for_radians_or_when_nothing_is_named(self):
        X, _, y = _torque(0, n=200)
        degrees = X.copy()
        degrees[:, 2] = np.degrees(degrees[:, 2])
        for data, named in ((X, [2]), (degrees, None)):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                BeamFeatRegressor(max_depth=1, angle_columns=named).fit(data, y)
            assert not [w for w in caught if "likely degrees" in str(w.message)]

    def test_search_raises_for_an_angle_column_not_in_the_data(self):
        with pytest.raises(ValueError, match="angle_columns names columns the data does not have"):
            BeamSearch(angle_columns=("theta",)).run({"a": np.arange(1.0, 11.0)}, np.arange(10.0))

    def test_search_takes_column_names_only(self):
        with pytest.raises(TypeError, match="not one string"):
            BeamSearch(angle_columns="theta")
        for value in ((2,), ("",)):
            with pytest.raises(ValueError, match="angle_columns must name input columns"):
                BeamSearch(angle_columns=value)
