"""The category indicator ``[x = c]`` and ``categorical_columns``, which puts it in place of a column."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import clone

from beamfeat import BeamFeatClassifier, BeamFeatRegressor
from beamfeat.expression import (
    CATEGORY_OP,
    OPERATORS,
    Evaluator,
    category_indicator,
    combine,
    leaf,
    parametric_operators,
)
from beamfeat.search import CATEGORY_LIMIT, BeamSearch

PANEL = {"max_depth": 2, "beam_width": 30, "random_state": 0}


def _grouped(seed, n=600, noise=0.1):
    """``y = 3*[g = 2]*x + 2*[g = 4]``: a slope in one group and a step in another, with a noise code column."""
    rng = np.random.default_rng(seed)
    g = rng.integers(0, 5, n).astype(float)
    x = rng.normal(size=n)
    X = np.column_stack([g, x, rng.integers(0, 4, n).astype(float)])
    signal = 3 * (g == 2) * x + 2 * (g == 4)
    return X, signal, signal + rng.normal(0, noise * np.std(signal), n)


class TestIndicator:
    def test_registered_with_its_level_and_not_a_fitted_operator(self):
        assert OPERATORS[CATEGORY_OP].arity == 1
        assert OPERATORS[CATEGORY_OP].parametric
        assert CATEGORY_OP not in parametric_operators()
        with pytest.raises(ValueError, match="unknown fitted operator"):
            BeamSearch(fitted_ops=(CATEGORY_OP,))

    def test_values_name_depth_and_sympy(self):
        sympy = pytest.importorskip("sympy")
        node = category_indicator(leaf("g"), 3.0)
        assert node.name == "[g = 3]"
        assert category_indicator(leaf("g"), 0.5).name == "[g = 0.5]"
        assert node.depth == 0
        assert combine("mul", node, leaf("x")).depth == 1
        g = np.array([1.0, 3.0, 2.0, 3.0])
        np.testing.assert_array_equal(Evaluator({"g": g}).evaluate(node), [0.0, 1.0, 0.0, 1.0])
        assert str(node.to_sympy()) == "Piecewise((1, Eq(g, 3)), (0, True))"
        assert isinstance(node.to_sympy(), sympy.Piecewise)

    def test_dimensionless_whatever_the_column(self):
        pint = pytest.importorskip("pint")
        ureg = pint.UnitRegistry()
        assert category_indicator(leaf("g", 1.0 * ureg.meter), 2.0).unit.dimensionless


class TestSearchInputs:
    def test_a_named_column_gets_its_indicators_beside_it(self):
        data = {"g": np.array([0.0, 1.0, 2.0, 1.0, 0.0, 2.0]), "x": np.arange(6.0)}
        inputs = BeamSearch(categorical_columns=("g",))._inputs(Evaluator(data))
        assert [node.name for node in inputs] == ["g", "[g = 0]", "[g = 1]", "[g = 2]", "x"]
        assert BeamSearch()._inputs(Evaluator(data)) == Evaluator(data).leaf_nodes()

    def test_two_values_give_no_indicator(self):
        data = {"g": np.array([5.0, 7.0, 5.0, 7.0]), "x": np.arange(4.0)}
        inputs = BeamSearch(categorical_columns=("g",))._inputs(Evaluator(data))
        assert [node.name for node in inputs] == ["g", "x"]

    def test_indicators_take_no_transform(self):
        search = BeamSearch(categorical_columns=("g",), fitted_ops=("pow",))
        assert search._unary_for(category_indicator(leaf("g"), 1.0)) == ()
        assert search._unary_for(leaf("x")) == search.unary_ops

    def test_raises_for_too_many_values_or_a_missing_column(self):
        many = {"g": np.arange(CATEGORY_LIMIT + 1.0), "x": np.ones(CATEGORY_LIMIT + 1)}
        with pytest.raises(ValueError, match="likely a measurement"):
            BeamSearch(categorical_columns=("g",))._inputs(Evaluator(many))
        with pytest.raises(ValueError, match="categorical_columns names columns the data does not have"):
            BeamSearch(categorical_columns=("site",)).run({"a": np.arange(1.0, 11.0)}, np.arange(10.0))

    def test_takes_names_only_and_not_an_angle_column(self):
        with pytest.raises(TypeError, match="categorical_columns takes a sequence"):
            BeamSearch(categorical_columns="g")
        with pytest.raises(ValueError, match="categorical_columns must name input columns"):
            BeamSearch(categorical_columns=(2,))
        with pytest.raises(ValueError, match="both angle_columns and categorical_columns"):
            BeamSearch(angle_columns=("g",), categorical_columns=("g",))


class TestCategoricalColumns:
    @pytest.mark.parametrize("seed", [0, 1])
    def test_finds_the_grouped_law(self, seed):
        X, signal, y = _grouped(seed)
        model = BeamFeatRegressor(**PANEL, categorical_columns=[0, 2]).fit(X, y)
        assert "[x0 = 2]" in " ".join(model.feature_formulas_)
        assert model.score(X, signal) > 0.95
        assert BeamFeatRegressor(**PANEL).fit(X, y).score(X, signal) < model.score(X, signal)

    def test_none_or_empty_changes_nothing(self):
        X, _, y = _grouped(0, n=300)
        default = BeamFeatRegressor(**PANEL).fit(X, y)
        for value in (None, [], ()):
            model = BeamFeatRegressor(**PANEL, categorical_columns=value).fit(X, y)
            assert model.feature_formulas_ == default.feature_formulas_
            np.testing.assert_array_equal(model.predict(X), default.predict(X))

    def test_names_from_a_dataframe_and_sympy_matches_predict(self):
        pd = pytest.importorskip("pandas")
        sympy = pytest.importorskip("sympy")
        X, _, y = _grouped(0)
        frame = pd.DataFrame(X, columns=["site", "dose", "batch"])
        model = BeamFeatRegressor(**PANEL, categorical_columns=["site"]).fit(frame, y)
        assert any("[site = 2]" in formula for formula in model.feature_formulas_)
        assert r"\left[site = 2\right]" in model.latex()
        assert "cases" not in model.latex()
        data = {"site": X[:, 0], "dose": X[:, 1], "batch": X[:, 2]}
        for node, expression in zip(model.features_, model.to_sympy()):
            symbols = sorted(expression.free_symbols, key=str)
            values = sympy.lambdify(symbols, expression, "numpy")(*(data[str(s)] for s in symbols))
            np.testing.assert_allclose(values * np.ones(len(X)), Evaluator(data).transform_values(node))

    def test_a_new_value_sets_every_indicator_to_zero(self):
        X, _, y = _grouped(0)
        model = BeamFeatRegressor(**PANEL, categorical_columns=[0]).fit(X, y)
        unseen = X[:5].copy()
        unseen[:, 0] = 9.0
        assert np.all(np.isfinite(model.predict(unseen)))
        indicators = [i for i, f in enumerate(model.feature_formulas_) if f.startswith("[x0 = ") and f.endswith("]")]
        if indicators:
            assert np.all(model.transform(unseen)[:, indicators] == 0)

    @pytest.mark.parametrize(
        ("value", "error"),
        [([3], ValueError), (["nope"], ValueError), ([1.5], TypeError), ([True], TypeError), ("x0", TypeError)],
    )
    def test_rejects_what_names_no_column(self, value, error):
        X, _, y = _grouped(0, n=100)
        with pytest.raises(error, match="categorical_columns"):
            BeamFeatRegressor(categorical_columns=value).fit(X, y)

    def test_get_params_and_clone(self):
        model = BeamFeatRegressor(categorical_columns=[0])
        assert model.get_params()["categorical_columns"] == [0]
        assert clone(model).categorical_columns == [0]

    def test_classifier(self):
        rng = np.random.default_rng(0)
        g = rng.integers(0, 4, 800).astype(float)
        X = np.column_stack([g, rng.normal(size=800)])
        y = ((g == 1) | (g == 3)).astype(int) ^ (rng.random(800) < 0.05)
        model = BeamFeatClassifier(**PANEL, categorical_columns=[0]).fit(X, y)
        assert any("[x0 = " in formula for formula in model.feature_formulas_)
        assert model.score(X, y) > 0.9

    def test_input_test_tests_the_column_of_an_indicator(self):
        X, _, y = _grouped(0)
        model = BeamFeatRegressor(**PANEL, categorical_columns=[0, 2], input_test=True).fit(X, y)
        tested = {record["column"] for record in model.input_report_}
        assert tested <= {"x0", "x1", "x2"}
        assert "x0" in tested
