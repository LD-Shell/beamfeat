"""Whole equations fitted at once, and the rounding of coefficients."""

import re
import warnings

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

import beamfeat._whole_equation as step
from beamfeat import BeamFeatRegressor
from beamfeat._operators import _input_clear_of_pole
from beamfeat._round_constants import _fit as _least_squares
from beamfeat._round_constants import round_constants
from beamfeat._whole_equation import (
    _cancelled,
    _centred_ranks,
    _full_rank,
    eliminate,
    fraction_lists,
    power_factor,
    relevant_inputs,
    term_lists,
    whole_equation,
)
from beamfeat.expression import Evaluator, combine, leaf, transform


def _joint_law(n=300, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 3, (n, 2))
    y = 3 * X[:, 0] - X[:, 0] ** 2 - 2 * X[:, 0] * X[:, 1]
    return X, y + noise * rng.standard_normal(n)


def _fit(X, y, **settings):
    settings = {"beam_width": 10, "max_depth": 1, "random_state": 0, **settings}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return BeamFeatRegressor(**settings).fit(X, y)


def _sum(a, b):
    return combine("add", a, b)


def _found(X, y):
    evaluator = Evaluator({f"x{i}": X[:, i] for i in range(X.shape[1])})
    nodes = whole_equation(evaluator.leaf_nodes(), evaluator.transform_values, X, y, 0)
    design = np.column_stack([np.ones(len(y))] + [evaluator.transform_values(node) for node in nodes])
    residual = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    return nodes, 1 - residual.var() / y.var()


@pytest.mark.parametrize("n_inputs, sizes", [
    (1, [3, 2, 6]), (2, [9, 8, 24, 6]), (3, [19, 18, 60, 20]), (4, [14, 26]), (5, [20]), (7, [35]), (8, []),
])
def test_list_sizes(n_inputs, sizes):
    lists = term_lists([leaf(f"x{i}") for i in range(n_inputs)])
    assert [len(nodes) for nodes in lists] == sizes
    for nodes in lists:
        assert len({node.key for node in nodes}) == len(nodes)


def test_monomials_have_the_right_values():
    rng = np.random.default_rng(1)
    data = {name: rng.uniform(1, 2, 20) for name in "abc"}
    evaluator = Evaluator(data)
    values = {tuple(np.round(evaluator.transform_values(n), 9)) for n in term_lists(evaluator.leaf_nodes())[0]}
    a, b, c = data.values()
    expected = [a, b, c, a*a, a*b, a*c, b*b, b*c, c*c, a**3, a*a*b, a*a*c, a*b*b, a*b*c, a*c*c, b**3, b*b*c, b*c*c, c**3]
    assert values == {tuple(np.round(v, 9)) for v in expected}


def test_elimination_finds_terms_that_matter_only_together():
    rng = np.random.default_rng(2)
    matrix = rng.standard_normal((200, 10))
    assert eliminate(matrix, matrix[:, [1, 4, 7]] @ [3.0, -1.0, -2.0] + 5)[1] == [1, 4, 7]
    wide = rng.standard_normal((200, 90))
    assert sorted(eliminate(wide, wide[:, [3, 80]] @ [1.0, 2.0])[1]) == [3, 80]
    assert eliminate(np.ones((20, 3)), np.arange(20.0)) is None
    assert eliminate(matrix, np.ones(200)) is None


def test_power_factor():
    X = np.random.default_rng(3).uniform(1, 5, (2000, 4))
    y = X[:, 0] ** 2 / np.sqrt(X[:, 1]) * (X[:, 2] ** 2 - 9 * X[:, 3])
    assert power_factor(X, y) == {0: 2.0, 1: -0.5}
    assert power_factor(X, X[:, 0] + X[:, 1]) == {}
    assert power_factor(X[:, :1], 3 * X[:, 0] ** 1.5) == {0: 1.5}


@pytest.mark.parametrize("law, n_inputs, n_terms", [
    (lambda x: (x[0] + x[1]) / (1 + x[0] * x[1] / x[2] ** 2), 3, 2),
    (lambda x: (x[0] * x[2] + x[1] * x[3]) / (x[0] + x[1]), 4, 2),
    (lambda x: 20 - x[0] - x[0] * x[1] / (1 + 0.5 * x[0] ** 2), 2, 2),
    (lambda x: 1 / (1 / x[0] + x[1] / x[2]), 3, 1),
    (lambda x: x[0] * np.sqrt(x[1] ** 2 + x[2] ** 2 + x[3] ** 2), 4, 1),
    (lambda x: x[0] ** 2 / np.sqrt(x[3]) * (x[1] ** 2 + x[2] ** 2), 4, 2),
    (lambda x: 0.5 * np.sin(x[0] - x[1]) - np.sin(x[0]), 2, 2),
    (lambda x: x[0] - np.cos(x[1]) / x[0], 2, 2),
    (lambda x: np.sqrt(x[0] * x[1] / x[2]), 3, 1),
])
def test_finds_laws_exactly(law, n_inputs, n_terms):
    X = np.random.default_rng(4).uniform(1, 4, (400, n_inputs))
    nodes, r2 = _found(X, law(X.T))
    assert len(nodes) == n_terms and r2 > 1 - 1e-9


@pytest.mark.parametrize("noise", [0.0, 0.05])
def test_recovers_a_law_whose_terms_matter_only_together(noise):
    X, y = _joint_law(noise=noise)
    model = _fit(X, y, exact_form=True)
    assert model.whole_equation_used_ and model.fdr_controlled_
    weights = dict(zip(model.feature_formulas_, model.coef_ / model.scaler_.scale_))
    assert weights == pytest.approx({"x0": 3.0, "(x0)^2": -1.0, "(x0 * x1)": -2.0})
    assert model.intercept_ == pytest.approx(np.sum(model.coef_ / model.scaler_.scale_ * model.scaler_.mean_))
    assert model.score(X, y) > 0.99
    kept = [row for row in model.selection_report_ if row["kept"]]
    assert len(kept) == 3 and all(row["screened"] for row in kept)
    assert [record["model"] for record in model.equations_] == [False, False, True]
    assert "(x0)^2" in str(model.equation())
    # exact_form refuses parsimony=None, so the note does not suggest it.
    assert "certified terms]" in str(model.equation()) and "parsimony=None" not in str(model.equation())


def test_on_by_default():
    X, y = _joint_law(noise=0.05)
    model = _fit(X, y, max_depth=2)
    assert model.exact_form == "auto" and model.whole_equation_used_
    assert model.equation() == _fit(X, y, max_depth=2, exact_form=True).equation()
    assert model.get_params()["exact_form"] == "auto"


@pytest.mark.parametrize("settings", [
    {"exact_form": False},
    {"selector": "knockoff"},
    {"selector": None},
    {"selection_holdout": None},
    {"parsimony": None},
    {"parsimony_holdout": 0.3},
    {"input_test": True},
    {"max_depth": 1},
    {"unary_ops": ("log", "sqrt")},
    {"binary_ops": ("mul", "add")},
])
def test_the_default_steps_aside(settings):
    # Where exact_form=True raises, or the search was asked for less than the default's operators and depth.
    X, y = _joint_law(noise=0.05)
    model = _fit(X, y, **{"max_depth": 2, **settings})
    off = _fit(X, y, **{"max_depth": 2, **settings, "exact_form": False})
    assert model.whole_equation_used_ is False
    np.testing.assert_array_equal(model.predict(X), off.predict(X))
    assert model.equation() == off.equation()


def test_same_terms_when_there_is_no_list():
    rng = np.random.default_rng(4)
    wide = rng.uniform(1, 2, (300, 8))
    y = wide.sum(axis=1) + 0.1 * rng.standard_normal(300)  # all eight are relevant
    off, on = _fit(wide, y), _fit(wide, y, exact_form=True)
    assert not on.whole_equation_used_ and on.feature_formulas_ == off.feature_formulas_
    # The constants are still rounded, which may raise the squared error by 2% at most.
    assert np.sum((y - on.predict(wide)) ** 2) <= 1.02 * np.sum((y - off.predict(wide)) ** 2)


def test_skipped_on_few_selection_rows():
    X, y = _joint_law(98)
    off, on = _fit(X, y), _fit(X, y, exact_form=True)
    assert not on.whole_equation_used_ and on.feature_formulas_ == off.feature_formulas_
    assert len(on.selection_report_) == len(off.selection_report_)


def test_constant_columns_are_ignored():
    X, y = _joint_law()
    model = _fit(np.column_stack([np.full(len(y), 2.0), X]), y, exact_form=True)
    assert model.whole_equation_used_ and len(model.features_) == 3


def test_keeps_the_search_equation_when_it_is_as_good():
    X = np.random.default_rng(5).uniform(1, 5, (300, 2))
    model = _fit(X, X[:, 0] / X[:, 1], exact_form=True)
    assert not model.whole_equation_used_ and model.feature_formulas_ == ["(x0 / x1)"]


@pytest.mark.parametrize("seed", range(4))
def test_one_law_written_two_ways_is_a_tie(seed):
    """x0*x1/x2 and (x1/x2)*x0 differ in the last digit, which must not choose between them."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(1, 5, (400, 4))
    y = X[:, 0] * X[:, 1] / X[:, 2] + 0.05 * rng.standard_normal(400)
    model = _fit(X, y, beam_width=20, max_depth=2)
    assert len(model.feature_formulas_) == 1
    assert not model.whole_equation_used_
    column = X[:, 0] * X[:, 1] / X[:, 2]
    for matrix in (np.column_stack([column, column * (1 + 1e-15)]), np.column_stack([column * (1 + 1e-15), column])):
        assert not model._prefer_whole(matrix, y, [0], [1], {0, 1}, [])
        assert not model._prefer_whole(matrix, y, [1], [0], {0, 1}, [])


def test_units_leave_out_forbidden_terms():
    pytest.importorskip("pint")
    X, y = _joint_law()
    model = _fit(X, y, exact_form=True, units={"x0": "metre", "x1": "second"})
    assert model.whole_equation_used_ and len(model.features_) == 3


@pytest.mark.parametrize("settings", [
    {"exact_form": "poly"}, {"exact_form": None}, {"exact_form": 1},
    {"exact_form": True, "selector": None}, {"exact_form": True, "selector": "knockoff"},
    {"exact_form": True, "selection_holdout": None}, {"exact_form": True, "parsimony": None},
    {"exact_form": True, "parsimony_holdout": 0.5}, {"exact_form": True, "input_test": True},
])
def test_rejects_unsupported_settings(settings):
    X, y = _joint_law(60)
    with pytest.raises(ValueError, match="exact_form"):
        _fit(X, y, **settings)


def test_round_constants():
    rng = np.random.default_rng(6)
    matrix = rng.uniform(1, 3, (2000, 3))
    noise = 0.05 * rng.standard_normal(2000)
    weights, intercept = round_constants(matrix, matrix @ [2.0, -0.5, 1.2345] + noise)
    assert weights[0] == 2.0 and weights[1] == -0.5 and intercept == 0.0
    assert weights[2] == pytest.approx(1.2345, abs=0.01) and weights[2] not in (1.25, 1.2)
    assert round_constants(matrix, matrix @ [0.0123, 0.0456, 0.0789] + 7.7777) is None
    assert round_constants(matrix[:4], np.arange(4.0)) is None


def test_rounding_keeps_uncertain_coefficients():
    rng = np.random.default_rng(7)
    matrix = rng.standard_normal((60, 1))
    target = 0.37 * matrix[:, 0] + 5.03 + 2 * rng.standard_normal(60)
    assert round_constants(matrix, target) is None
    off, on = _fit(matrix, target), _fit(matrix, target, exact_form=True)
    np.testing.assert_array_equal(on.predict(matrix), off.predict(matrix))


def test_rounded_model_agrees_everywhere():
    X, y = _joint_law(noise=0.05)
    model = _fit(X, y, exact_form=True)
    sympy = pytest.importorskip("sympy")
    expression = model.sympy_equation()
    values = sympy.lambdify(sorted(expression.free_symbols, key=str), expression, "numpy")(*X.T)
    np.testing.assert_allclose(values, model.predict(X), atol=1e-9)
    np.testing.assert_allclose(model.predict(X), 3 * X[:, 0] - X[:, 0] ** 2 - 2 * X[:, 0] * X[:, 1], atol=1e-9)


def test_input_test_covers_both_equations():
    X, y = _joint_law(400, noise=0.2)
    junk = np.random.default_rng(11).permutation(X[:, 1])
    wide = np.column_stack([X, junk])
    model = _fit(wide, y, exact_form=True, input_test="equation")
    assert model.whole_equation_used_
    assert set().union(*(node.columns() for node in model.features_)) == {"x0", "x1"}
    columns = [row["column"] for row in model.input_report_]
    assert columns == sorted(set(columns)) and {"x0", "x1"} <= set(columns)
    assert all(row["null_rejected"] for row in model.input_report_ if row["column"] in ("x0", "x1"))


def test_whole_equation_needs_every_input_confirmed(monkeypatch):
    from beamfeat import _base

    X, y = _joint_law(noise=0.1)
    seen = []

    def fails_to_reject_x1(nodes, *args, n_tests=None, **kwargs):
        columns = sorted(set().union(*(node.columns() for node in nodes)))
        seen.append((columns, n_tests))
        return columns, np.array([0.8 if column == "x1" else 1e-4 for column in columns])

    monkeypatch.setattr(_base, "_equation_input_test", fails_to_reject_x1)
    model = _fit(X, y, exact_form=True, input_test="equation")
    assert not model.whole_equation_used_ and len(seen) == 2
    assert all(n_tests == 4 for _, n_tests in seen)
    report = {row["column"]: row for row in model.input_report_}
    # Both equations read x0: twice the smaller p-value.
    assert report["x0"]["p_value"] == pytest.approx(2e-4) and not report["x1"]["null_rejected"]
    assert all(node.columns() == {"x0"} for node in model.features_)


def test_input_test_alone_is_unchanged_when_no_whole_equation_is_found():
    X = np.random.default_rng(12).uniform(1, 5, (80, 2))
    y = X[:, 0] / X[:, 1]
    off, on = (_fit(X, y, input_test="equation", exact_form=w) for w in (False, True))
    assert not on.whole_equation_used_ and on.feature_formulas_ == off.feature_formulas_
    assert on.input_report_ == off.input_report_


def test_partly_certified_whole_equation_is_not_an_empty_fit(monkeypatch):
    from dataclasses import replace

    from beamfeat import _base

    original = _base._BeamFeatBase._screen_whole

    def one_term_certified(self, *args):
        matrix, nodes, result, order = original(self, *args)
        return matrix, nodes, replace(result, selected=np.array(order[:1])), order

    monkeypatch.setattr(_base._BeamFeatBase, "_screen_whole", one_term_certified)
    X, y = _joint_law(noise=0.1)
    model = _fit(X, y, exact_form=True, on_no_discoveries="raise")
    assert not model.whole_equation_used_ and len(model.features_) == 1 and model.fdr_controlled_


def test_whole_equation_is_used_when_the_search_certified_nothing(monkeypatch):
    from dataclasses import replace

    from beamfeat import _base

    original = _base._BeamFeatBase._screen_whole

    def only_whole_certified(self, *args):
        matrix, nodes, result, order = original(self, *args)
        return matrix, nodes, replace(result, selected=np.array(order)), order

    monkeypatch.setattr(_base._BeamFeatBase, "_screen_whole", only_whole_certified)
    X, y = _joint_law(noise=0.1)
    model = _fit(X, y, exact_form=True)
    assert model.whole_equation_used_ and len(model.features_) == 3


def test_refuses_a_pole_at_the_edge_of_the_rows(monkeypatch):
    # With x0 running up to 9.9999, 1/(x0 - 10) explodes on a row just beyond.
    from beamfeat import _whole_equation

    rng = np.random.default_rng(12)
    X = np.column_stack([np.append(rng.uniform(-10, 9.9, 399), 9.9999), rng.uniform(-10, 10, 400)])
    y = X[:, 0] / (X[:, 0] - 10) + 0.01 * rng.standard_normal(400)
    assert not any("x0 - 10" in node.name for node in _found(X, y)[0])
    monkeypatch.setattr(_whole_equation, "_input_clear_of_pole", lambda values: True)
    assert any("x0 - 10" in node.name for node in _found(X, y)[0])


@pytest.mark.parametrize("settings, allowed", [
    ({"max_inputs": 1}, lambda node: len(node.columns()) <= 1),
    ({"include_originals": False}, lambda node: not node.is_leaf),
    ({"fitted_ops": ()}, lambda node: node.n_constants == 0),
])
def test_keeps_to_the_search_limits(settings, allowed):
    X, y = _joint_law(noise=0.05)
    ratio = (X[:, 0] + X[:, 1]) / (1 + X[:, 0] * X[:, 1])
    for target in (y, ratio):
        model = _fit(X, target, exact_form=True, **settings)
        assert model.features_ and all(allowed(node) for node in model.features_)


def test_runs_on_the_rows_the_search_runs_on(monkeypatch):
    from beamfeat import _base

    seen, find = [], _base.whole_equation
    monkeypatch.setattr(_base, "whole_equation", lambda *args: seen.append(len(args[2])) or find(*args))
    X, y = _joint_law(noise=0.05)
    assert _fit(X, y, exact_form=True, max_search_rows=80).features_
    assert seen == [80]


def test_a_given_ridge_penalty_is_kept():
    rng = np.random.default_rng(13)
    x = rng.uniform(-1, 1, (300, 1))
    y = 2 * x[:, 0] + 0.05 * rng.standard_normal(300)
    shrunk = _fit(x, y, exact_form=True, max_depth=0, alpha=1e6)
    assert shrunk.alpha_ == 1e6 and abs(shrunk.coef_[0]) < 0.01
    assert _fit(x, y, exact_form=True, max_depth=0).coef_ / x.std() == pytest.approx([2.0])


def test_refit_clears_the_flag():
    X, y = _joint_law(noise=0.05)
    model = _fit(X, y, exact_form=True)
    assert model.whole_equation_used_
    assert not model.set_params(exact_form=False).fit(X, y).whole_equation_used_


def test_the_list_and_the_report_say_what_was_screened():
    X, y = _joint_law(noise=0.05)
    model = _fit(X, y, exact_form=True)
    certified = model.selection_result_.n_selected
    assert certified > len(model.equations_) == 3
    text = model.equations()
    assert f"through 3 of the {certified} screened terms" in text and "a whole equation" in text
    assert f"covers the screened set of {certified} terms, not" in text
    given = [row["given"] for row in model.selection_report_]
    assert [len(names) for names in given[-3:]] == [2, 2, 2] and not any(given[:-3])


def test_exact_constants_are_written_plainly():
    pytest.importorskip("sympy")
    X, y = _joint_law(noise=0.05)
    model = _fit(X, y, max_depth=2)
    assert model.whole_equation_used_
    body = model.equation().split("   [")[0]
    assert sorted(body.removeprefix("y = ").replace("- ", "-").replace("+ ", "+").split(" ")) == sorted(
        "-2*(x0 * x1) -(x0)^2 +3*x0".split(" "))
    assert " + 0" not in model.latex(note=False) and "1 x" not in model.latex(note=False)


def test_an_intercept_of_rounding_error_is_zero():
    from beamfeat._rendering import _linear_terms

    rng = np.random.default_rng(15)
    matrix = rng.uniform(1, 9, (300, 3)) * [1, 1e3, 1e-2]
    scaler = StandardScaler().fit(matrix)
    raw = np.array([1.5, 1 / 3, 7.0])
    coefficients, intercept = raw * scaler.scale_, float(np.sum(raw * scaler.mean_))
    terms, offset = _linear_terms(coefficients, intercept, scaler, None)
    assert offset == 0.0 and sorted(value for _, value in terms) == pytest.approx(sorted(raw))
    assert _linear_terms(coefficients, intercept + 1e-9, scaler, None)[1] == pytest.approx(1e-9, rel=1e-3)


def test_a_constant_beyond_float64_is_kept():
    from decimal import Decimal
    from types import SimpleNamespace

    from beamfeat._rendering import _linear_terms

    scaler = SimpleNamespace(scale_=np.array([1.0]), mean_=np.array([1e308]))
    terms, offset = _linear_terms(np.array([10.0]), 0.0, scaler, None)
    assert terms == [(0, 10.0)] and offset == pytest.approx(Decimal("-1e309"))


def test_the_hint_promises_no_count_beside_a_whole_equation():
    # A weak whole equation is screened but not used. parsimony=None leaves it out, so it corrects over
    # fewer nulls and can reject another number of them.
    rng = np.random.default_rng(8)
    X = rng.uniform(1, 4, (400, 5))
    y = np.exp(0.8 * X[:, 0]) * X[:, 1] / X[:, 2] + 3 * np.log(X[:, 3]) + rng.normal(0, 0.05, 400)
    model = _fit(X, y, max_depth=2, beam_width=40)
    whole = [row for row in model.selection_report_ if row["given"]]
    assert whole and not model.whole_equation_used_
    assert "; parsimony=None prints every term it certifies" in model.equation()
    alone = _fit(X, y, max_depth=2, beam_width=40, exact_form=False)
    printed = len(_fit(X, y, max_depth=2, beam_width=40, parsimony=None).features_)
    assert f"parsimony=None prints all {printed}" in alone.equation()


def test_a_penalised_whole_equation_lists_its_own_path():
    X, y = _joint_law(noise=0.1)
    model = _fit(X, y, exact_form=True, node_penalty=1e-4)
    assert model.whole_equation_used_ and len(model.features_) == 3
    screened = model.selection_result_.n_selected
    assert f"[3 of {screened} certified terms; equations() lists 3]" in model.equation()
    assert len(model.equations_) == 3


def test_respects_a_capped_number_of_permutations():
    from beamfeat.selection import PermutationSelector

    X, y = _joint_law(noise=0.05)
    selector = PermutationSelector(n_permutations=250, max_permutations=250, auto_permutations=False, correction="by")
    with pytest.warns(UserWarning, match="permutations"):
        model = BeamFeatRegressor(max_depth=1, beam_width=10, random_state=0, exact_form=True, selector=selector,
                                  on_no_discoveries="empty").fit(X, y)
    np.testing.assert_allclose(model.selection_result_.p_values * 251 % 1, 0, atol=1e-9)


@pytest.mark.parametrize("inputs, target, used", [(1e120, 1.0, False), (1.0, 1e160, True), (1.0, 1e-170, True)])
def test_extreme_numbers_do_not_break_the_fit(inputs, target, used):
    X, y = _joint_law(noise=0.05)
    model = _fit(X * inputs, y * target, exact_form=True)
    assert model.whole_equation_used_ is used
    assert np.isfinite(model.predict(X * inputs)).all()


def test_rounding_errors_far_from_zero():
    rng = np.random.default_rng(3)
    x = 1e9 + rng.uniform(-1, 1, 600)
    centred = x - x.mean()
    y = 2 * centred + 0.03 * rng.standard_normal(600)
    weights, errors, _ = _least_squares(np.column_stack([x, np.ones(600)]), y)
    share = centred / (centred @ centred)
    residual = y - y.mean() - centred * (share @ y)
    assert weights[0] == pytest.approx(share @ y, rel=1e-6)
    assert errors[0] == pytest.approx(np.linalg.norm(share * residual), rel=1e-6)
    assert round_constants(np.column_stack([centred, 2 * centred]), y) is None


@pytest.mark.parametrize("order", [[0, 1, 2], [2, 0, 1], [1, 2, 0]])
def test_rounding_without_noise_leaves_no_rounding_error(order):
    X, y = _joint_law()
    matrix = np.column_stack([X[:, 0], X[:, 0] ** 2, X[:, 0] * X[:, 1]])
    weights, intercept = round_constants(matrix[:, order], y)
    assert weights.tolist() == np.array([3.0, -1.0, -2.0])[order].tolist() and intercept == 0.0


def test_category_codes_are_not_numbers():
    X, y = _joint_law(noise=0.05)
    codes = np.random.default_rng(14).integers(0, 4, len(y)).astype(float)
    wide = np.column_stack([X, codes])
    model = _fit(wide, y + 2 * (codes == 2), exact_form=True, categorical_columns=[2])
    whole = [row["formula"] for row in model.selection_report_ if row.get("given")]
    assert whole and not any("x2" in formula for formula in whole)
    only = _fit(codes[:, None], 1.0 * (codes == 2), exact_form=True, categorical_columns=[0])
    assert not only.whole_equation_used_


def test_a_denominator_is_checked_on_every_row():
    """The scan reads 400 rows; a denominator that crosses zero on another one is not offered."""
    rng = np.random.default_rng(0)
    x = rng.uniform(1, 2, (3000, 2))
    x[:, 1] = x[:, 0] - 0.2 - rng.uniform(0, 0.5, 3000)
    scanned = np.random.default_rng(0).choice(3000, 400, replace=False)
    y = x[:, 0] / (x[:, 0] - x[:, 1])
    leaves = [leaf("x0"), leaf("x1")]
    offered = [str(node) for nodes in fraction_lists(leaves, x, np.ones(3000), y, 0) for node in nodes]
    assert "(x0 / (x0 - x1))" in offered
    x[np.setdiff1d(np.arange(3000), scanned)[0]] = [1.5, 1.6]
    offered = [str(node) for nodes in fraction_lists(leaves, x, np.ones(3000), y, 0) for node in nodes]
    assert not any("(x0 - x1))" in formula for formula in offered)


def test_the_relevant_inputs_are_found_among_junk():
    rng = np.random.default_rng(920)
    x = rng.uniform(-1, 1, (800, 6))
    y = x[:, 1] + x[:, 5] ** 2
    assert sorted(relevant_inputs(x, y)) == [1, 5]
    assert sorted(relevant_inputs(2 * x + 31, 3 * y - 11)) == [1, 5]  # units play no part
    assert sorted(relevant_inputs(x, np.exp(3 * y))) == [1, 5]  # nor does a one-to-one function of the target
    assert sorted(relevant_inputs(x, rng.normal(size=800))) == []  # nothing stands out
    assert sorted(relevant_inputs(x, np.zeros(800))) == []


def test_an_input_that_follows_a_relevant_one_is_dropped():
    found = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        x = rng.uniform(1, 5, (300, 3))
        x[:, 2] = x[:, 0] + 0.8 * rng.standard_normal(300)
        y = x[:, 0] * x[:, 1]
        assert abs(np.corrcoef(x[:, 2], y)[0, 1]) > 0.35
        found.append(sorted(relevant_inputs(x, y)))
    assert found.count([0, 1]) >= 17


def test_an_input_that_oscillates_is_put_back():
    x = np.random.default_rng(4).uniform(-10, 10, (400, 4))
    assert sorted(relevant_inputs(x, -0.6 * x[:, 1] - 4 * np.sin(x[:, 2]))) == [1, 2]


@pytest.mark.parametrize(("rows", "width"), [(50, 3), (120, 40), (300, 2000), (9000, 15)])
def test_the_relevant_inputs_of_tables_of_any_shape(rows, width):
    x = np.random.default_rng(1).uniform(1, 3, (rows, width))
    assert sorted(relevant_inputs(x, x[:, 0] ** 2 * x[:, 2])) == [0, 2]


@pytest.mark.parametrize("rows", [60, 300])
@pytest.mark.parametrize("extra", ["balanced", "levels", "rare", "copy", "negated"])
def test_the_relevant_inputs_beside_columns_of_few_values_and_copies(extra, rows):
    rng = np.random.default_rng(1)
    x = rng.uniform(1, 4, (rows, 2))
    beside = {
        "balanced": np.repeat([0.0, 1.0], rows // 2),
        "levels": rng.integers(0, 3, rows),
        "rare": np.arange(rows) == 7,
        "copy": 3 * x[:, 0],
        "negated": -x[:, 0],
    }[extra]
    table = np.column_stack([x, beside])
    found = relevant_inputs(table, x[:, 0] * x[:, 1])
    assert len(found) == 2 and 1 in found and (extra in ("copy", "negated") or 0 in found)
    if extra == "balanced" and rows == 300:
        assert sorted(relevant_inputs(table, x[:, 0] * x[:, 1] + 3 * beside)) == [0, 1, 2]


def test_ranks_of_ties():
    x = np.array([[3.0, 1.0], [1.0, 1.0], [3.0, 1.0], [2.0, 0.0]])
    np.testing.assert_allclose(_centred_ranks(x), [[0.5, 0.25], [-0.75, 0.25], [0.5, 0.25], [-0.25, -0.75]])


@pytest.mark.parametrize("unexplained", [False, True])
def test_all_inputs_are_tried_only_if_the_relevant_ones_leave_something(monkeypatch, unexplained):
    rng = np.random.default_rng(5)
    x = rng.uniform(0, 3, (400, 4))
    y = 3 * x[:, 0] - x[:, 0] ** 2 - 2 * x[:, 0] * x[:, 1] + 0.05 * rng.standard_normal(400)
    seen, inner = [], step._best_equation

    def record(leaves, *args):
        seen.append([node.column for node in leaves])
        return inner(leaves, *args)

    monkeypatch.setattr(step, "_best_equation", record)
    if unexplained:
        monkeypatch.setattr(step, "relevant_inputs", lambda *args: [0])
    nodes, r2 = _found(x, y)
    assert seen == ([["x0"], ["x0", "x1", "x2", "x3"]] if unexplained else [["x0", "x1"]])
    assert r2 > 0.99
    assert {name for node in nodes for name in node.columns()} == {"x0", "x1"}


def test_named_angles_get_the_only_sines():
    leaves = [leaf(f"x{i}") for i in range(4)]

    def turned(nodes):
        inside = set()
        for node in nodes:
            for part in node.subnodes():
                if part.op in ("sin", "cos"):
                    inside |= part.columns()
        return inside

    every = [node for nodes in term_lists(leaves[:3]) for node in nodes]
    named = [node for nodes in term_lists(leaves[:3], ["x1"]) for node in nodes]
    assert turned(every) == {"x0", "x1", "x2"}
    assert turned(named) == {"x1"}
    assert not turned(node for nodes in term_lists(leaves[:3], ["x9"]) for node in nodes)  # none of these is an angle
    assert not turned(node for nodes in term_lists(leaves) for node in nodes)
    assert turned(node for nodes in term_lists(leaves, ["x3"]) for node in nodes) == {"x3"}


def test_angle_columns_reach_the_whole_equation():
    rng = np.random.default_rng(6)
    X = np.column_stack([rng.uniform(1, 5, 500), rng.uniform(0.1, 1.5, 500), rng.uniform(1, 5, 500), rng.uniform(1, 5, 500)])
    y = X[:, 2] * np.sin(X[:, 1]) + X[:, 3] * np.cos(X[:, 1]) - X[:, 0]
    model = _fit(X, y, angle_columns=[1], exact_form=True)
    assert model.whole_equation_used_
    turned = {part.children[0].name for node in model.features_ for part in node.subnodes() if part.op in ("sin", "cos")}
    assert turned == {"x1"}
    assert model.score(X, y) > 1 - 1e-9
    # Naming another column as the angle takes the sines of x1 away.
    wrong = _fit(X, y, angle_columns=[0], exact_form=True)
    assert not any("sin(x1)" in node.name or "cos(x1)" in node.name for node in wrong.features_)


def test_a_law_beside_junk_columns_is_printed_exactly():
    """The lists for six inputs have no cubes; those for one do."""
    rng = np.random.default_rng(3)
    X = rng.uniform(0, 3, (1000, 6))
    y = 2 * X[:, 2] ** 3 - 9 * X[:, 2] ** 2 + 12 * X[:, 2] + 0.5 * rng.standard_normal(1000)
    model = BeamFeatRegressor(random_state=0).fit(X, y)
    assert model.whole_equation_used_
    assert {c for node in model.features_ for c in node.columns()} == {"x2"}
    assert sorted(np.round(model.coef_ / model.scaler_.scale_, 9)) == [-9, 2, 12]


def test_the_relevant_inputs_equation_must_have_full_rank():
    x = np.random.default_rng(813).uniform(0, 3, 250)
    part, inverse = x / (x + 0.5), 1 / (x + 0.5)  # part + inverse/2 is 1, the intercept
    assert not _full_rank([part, inverse])
    assert not _full_rank([x, np.ones(250)])
    assert not _full_rank([x, None])
    assert not _full_rank([])
    assert _full_rank([inverse, x**2])
    assert _full_rank([inverse * 1e-180, x**2 * 1e182])


def test_a_denominators_constant_has_at_most_six_digits():
    rng = np.random.default_rng(4)
    x = rng.uniform(1, 5, (600, 2))
    y = x[:, 1] / (x[:, 0] + 0.7364518) + 1e-7 * rng.standard_normal(600)
    lists = fraction_lists([leaf("x0"), leaf("x1")], x, np.ones(600), y, 0)
    printed = " ".join(str(node) for nodes in lists for node in nodes)
    constants = {float(text) for text in re.findall(r"[+-] (\d[\d.e-]*)\)", printed)}
    assert min(abs(value - 0.7364518) for value in constants) < 1e-5
    assert all(value == float(f"{value:.6g}") for value in constants)


def test_a_square_plus_a_constant_is_measured_on_the_input():
    rng = np.random.default_rng(6)

    def offered(x, y):
        lists = fraction_lists([leaf("x0"), leaf("x1")], x, np.ones(len(x)), y, 0)
        return {str(node) for nodes in lists for node in nodes}

    def law(x):
        return 10 - 2 * x[:, 0] * x[:, 1] / (x[:, 0] ** 2 + 2)

    # 2 is under 1% of the range of x0^2, but the sum is never below 2.
    x = rng.uniform(0, 20, (400, 2))
    assert "1/((x0)^2 + 2)" in offered(x, law(x))
    # Few rows near the least x0: two gaps between the squares are more than their distance from 0.
    x[:, 0] = np.concatenate([np.linspace(3.5, 10.5, 10), rng.uniform(10.5, 16, 390)])
    assert not _input_clear_of_pole(x[:, 0] ** 2 + 2)
    assert "1/((x0)^2 + 2)" in offered(x, law(x))
    # One gap nearer 0, a sum with a small constant would be a fraction of its least value.
    x[:, 0] = np.concatenate([np.linspace(1, 10, 10), rng.uniform(10, 16, 390)])
    assert not any("(x0)^2 + 0.0" in formula for formula in offered(x, x[:, 1] / (x[:, 0] ** 2 + 0.01)))


@pytest.mark.parametrize("build, expected", [
    (lambda a, b, c: combine("div", combine("mul", a, c), _sum(combine("mul", a, c), combine("mul", b, c))), "x0/(x0 + x1)"),
    (lambda a, b, c: combine("div", combine("mul", a, b), _sum(transform("square", a), combine("mul", a, b))), "x1/(x0 + x1)"),
    (lambda a, b, c: combine("div", combine("mul", a, b), _sum(a, combine("mul", a, b))), "x1/(x1 + 1)"),
    (lambda a, b, c: combine("div", c, combine("sub", c, combine("mul", a, c))), "1/(x0 - 1)"),
    (lambda a, b, c: combine("div", combine("mul", a, c), a), "x2"),
    (lambda a, b, c: transform("reciprocal", combine("mul", b, combine("div", a, b))), "1/x0"),
    # Nothing to cancel: the numerator, or one side of the sum, lacks the input.
    (lambda a, b, c: combine("div", b, _sum(combine("mul", a, c), combine("mul", b, c))), "x1/(x0*x2 + x1*x2)"),
    (lambda a, b, c: combine("div", a, _sum(a, b)), "x0/(x0 + x1)"),
    (lambda a, b, c: combine("div", a, transform("square", combine("sub", a, b))), "x0/(x0 - x1)**2"),
])
def test_inputs_that_cancel_out_are_cancelled(build, expected):
    a, b, c = leaf("x0"), leaf("x1"), leaf("x2")
    node = build(a, b, c)
    short = _cancelled(node)
    assert str(short.to_sympy()) == expected
    X = np.random.default_rng(0).uniform(1.5, 4, (50, 3))
    evaluator = Evaluator({f"x{i}": X[:, i] for i in range(3)})
    old, new = evaluator.transform_values(node), evaluator.transform_values(short)
    np.testing.assert_allclose(new * np.sign(new[0] * old[0]), old, rtol=1e-12)


@pytest.mark.parametrize("noise", [0.0, 0.01])
@pytest.mark.parametrize("law", [lambda a, b: a * b / (a + b), lambda a, b: a * b / (b - a)], ids=["parallel", "lens"])
def test_an_input_that_cancels_out_is_not_printed(law, noise):
    exact = 0
    for seed in range(6):
        rng = np.random.default_rng(seed)
        X = np.column_stack([rng.uniform(1, 3, 400), rng.uniform(4, 9, 400), rng.uniform(1, 10, 400)])
        y = law(X[:, 0], X[:, 1])
        nodes, _ = _found(X, y + noise * y.std() * rng.standard_normal(400))
        if len(nodes) == 1:
            exact += 1
            assert str(nodes[0].to_sympy()) in {"x0*x1/(x0 + x1)", "x0*x1/(-x0 + x1)", "x0*x1/(x0 - x1)"}
    assert exact >= 2


def test_a_denominator_without_a_constant_is_written_without_one():
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.uniform(0.5, 3, 300), rng.uniform(-2, 2, 300)])
    nodes, r2 = _found(X, X[:, 1] / X[:, 0] + 0.5 * X[:, 1])
    assert r2 > 1 - 1e-12
    assert {str(node.to_sympy()) for node in nodes} == {"x1", "x1/x0"}
    assert not any(node.n_constants for node in nodes)


def test_a_whole_equation_used_in_part_is_reported(monkeypatch):
    from dataclasses import replace

    from beamfeat import _base

    original = _base._BeamFeatBase._screen_whole

    def one_term_certified(self, *args):
        matrix, nodes, result, order = original(self, *args)
        return matrix, nodes, replace(result, selected=np.array(order[:1])), order

    monkeypatch.setattr(_base._BeamFeatBase, "_screen_whole", one_term_certified)
    model = _fit(*_joint_law(noise=0.1), exact_form=True)
    assert model.fit_report().whole_equation == "used in part, the null of 2 of its 3 terms was not rejected"


def test_the_node_penalty_counts_against_a_whole_equation():
    rng = np.random.default_rng(0)
    X = rng.uniform(1, 3, (500, 3))
    y = X[:, 0] * X[:, 1] / (X[:, 1] + X[:, 2]) + 0.05 * rng.normal(size=500)
    for penalty in (0.01, 0.05):
        on, off = (_fit(X, y, node_penalty=penalty, exact_form=setting, max_depth=2) for setting in ("auto", False))
        assert on.equation_nodes_ <= off.equation_nodes_


def test_an_equation_survives_a_column_too_large_to_multiply(monkeypatch):
    """The inputs left out are tried as well, and their numbers overflow."""
    rng = np.random.default_rng(0)
    X = rng.uniform(1, 3, (400, 3))
    y = X[:, 0] * X[:, 1]
    monkeypatch.setattr(step, "relevant_inputs", lambda *args: [0, 1])
    monkeypatch.setattr(step, "_reads_too_few", lambda *args: True)
    original = step._best_equation

    def overflows_on_all(few, *args):
        if len(few) == 3:
            raise FloatingPointError("overflow")
        return original(few, *args)

    monkeypatch.setattr(step, "_best_equation", overflows_on_all)
    nodes, r2 = _found(X, y)
    assert [node.name for node in nodes] == ["(x0 * x1)"] and r2 > 0.9999


def test_the_relevant_inputs_of_rows_all_alike():
    X = np.random.default_rng(0).uniform(1, 3, (12001, 3))
    X[:: -(-12001 // step._SCREEN_ROWS)] = 2.0
    assert step.relevant_inputs(X, X[:, 0] + np.arange(12001)) == []


@pytest.mark.parametrize("scale", [1e-170, 1e160])
def test_targets_whose_squares_leave_float64_are_not_rounded(scale):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 1))
    with np.errstate(over="ignore", invalid="ignore"):
        assert round_constants(x, scale * (2 * x[:, 0] + 0.1 * rng.normal(size=300))) is None


def test_a_selector_for_classes_leaves_exact_form_out():
    from beamfeat.selection import PermutationSelector

    X, y = _joint_law(noise=0.1)
    selector = PermutationSelector(problem_type="classification")
    with pytest.raises(ValueError, match="exact_form requires the permutation selector"):
        BeamFeatRegressor(selector=selector, exact_form=True).fit(X, y)


def test_the_lists_keep_to_the_searchs_settings():
    """Without fitted constants the other denominators are still tried, and a bare factor still multiplies."""
    rng = np.random.default_rng(0)
    X = rng.uniform(1, 4, (600, 5))
    y = X[:, 0] * (X[:, 1] * X[:, 2] - X[:, 3] ** 2 + X[:, 1])
    model = _fit(X, y + 0.01 * y.std() * rng.normal(size=600), include_originals=False, max_depth=2)
    assert model.whole_equation_used_ and not any(node.is_leaf for node in model.features_)
    scan = step._DenominatorScan(X[:, :2], np.ones(600), X[:, 0] / X[:, 1])
    found = step._denominators(scan, constants=False)
    assert found[0][2:] == (None, 0.0) and all(value == 0.0 for _, _, second, value in found if second is None)
