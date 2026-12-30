"""Tests for screen_equation: another tool's equation tested term by term on held-out rows."""

from __future__ import annotations

import sys

import numpy as np
import pytest

sympy = pytest.importorskip("sympy")

from beamfeat import EquationScreen, screen_equation  # noqa: E402


@pytest.fixture
def rows():
    """250 held-out rows of y = 1.5 x0 + 0.8 x1^2 + noise, inputs positive as physical quantities often are;
    x2 and x3 are unrelated to y."""
    rng = np.random.default_rng(20261025)
    X = rng.uniform(1, 3, (250, 4))
    y = 1.5 * X[:, 0] + 0.8 * X[:, 1] ** 2 + 0.5 * rng.normal(size=250)
    return X, y


def _at(found, text):
    """The index of the term printed as ``text`` (sympy orders the terms its own way)."""
    return [str(t) for t in found.terms].index(text)


def test_true_terms_are_kept_and_a_false_one_removed(rows):
    X, y = rows
    found = screen_equation("1.5*x0 + 0.8*x1**2 + 0.02*x2 + 0.3", X, y)
    assert isinstance(found, EquationScreen)
    assert sorted(str(t) for t in found.terms) == ["0.02*x2", "0.8*x1**2", "1.5*x0"]  # the constant is not a term
    assert sorted(str(t) for t in found.kept_terms) == ["0.8*x1**2", "1.5*x0"]
    assert found.removed == (_at(found, "0.02*x2"),) and found.untestable == ()
    assert found.p_values[_at(found, "1.5*x0")] < 0.01 and found.p_values[_at(found, "0.02*x2")] > 0.05
    assert found.marginal == found.kept and found.input_pairs == ()


def test_the_input_test_removes_a_rider_the_marginal_test_keeps(rows):
    X, y = rows
    equation = "1.5*x0 + 0.8*x1**2 + 0.05*x0*x3"
    marginal = screen_equation(equation, X, y)
    rider = _at(marginal, "0.05*x0*x3")
    assert rider in marginal.kept  # x3 is positive, so x0*x3 rides on x0 and is correlated with y
    found = screen_equation(equation, X, y, input_test=True)
    assert found.input_pairs == ((rider, "x0"), (rider, "x3"))
    assert [found.input_pairs[k] for k in found.input_rejected] == [(rider, "x0")]
    assert rider not in found.kept and len(found.kept) == 2 and found.marginal == marginal.kept


def test_under_the_null_a_term_is_rarely_kept():
    rng = np.random.default_rng(7)
    kept = 0
    for _ in range(40):
        X = rng.normal(size=(120, 3))
        y = rng.normal(size=120)
        kept += bool(screen_equation("x0 + x1*x2 + sin(x2)", X, y, input_test=True).kept)
    assert kept <= 10  # every null is true, so a kept term is a false discovery; at q = 0.1 about 4 of 40 expected


def test_a_term_undefined_or_constant_on_the_rows_is_untestable_and_never_kept(rows):
    X, y = rows
    found = screen_equation("1.5*x0 + log(x1 - 2) + x2/x2 + zoo*x3", X, y, input_test=True)
    assert sorted(str(t) for t in found.terms) == ["1.5*x0", "log(x1 - 2)", "zoo*x3"]  # x2/x2 is the constant 1
    undefined = (_at(found, "log(x1 - 2)"), _at(found, "zoo*x3"))  # log of a negative on half the rows; zoo
    assert found.untestable == tuple(sorted(undefined)) and found.kept == (_at(found, "1.5*x0"),)
    assert np.isnan(found.p_values[list(undefined)]).all()


def test_column_names_from_a_dataframe_or_feature_names(rows):
    pd = pytest.importorskip("pandas")
    X, y = rows
    frame = pd.DataFrame(X, columns=["E", "I", "temp", "beta"])
    from_frame = screen_equation("1.5*E + 0.8*I**2 + 0.02*temp", frame, y)
    from_names = screen_equation("1.5*E + 0.8*I**2 + 0.02*temp", X, y, feature_names=["E", "I", "temp", "beta"])
    plain = screen_equation("1.5*x0 + 0.8*x1**2 + 0.02*x2", X, y)
    # E and I are columns here, not Euler's number and the imaginary unit
    assert len(plain.kept) == 2 and from_frame.kept == from_names.kept == plain.kept
    assert np.array_equal(from_frame.p_values, plain.p_values)
    x0 = sympy.Symbol("x0")
    given = screen_equation(1.5 * x0 + sympy.Symbol("x2"), X, y)  # a sympy expression as well
    assert given.kept == (_at(given, "1.5*x0"),)


def test_a_list_of_terms_keeps_each_term_whole(rows):
    X, y = rows
    as_sum = screen_equation("1.5*x0 + 0.4*(x1**2 + x2)", X, y)
    as_list = screen_equation(["1.5*x0", "0.4*(x1**2 + x2)", "7"], X, y)
    assert sorted(str(t) for t in as_sum.terms) == ["0.4*x1**2", "0.4*x2", "1.5*x0"]  # sympy splits the sum
    assert [str(t) for t in as_list.terms] == ["1.5*x0", "0.4*x1**2 + 0.4*x2"]  # one term, kept whole; 7 is a constant
    assert as_list.kept == (0, 1)


def test_terms_that_cancel_need_the_conditional_test():
    """In 3x - x^2 - 2xy, x and x^2 are each nearly uncorrelated with the target."""
    rng = np.random.default_rng(5)
    X = np.column_stack([rng.uniform(0, 2, 200), rng.uniform(0, 1, 200), rng.uniform(0, 2, 200)])
    y = 3 * X[:, 0] - X[:, 0] ** 2 - 2 * X[:, 0] * X[:, 1] + rng.normal(scale=0.2, size=200)
    equation = "3*x0 - x0**2 - 2*x0*x1 + 0.1*x2"
    marginal, conditional = (screen_equation(equation, X, y, test=test) for test in ("marginal", "conditional"))
    assert len(marginal.kept) < 3
    assert {str(t) for t in conditional.kept_terms} == {"3*x0", "-x0**2", "-2*x0*x1"}
    assert conditional.test == "conditional"
    assert conditional.summary().startswith("screen_equation: 3 of 4 terms kept (conditional BY at q = 0.1, 200 rows)")


def test_a_term_that_repeats_the_others_is_not_kept(rows):
    X, y = rows
    found = screen_equation(["x0", "x1", "x0 + x1"], X, y, test="conditional")
    assert found.untestable == (0, 1, 2) and np.isnan(found.p_values).all()
    assert found.kept == ()


def test_the_conditional_screen_under_the_null():
    rng = np.random.default_rng(11)
    kept = 0
    for seed in range(40):
        X = rng.uniform(1, 3, (100, 3))
        found = screen_equation("x0 + x1**2 + x0*x2", X, rng.normal(size=100), test="conditional", random_state=seed)
        kept += bool(found.kept)
    assert kept <= 10


def test_the_same_seed_gives_the_same_screen(rows):
    X, y = rows
    a = screen_equation("1.5*x0 + 0.05*x0*x3 + x2", X, y, input_test=True, random_state=3)
    b = screen_equation("1.5*x0 + 0.05*x0*x3 + x2", X, y, input_test=True, random_state=3)
    assert a.kept == b.kept and np.array_equal(a.p_values, b.p_values)
    assert np.array_equal(a.input_p_values, b.input_p_values)


def test_bh_keeps_at_least_what_by_keeps(rows):
    X, y = rows
    equation = "1.5*x0 + 0.8*x1**2 + 0.05*x2 + 0.05*x3"
    by, bh = screen_equation(equation, X, y), screen_equation(equation, X, y, correction="bh")
    assert set(by.kept) <= set(bh.kept)


def test_an_equation_without_variables_has_nothing_to_screen(rows):
    X, y = rows
    found = screen_equation("2.5", X, y, input_test=True)
    assert found.terms == () and found.kept == () and found.input_pairs == ()


def test_the_summary_names_each_terms_outcome(rows):
    X, y = rows
    text = screen_equation("1.5*x0 + 0.05*x0*x3 + log(x1 - 2)", X, y, input_test=True).summary()
    assert text.splitlines()[0] == "screen_equation: 1 of 3 terms kept (marginal BY at q = 0.1, input test, 250 rows)"
    assert "[kept] 1.5*x0: p = " in text and "null rejected" in text
    assert "inputs: x0 rejected, x3 not rejected" in text and "[removed] log(x1 - 2): untestable" in text


@pytest.mark.parametrize(("kwargs", "message"), [
    (dict(equation="x9"), "x9, which is not among the columns"),
    (dict(q=1.0), "q must be in"),
    (dict(correction="holm"), "correction must be"),
    (dict(test="joint"), "test must be"),
    (dict(y=np.full(250, np.nan)), "y must be finite"),
    (dict(y=np.zeros(10)), "y must be finite"),
    (dict(feature_names=["a", "b", "c d", "e"]), "Python identifiers"),
    (dict(feature_names=["a", "a", "b", "c"]), "distinct"),
    (dict(feature_names=["a", "b"]), "one column per name"),
])
def test_invalid_arguments(rows, kwargs, message):
    X, y = rows
    arguments = dict(equation="x0", X=X, y=y) | kwargs
    with pytest.raises(ValueError, match=message):
        screen_equation(arguments.pop("equation"), arguments.pop("X"), arguments.pop("y"), **arguments)


def test_without_sympy_the_error_names_the_extra(rows, monkeypatch):
    monkeypatch.setitem(sys.modules, "sympy", None)
    with pytest.raises(ImportError, match=r"beamfeat\[display\]"):
        screen_equation("x0", *rows)


def test_the_conditional_screen_needs_every_term():
    """Without a term that is undefined on one row, the others would be tested given another equation."""
    rng = np.random.default_rng(4)
    X = rng.uniform(1, 3, (300, 2))
    X[:, 0] = np.log(X[:, 1]) + 0.3 * rng.normal(size=300)
    y = np.log(X[:, 1]) + 0.3 * rng.normal(size=300)
    whole = screen_equation("x0 + log(x1)", X, y, test="conditional")
    assert whole.p_values[0] > 0.1 > whole.p_values[1] and not whole.undefined
    X[7, 1] = -1.0
    found = screen_equation("x0 + log(x1)", X, y, test="conditional", input_test=True)
    assert np.isnan(found.p_values).all() and found.kept == () and found.untestable == (0, 1)
    assert [str(found.terms[i]) for i in found.undefined] == ["log(x1)"]
    assert "no term was tested: log(x1) is undefined on some rows" in found.summary()
    # Each marginal null is about one term, so the others are still tested.
    marginal = screen_equation("x0 + log(x1)", X, y)
    assert marginal.untestable == marginal.undefined == (1,) and np.isfinite(marginal.p_values[0])


def test_the_conditional_screen_leaves_a_constant_term_out():
    rng = np.random.default_rng(5)
    X = np.column_stack([rng.uniform(1, 3, (200, 2)), np.full(200, 2.0)])
    y = X[:, 0] + 0.1 * rng.normal(size=200)
    found = screen_equation("x0 + x1 + x2", X, y, test="conditional")
    alone = screen_equation("x0 + x1", X, y, test="conditional")
    assert found.untestable == (2,) and found.undefined == ()
    np.testing.assert_array_equal(found.p_values[:2], alone.p_values)


class TestNames:
    def test_two_spellings_of_one_letter_are_refused(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(50, 2))
        with pytest.raises(ValueError, match="distinct as Python reads them"):
            screen_equation("\u03bc", X, X[:, 0], feature_names=["\u00b5", "\u03bc"])

    @pytest.mark.parametrize("symbolic", [False, True])
    def test_a_name_python_respells_finds_its_column(self, symbolic):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(200, 2))
        name = "\u00b5"  # the micro sign, which Python reads as the letter mu
        equation = sympy.Symbol(name) if symbolic else name
        found = screen_equation(equation, X, X[:, 1] + 0.1 * X[:, 0], feature_names=["x", name])
        assert found.kept == (0,)

    def test_a_column_named_like_a_function(self):
        rng = np.random.default_rng(0)
        X = rng.uniform(1, 3, (200, 2))
        y = np.log(X[:, 1])
        assert screen_equation(sympy.log(sympy.Symbol("log")), X, y, feature_names=["x", "log"]).kept == (0,)
        with pytest.raises(ValueError, match="also the name of a column"):
            screen_equation("log(log)", X, y, feature_names=["x", "log"])

    def test_a_keyword_is_not_a_name(self):
        with pytest.raises(ValueError, match="Python identifiers"):
            screen_equation("x", np.ones((5, 2)), np.ones(5), feature_names=["x", "lambda"])


@pytest.mark.parametrize("scale", [1e154, 1e-170])
def test_the_input_test_does_not_depend_on_units(scale):
    rng = np.random.default_rng(0)
    x, u = rng.standard_normal(300), rng.uniform(0.1, 2.0, 300)
    y = x + 0.4 * rng.standard_normal(300)
    plain, scaled = (screen_equation("x0*x1", np.column_stack([a * x, u]), a * y, input_test=True) for a in (1.0, scale))
    np.testing.assert_array_equal(plain.input_p_values, scaled.input_p_values)
    assert "not of the kept list" in plain.summary()


@pytest.mark.parametrize("terms, untestable", [
    (["x0", "2*x0"], (0, 1)),
    (["x0", "x2"], (1,)),
    (["x0", "sin(x1)**2 + cos(x1)**2"], (1,)),
])
def test_terms_the_conditional_test_cannot_test_are_listed(terms, untestable):
    """A copy of another term, a term that rests on one row, and a term constant but for rounding."""
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.normal(size=(300, 2)), np.arange(300) == 0])
    found = screen_equation(terms, X, X[:, 0] + rng.normal(size=300), test="conditional")
    assert found.untestable == untestable
    assert np.flatnonzero(np.isnan(found.p_values)).tolist() == list(untestable)
    assert found.summary().count("untestable") == len(untestable)


def test_no_rows_are_refused():
    with pytest.raises(ValueError, match="X has no rows"):
        screen_equation("x0", np.empty((0, 1)), np.empty(0))
