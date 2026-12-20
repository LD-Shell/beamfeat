"""Numerical limits after the expression evaluator has returned finite features."""

import pickle
import warnings

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from beamfeat import BeamFeatClassifier, BeamFeatRegressor, combine, leaf, transform
from beamfeat._prediction import _regression_output
from beamfeat.estimators import ExtrapolationWarning


class Fixed(BeamFeatRegressor):
    def _search(self, *args):
        return [self.feature]


def exponential(span, weight):
    x = np.linspace(0, span, 100)[:, None]
    reg = Fixed(selector=None, alpha=0)
    reg.feature = transform("exp", leaf("x0"))
    return reg.fit(x, weight * np.exp(x[:, 0]))


def test_standardization_overflow_has_a_representable_prediction():
    reg = exponential(0.01, 1.0)
    assert reg.scaler_.scale_[0] < 0.01
    batch = np.array([[0.002], [709.0], [0.006]])
    saved = pickle.loads(pickle.dumps(reg))
    with np.errstate(over="raise", invalid="raise"), pytest.warns(ExtrapolationWarning):
        together = reg.predict(batch)
        single = saved.predict(batch[1:2])
    assert np.isfinite(together).all()
    np.testing.assert_allclose(together, np.exp(batch[:, 0]), rtol=2e-12)
    assert single[0] == together[1]
    np.testing.assert_array_equal(together[[0, 2]], reg.predict(batch[[0, 2]]))


def test_overflow_before_and_after_the_linear_sum_is_row_local():
    reg = exponential(1.0, 1000.0)
    # 709 gives a finite feature but an unrepresentable weighted prediction.
    # 720 fails during expression evaluation. 35 is very large and valid.
    batch = np.array([[0.2], [709.0], [720.0], [35.0], [0.6]])
    with np.errstate(over="raise", invalid="raise"), warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        pred = reg.predict(batch)
    assert not any(issubclass(w.category, RuntimeWarning) for w in seen)
    assert any("float64" in str(w.message) and "1 of 5" in str(w.message) for w in seen)
    assert any("could not evaluate" in str(w.message) for w in seen)
    np.testing.assert_array_equal(np.isnan(pred), [False, True, True, False, False])
    np.testing.assert_array_equal(pred[[0, 4]], reg.predict(batch[[0, 4]]))
    assert pred[3] == pytest.approx(1000 * np.exp(35))
    with pytest.warns(UserWarning), pytest.raises(ValueError):
        reg.score(batch, np.ones(len(batch)))


def test_opposing_products_cancel_without_overflow():
    scaler = StandardScaler().fit([[-1, -1], [1, 1]])
    model = Ridge()
    model.coef_, model.intercept_ = np.array([4.0, -4.0]), 9.0
    big = 1e308
    matrix = np.array([[big, big], [2, 3], [-big, 0]])
    with np.errstate(all="raise"):
        pred = _regression_output(matrix, scaler, model)
    np.testing.assert_array_equal(pred, [9.0, 5.0, np.nan])


def test_exact_retry_shares_only_identical_rows_and_never_other_batches():
    from fractions import Fraction

    scaler = StandardScaler().fit([[0, 2, 1], [0.002, 4, 1]])
    model = Ridge()
    model.coef_, model.intercept_ = np.array([0.0003, -0.17, 0]), 7.0
    x = np.linspace(1e307, 1.5e308, 190)
    matrix = np.column_stack([x, x / 3, x])
    matrix = np.vstack([matrix, matrix, matrix[-1]])
    expected = [
        float(
            Fraction(float(model.intercept_))
            + sum(
                (Fraction(float(v)) - Fraction(float(m))) * Fraction(float(w)) / Fraction(float(s))
                for v, m, s, w in zip(row, scaler.mean_, scaler.scale_, model.coef_, strict=True)
            )
        )
        for row in matrix
    ]
    np.testing.assert_array_equal(_regression_output(matrix, scaler, model), expected)
    model.coef_ *= -1
    np.testing.assert_array_equal(_regression_output(matrix, scaler, model), -np.asarray(expected))


def test_large_finite_exponential_of_ratio_keeps_the_equation():
    x = np.linspace(0.5, 2.0, 90)
    X = np.column_stack((x, 1.0 + 0.1 * x))
    reg = Fixed(selector=None, alpha=0)
    reg.feature = transform("exp_scaled", combine("div", leaf("x0"), leaf("x1")), 1 / 3)
    reg.fit(X, np.exp(x / (3 * X[:, 1])))
    with pytest.warns(ExtrapolationWarning):
        pred = reg.predict([[1.8, 0.016]])
    assert pred[0] == pytest.approx(np.exp(37.5))


def test_ordinary_predictions_still_use_the_original_affine_calculation():
    reg = exponential(2.0, 4.5)
    batch = np.linspace(0.0, 2.0, 25)[:, None]
    expected = reg.model_.predict(reg.scaler_.transform(reg._apply(batch)))
    np.testing.assert_array_equal(reg.predict(batch), expected)


def test_many_feature_overflow_retry_matches_exact_fraction_arithmetic():
    from fractions import Fraction

    rng = np.random.default_rng(123)
    p = 50
    X = rng.uniform(0.0, 1e-3, (80, p))
    scaler = StandardScaler().fit(X)
    model = Ridge(alpha=1.0).fit(scaler.transform(X), rng.normal(size=80))
    matrix = rng.uniform(1e305, 2e305, (40, p))
    expected = []
    for row in matrix:
        total = Fraction(float(model.intercept_))
        for v, m, s, w in zip(row, scaler.mean_, scaler.scale_, model.coef_, strict=True):
            total += (Fraction(float(v)) - Fraction(float(m))) * Fraction(float(w)) / Fraction(float(s))
        try:
            expected.append(float(total))
        except OverflowError:
            expected.append(np.nan)
    np.testing.assert_array_equal(_regression_output(matrix, scaler, model), expected)


class FixedClassifier(BeamFeatClassifier):
    def _search(self, *args):
        return [self.feature]


@pytest.mark.parametrize("n_classes", [2, 3])
def test_classifier_isolates_standardization_overflow_per_row(n_classes):
    x = np.linspace(0.0, 0.01, 90)[:, None]
    y = np.digitize(x[:, 0], np.linspace(0.0, 0.01, n_classes + 1)[1:-1])
    clf = FixedClassifier(selector=None)
    clf.feature = transform("exp", leaf("x0"))
    clf.fit(x, y)
    batch = np.array([[0.001], [709.0], [0.009]])
    clean_pred = clf.predict(batch[[0, 2]])
    clean_proba = clf.predict_proba(batch[[0, 2]])
    clean_dec = clf.decision_function(batch[[0, 2]])
    with np.errstate(over="raise", invalid="raise"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pred = clf.predict(batch)
        proba = clf.predict_proba(batch)
        dec = clf.decision_function(batch)
    np.testing.assert_array_equal(pred[[0, 2]], clean_pred)
    np.testing.assert_array_equal(proba[[0, 2]], clean_proba)
    np.testing.assert_array_equal(dec[[0, 2]], clean_dec)
    assert pred[1] == n_classes - 1
    expected_prob = np.zeros(n_classes)
    expected_prob[-1] = 1.0
    np.testing.assert_allclose(proba[1], expected_prob)
    assert np.all(np.isnan(dec[1]))


def test_equation_and_sympy_export_stay_finite_when_raw_coefficient_overflows():
    sp = pytest.importorskip("sympy")
    x = np.linspace(1.0, 1.0 + 1e-12, 50)[:, None]
    y = np.linspace(0.0, 1e300, 50)
    reg = Fixed(selector=None, alpha=0.0)
    reg.feature = leaf("x0")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reg.fit(x, y)
    eq = reg.equation()
    tex = reg.latex()
    sym = reg.sympy_equation()
    assert "inf" not in eq and "nan" not in eq
    assert "inf" not in tex and "nan" not in tex
    assert not sym.has(sp.oo, -sp.oo, sp.nan)
