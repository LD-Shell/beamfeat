"""The fit report: what the fit recorded, and what new rows say about it."""
import json

import numpy as np
import pytest
from sklearn.base import clone

from beamfeat import BeamFeatClassifier, BeamFeatRegressor, FitReport
from beamfeat.report import _intervals, condition_number


@pytest.fixture(scope="module")
def cancelling():
    rng = np.random.default_rng(0)
    X = rng.uniform(1, 3, (900, 5))
    y = 3 * X[:, 0] - X[:, 0] ** 2 - 2 * X[:, 0] * X[:, 1] + 0.1 * rng.standard_normal(900)
    return X, y, BeamFeatRegressor(random_state=0).fit(X[:600], y[:600])


@pytest.fixture(scope="module")
def riders():
    """A noisy product among eleven unused inputs: the printed equation carries riders."""
    rng = np.random.default_rng(3)
    X = rng.uniform(1, 6, (900, 12))
    y = X[:, 0] * X[:, 1] * (1 + 0.25 * rng.standard_normal(900))
    return X, y, BeamFeatRegressor(random_state=0, exact_form=False).fit(X[:500], y[:500])


def test_without_new_rows_it_collects_what_the_fit_recorded(cancelling):
    _, _, model = cancelling
    report = model.fit_report()
    assert isinstance(report, FitReport)
    assert report.new_rows is None
    assert [term.formula for term in report.terms] == model.formulas()
    assert report.equation == model.equation(note=False)
    assert report.nodes == model.equation_nodes_
    assert report.inputs == ("x0", "x1") and report.n_inputs == 5
    assert report.whole_equation == "used"
    assert {term.test for term in report.terms} == {"conditional"}
    assert report.rows == {"search": 300, "selection": 300, "retest": 0}
    counted = sum(counts["tested"] for counts in report.hypotheses.values())
    assert counted == len(model.selection_report_)
    assert sum(c["rejected"] for c in report.hypotheses.values()) == model.selection_result_.n_selected


def test_coefficients_are_those_of_the_printed_equation(cancelling):
    X, _, model = cancelling
    report = model.fit_report()
    values = model._apply(X[600:610])
    # The intercept of this equation is 0.
    predicted = values @ np.array([term.coefficient for term in report.terms])
    np.testing.assert_allclose(predicted, model.predict(X[600:610]), atol=1e-9)


def test_new_rows_test_every_term_and_give_intervals(cancelling):
    X, y, model = cancelling
    report = model.fit_report(X[600:], y[600:])
    new = report.new_rows
    assert (new.n_rows, new.n_undefined, new.n_tested, new.training_rows) == (300, 0, 300, False)
    assert new.scores["r2"] == pytest.approx(model.score(X[600:], y[600:]))
    assert all(term.new_rejected for term in report.terms)
    for term in report.terms:
        low, high = term.new_interval
        assert low < term.new_coefficient < high
        assert low < term.coefficient < high
    text = str(report)
    assert "3 of 3 nulls rejected again, each term given the equation's others" in text


def test_riders_are_not_rejected_again(riders):
    X, y, model = riders
    report = model.fit_report(X[500:], y[500:])
    assert len(report.terms) > 2
    verdicts = [term.new_rejected for term in report.terms]
    assert sum(verdicts) < len(verdicts)
    assert "near-copies can each read so" in str(report)
    # In the fit's own screen every one of them was rejected.
    assert all(term.q_value <= 0.1 for term in report.terms)


def test_the_rows_of_the_fit_are_recognised(cancelling):
    X, y, model = cancelling
    report = model.fit_report(X[:600], y[:600])
    assert report.new_rows.training_rows
    assert report.new_rows.n_tested == 0
    assert all(term.new_p_value is None for term in report.terms)
    assert "in-sample" in str(report)


def test_reading_the_report_changes_nothing(cancelling):
    X, y, model = cancelling
    before = {key: repr(value) for key, value in vars(model).items()}
    first, second = model.fit_report(X[600:], y[600:]), model.fit_report(X[600:], y[600:])
    assert str(first) == str(second)
    assert {key: repr(value) for key, value in vars(model).items()} == before


def test_it_exports_to_json(cancelling):
    X, y, model = cancelling
    record = json.loads(json.dumps(model.fit_report(X[600:], y[600:]).to_dict(), allow_nan=False))
    assert record["terms"][0]["formula"] == model.formulas()[0]
    assert record["new_rows"]["n_rows"] == 300


def test_undefined_rows_are_counted_and_left_out():
    rng = np.random.default_rng(1)
    X = rng.uniform(1, 4, (600, 3))
    y = np.log(X[:, 0]) + 0.01 * rng.standard_normal(600)
    model = BeamFeatRegressor(random_state=0, exact_form=False).fit(X[:400], y[:400])
    new, target = X[400:].copy(), y[400:]
    new[:5, 0] = -1.0
    report = model.fit_report(new, target)
    assert report.new_rows.n_undefined == 5
    assert report.new_rows.n_tested == 195
    assert report.new_rows.scores["r2"] > 0.99
    assert "5 rows without a prediction" in str(report)


def test_the_prediction_policy_does_not_change_the_scores(cancelling):
    X, y, model = cancelling
    masked = clone(model).set_params(extrapolation="mask").fit(X[:600], y[:600])
    assert masked.fit_report(X[600:], y[600:]).new_rows.scores == model.fit_report(X[600:], y[600:]).new_rows.scores


def test_a_term_that_rests_on_few_rows_is_named():
    rng = np.random.default_rng(2)
    X = rng.uniform(1, 2, (900, 2))
    X[:, 1] = np.where(rng.random(900) < 0.05, X[:, 1], 0.0)
    y = X[:, 0] + 4 * X[:, 1] + 0.01 * rng.standard_normal(900)
    model = BeamFeatRegressor(random_state=0).fit(X[:600], y[:600])
    report = model.fit_report(X[600:], y[600:])
    few = [term for term in report.terms if term.effective_rows < 50]
    assert few and "fewer than 50 rows determine" in str(report)


@pytest.mark.parametrize("n_new", [2, 8])
def test_too_few_new_rows_are_scored_but_not_tested(cancelling, n_new):
    X, y, model = cancelling
    report = model.fit_report(X[600:600 + n_new], y[600:600 + n_new])
    assert report.new_rows.n_tested == 0
    assert "r2" in report.new_rows.scores
    assert "too few rows to test the terms" in str(report)


def test_new_rows_without_targets_are_only_checked(cancelling):
    X, _, model = cancelling
    report = model.fit_report(X[600:] * 50)
    assert report.new_rows.scores == {} and report.new_rows.n_tested == 0
    assert report.new_rows.n_flagged == 300


def test_targets_need_rows_and_matching_lengths(cancelling):
    X, y, model = cancelling
    with pytest.raises(ValueError, match="needs X_new"):
        model.fit_report(y_new=y[600:])
    with pytest.raises(ValueError, match="inconsistent numbers of samples"):
        model.fit_report(X[600:], y[600:700])
    with pytest.raises(ValueError, match="NaN or infinity"):
        model.fit_report(X[600:], np.full(300, np.nan))


def test_an_equation_without_terms_has_a_report():
    rng = np.random.default_rng(4)
    X, y = rng.uniform(0, 1, (400, 3)), rng.standard_normal(400)
    model = BeamFeatRegressor(random_state=0).fit(X[:300], y[:300])
    assert model.n_features_out_ == 0
    report = model.fit_report(X[300:], y[300:])
    assert report.terms == () and report.new_rows.n_tested == 0
    assert "no false discovery rate is guaranteed" in str(report)


@pytest.mark.parametrize("settings, start", [
    ({"exact_form": False}, "not tried, exact_form is off"),
    ({"selector": None}, "not tried, exact_form is off"),
])
def test_it_says_what_became_of_the_whole_equation(cancelling, settings, start):
    X, y, _ = cancelling
    assert BeamFeatRegressor(random_state=0, **settings).fit(X[:300], y[:300]).fit_report().whole_equation.startswith(start)


def test_few_selection_rows_are_named_as_the_reason():
    rng = np.random.default_rng(5)
    X = rng.uniform(1, 2, (80, 2))
    report = BeamFeatRegressor(random_state=0).fit(X, X[:, 0] * X[:, 1]).fit_report()
    assert report.whole_equation == "not tried, it needs 50 selection rows"


@pytest.mark.parametrize("classes", [2, 3])
def test_a_classifier_is_scored_and_its_terms_tested(classes):
    rng = np.random.default_rng(6)
    X = rng.uniform(1, 6, (900, 4))
    y = np.digitize(X[:, 0] * X[:, 1], [12.0] if classes == 2 else [8.0, 16.0])
    model = BeamFeatClassifier(random_state=0).fit(X[:600], y[:600])
    report = model.fit_report(X[600:], y[600:])
    assert set(report.new_rows.scores) == {"accuracy", "log_loss"}
    assert report.new_rows.scores["accuracy"] == model.score(X[600:], y[600:])
    assert report.whole_equation is None and report.nodes is None and report.restrictions is None
    assert report.new_rows.n_tested == 300
    assert all(term.new_interval is None for term in report.terms)
    assert all(isinstance(term.coefficient, float if classes == 2 else tuple) for term in report.terms)
    assert "certified terms" not in report.equation
    assert "each term against the classes on its own" in str(report)


def test_condition_number():
    rng = np.random.default_rng(7)
    Z = rng.standard_normal((200, 3))
    Z = (Z - Z.mean(axis=0)) / Z.std(axis=0)
    assert condition_number(Z) == pytest.approx(np.linalg.cond(Z))
    assert condition_number(Z[:, :0]) == 1.0
    assert condition_number(np.column_stack([Z, Z[:, 0] - Z[:, 1]])) == np.inf
    assert condition_number(Z[:3]) == np.inf


def test_intervals_agree_with_the_textbook_formula():
    rng = np.random.default_rng(8)
    X = rng.uniform(1, 2, (60, 3))
    y = X @ [1.0, -2.0, 0.0] + X[:, 0] * rng.standard_normal(60)
    design = np.column_stack([np.ones(60), X])
    inverse = np.linalg.inv(design.T @ design)
    beta = inverse @ design.T @ y
    leverage = np.einsum("ij,jk,ik->i", design, inverse, design)
    meat = design.T @ (design * (((y - design @ beta) / (1 - leverage)) ** 2)[:, None])
    errors = np.sqrt(np.diag(inverse @ meat @ inverse))
    from scipy.stats import t
    for j, (estimate, (low, high), rows) in enumerate(_intervals(X * [1.0, 1e6, 1e-6], y)):
        scale = [1.0, 1e6, 1e-6][j]
        assert estimate * scale == pytest.approx(beta[j + 1])
        assert (high - low) / 2 * scale == pytest.approx(t.ppf(0.975, 56) * errors[j + 1])
        assert 10 < rows <= 60


def test_a_dependent_column_has_no_interval():
    rng = np.random.default_rng(9)
    X = rng.uniform(1, 2, (60, 2))
    found = _intervals(np.column_stack([X, X[:, 0] + X[:, 1]]), rng.standard_normal(60))
    assert all(low == -np.inf and high == np.inf for _, (low, high), _ in found)
