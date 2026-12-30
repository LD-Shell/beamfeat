"""The fit report: what the fit recorded, and what new rows say about it."""
import json
import warnings

import numpy as np
import pytest
from sklearn.base import clone

from beamfeat import BeamFeatClassifier, BeamFeatRegressor, FitReport
from beamfeat.report import _intervals, _row_keys, condition_number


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
    assert report.rows == {"search": 300, "checked": 300, "selection": 300, "retest": 0}
    assert not report.selection_reused and report.retest is None and report.input_test is None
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
    assert (new.n_rows, new.n_undefined, new.n_scored, new.n_tested) == (300, 0, 300, 300)
    assert (new.n_repeated, new.overlap, new.not_tested) == (0, "none", None)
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
    assert report.new_rows.n_tested == 0
    assert all(term.new_p_value is None for term in report.terms)
    assert "in-sample" in str(report)
    for some, overlap in ((np.arange(600)[::-1], "same rows"), (np.arange(0, 600, 7), "all"),
                          (np.repeat(np.arange(40), 3), "all")):
        again = model.fit_report(X[some], y[some]).new_rows
        assert again.overlap == overlap and again.n_tested == 0 and again.n_repeated == len(some)
    # The very rows of the fit are not new, whatever the caller says.
    assert model.fit_report(X[:600], y[:600], independent=True).new_rows.n_tested == 0


def test_rows_of_the_fit_among_new_ones_stop_the_tests_and_none_is_dropped(cancelling):
    X, y, model = cancelling
    report = model.fit_report(X[500:], y[500:])
    new = report.new_rows
    assert (new.n_repeated, new.n_scored, new.n_tested, new.overlap) == (100, 400, 0, "some")
    assert new.scores["r2"] == model.score(X[500:], y[500:])
    text = str(report)
    assert "On 400 rows, 100 of them equal to a row of the fit in every input and the target" in text
    assert "if all 400 are new observations, independent=True tests the terms on them" in text
    stated = model.fit_report(X[500:], y[500:], independent=True)
    assert stated.new_rows.n_tested == 400 and "as independent=True states" in str(stated)
    with pytest.raises(TypeError, match="independent must be True or False"):
        model.fit_report(X[500:], y[500:], independent="yes")


def test_other_rows_are_not_taken_for_those_of_the_fit():
    """Two grids that share no row but have equal numbers of rows and equal means."""
    rng = np.random.default_rng(0)
    x = np.concatenate([-np.arange(1, 201), np.arange(1, 201)]).astype(float)
    model = BeamFeatRegressor(random_state=0, exact_form=False, max_depth=0).fit(x[:, None], 2 * x + rng.normal(size=400))
    other = np.sign(x) * (np.abs(x) - 0.5 + (np.abs(x) > 100))
    report = model.fit_report(other[:, None], 2 * other + rng.normal(size=400))
    assert report.new_rows.overlap == "none" and report.new_rows.n_tested == 400
    assert "which this report cannot check" in str(report)
    # The inputs of the fit with new targets are a repeat of the experiment, not its rows.
    assert model.fit_report(x[:, None], 2 * x + rng.normal(size=400)).new_rows.n_repeated == 0


def test_rows_of_few_values_repeat_by_chance():
    rng = np.random.default_rng(1)
    X = rng.integers(0, 2, (1200, 4)).astype(float)
    y = ((X[:, 0] + X[:, 1] + rng.integers(0, 2, 1200)) >= 2).astype(int)
    model = BeamFeatClassifier(random_state=0).fit(X[:600], y[:600])
    fresh = model.fit_report(X[600:], y[600:])
    assert fresh.new_rows.n_repeated > 500 and fresh.new_rows.n_tested == 0
    stated = model.fit_report(X[600:], y[600:], independent=True)
    assert stated.new_rows.n_tested == 600 and all(term.new_p_value is not None for term in stated.terms)
    # A part of the fit's rows, repeats included, looks the same, so it is not tested unasked.
    assert model.fit_report(X[:300], y[:300]).new_rows.n_tested == 0
    assert model.fit_report(X[:600][::-1], y[:600][::-1]).new_rows.overlap == "same rows"


@pytest.mark.parametrize("independent", [False, True])
def test_no_row_is_dropped_for_its_outcome(independent):
    """Fresh rows that match a training row are the ones predicted right: dropping them would bias the score."""
    rng = np.random.default_rng(5)
    X = rng.normal(size=(200, 1))
    y = (X[:, 0] > 0).astype(int)
    model = BeamFeatClassifier(random_state=0).fit(X, y)
    again = rng.integers(0, 200, 300)
    labels = np.where(rng.random(300) < 0.1, 1 - y[again], y[again])  # new outcomes at old inputs
    new = model.fit_report(X[again], labels, independent=independent).new_rows
    assert new.n_repeated < 300 and new.n_scored == 300
    assert new.scores["accuracy"] == model.score(X[again], labels) > 0.8


def test_row_keys():
    rng = np.random.default_rng(2)
    X, y = rng.normal(size=(50, 3)), rng.normal(size=50)
    keys = _row_keys(X, y)
    assert len(set(keys.tolist())) == 50
    np.testing.assert_array_equal(_row_keys(X[::-1], y[::-1]), keys[::-1])
    assert not np.isin(_row_keys(X[:, ::-1], y), keys).any()
    assert not np.isin(_row_keys(X, np.nextafter(y, 9)), keys).any()
    np.testing.assert_array_equal(_row_keys(np.zeros((2, 1)), [0.0, -0.0]), _row_keys(-np.zeros((2, 1)), [0.0, 0.0]))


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
    assert all(term.few_rows == (term.effective_rows < 50) for term in report.terms)
    assert any(term.new_rejected for term in few) and "rejected (few rows)" in str(report)
    assert report.to_dict()["terms"][0]["few_rows"] is not None


@pytest.mark.parametrize("n_new", [2, 8])
def test_too_few_new_rows_are_scored_but_not_tested(cancelling, n_new):
    X, y, model = cancelling
    report = model.fit_report(X[600:600 + n_new], y[600:600 + n_new])
    assert report.new_rows.n_tested == 0
    assert "r2" in report.new_rows.scores
    assert f"no term is tested: that needs {len(report.terms) + 10} rows with a prediction, and there are {n_new}" in str(report)


def test_the_reason_no_term_is_tested(cancelling):
    X, y, model = cancelling
    assert model.fit_report(X[600:], np.ones(300)).new_rows.not_tested == "the target has one value on these rows"
    classifier = BeamFeatClassifier(random_state=0).fit(X[:600], y[:600] > np.median(y))
    assert classifier.fit_report(X[600:], np.ones(300, dtype=bool)).new_rows.not_tested == "these rows hold one class"
    held = X[600:].copy()
    held[:, 0] = 2.0  # x0 and x0**2 are constant here, so only x0*x1 can be tested
    report = model.fit_report(held, y[600:])
    assert [term.new_rejected is None for term in report.terms] == ["x1" not in term.formula for term in report.terms]
    assert "cannot be tested" in str(report)
    untested = sum(term.new_rejected is None for term in report.terms)
    assert 0 < untested < len(report.terms) and report.new_rows.n_tested == 300
    assert f" of {len(report.terms) - untested} null" in str(report)
    assert f"{untested} term{'s' if untested > 1 else ''} cannot be tested on these rows" in str(report)


@pytest.mark.parametrize("new", ["constant", "one row", "combination"])
def test_rows_on_which_no_term_can_be_tested_are_not_counted_as_tested(new):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 2))
    model = BeamFeatRegressor(max_depth=0, random_state=0).fit(X, X @ [2, 1] + rng.normal(size=600))
    held = np.zeros((50, 2))
    if new == "one row":
        held[0] = 1
    elif new == "combination":
        held[:] = rng.normal(size=(50, 1))
    report = model.fit_report(held, rng.normal(size=50))
    assert [term.new_p_value for term in report.terms] == [None, None]
    assert (report.new_rows.n_scored, report.new_rows.n_tested) == (50, 0) and report.new_rows.scores
    assert report.new_rows.not_tested == (
        "each is constant on these rows, rests on one of them or is a combination of the others")
    assert "no term is tested: each is constant" in str(report) and "rejected again" not in str(report)
    classifier = BeamFeatClassifier(max_depth=0, random_state=0).fit(X, X @ [2, 1] > 0)
    if new == "constant":  # against the classes, a term that does not vary has a test, and p = 1
        report = classifier.fit_report(held, np.arange(50) % 2 == 0)
        assert report.new_rows.n_tested == 50 and [term.new_p_value for term in report.terms] == [1.0, 1.0]


def test_numbers_beyond_float_are_printed():
    rng = np.random.default_rng(0)
    x = rng.uniform(0.2, 1.8, (800, 1))
    y = (2 * x[:, 0] + 0.04 * rng.normal(size=800)) * 1e157
    model = BeamFeatRegressor(max_depth=0, random_state=0).fit(x[:600] * 1e-152, y[:600])
    report = model.fit_report(x[600:] * 1e-152, y[600:])
    row = next(line for line in str(report).splitlines() if line.startswith("x0 "))
    assert row.count("e+309") == 4 and " - " not in row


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


def test_a_rejection_agrees_with_the_interval():
    """On few rows the permutations alone reject too often; the p-value is at least the interval's own."""
    rng = np.random.default_rng(10)
    X = np.random.default_rng(3).normal(size=(400, 1))
    model = BeamFeatRegressor(random_state=0, max_depth=0).fit(X, X[:, 0] + rng.normal(size=400))
    outside = 0
    for _ in range(60):
        x = (rng.random(50) < 0.1).astype(float)
        report = model.fit_report(x[:, None], (0.25 + x) * (rng.exponential(1, 50) - 1))
        if report.new_rows.n_tested == 0 or not np.isfinite(report.terms[0].new_interval[0]):
            continue
        (low, high), p = report.terms[0].new_interval, report.terms[0].new_p_value
        assert p > 0.05 or not low <= 0 <= high
        outside += p <= 0.1
    assert outside <= 18  # the permutations alone reject in 20% of such samples at 10%


@pytest.mark.parametrize("scale", [1e160, 1e-170])
def test_scores_survive_extreme_targets(cancelling, scale):
    X, y, _ = cancelling
    fits = [BeamFeatRegressor(random_state=0, exact_form=False).fit(X[:600], y[:600] * s).fit_report(X[600:], y[600:] * s)
            for s in (1.0, scale)]
    plain, extreme = (report.new_rows.scores for report in fits)
    assert extreme["r2"] == pytest.approx(plain["r2"], abs=1e-3) and extreme["r2"] > 0.99
    assert extreme["rmse"] / scale == pytest.approx(plain["rmse"], rel=0.1)


def test_a_dataframe_brings_no_warning_about_names(cancelling):
    pd = pytest.importorskip("pandas")
    X, y, _ = cancelling
    table = pd.DataFrame(X, columns=list("abcde"))
    model = BeamFeatRegressor(random_state=0, exact_form=False).fit(table[:600], y[:600])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.fit_report(table[600:], y[600:])


def test_a_classifier_of_one_class_has_a_report():
    X = np.random.default_rng(0).normal(size=(100, 2))
    model = BeamFeatClassifier(random_state=0).fit(X[:60], np.zeros(60, dtype=int))
    report = model.fit_report(X[60:], np.zeros(40, dtype=int))
    assert report.new_rows.scores == {"accuracy": 1.0}


def test_the_stages_are_told_apart(cancelling):
    X, y, _ = cancelling
    model = BeamFeatRegressor(random_state=0, parsimony_holdout=0.3, parsimony_alpha=0.05,
                              certify_test="conditional").fit(X[:600], y[:600])
    report = model.fit_report()
    result = model.certification_result_
    assert report.retest.test == "conditional" and report.retest.n_rows == report.rows["retest"] > 0
    assert (report.retest.tested, report.retest.rejected) == (result.p_values.size, result.n_selected)
    assert [term.retest_p_value for term in report.terms] == [
        float(p) for i, p in enumerate(result.p_values) if i in set(result.selected.tolist())]
    text = str(report)
    assert "p, re-test" in text and "nominally 0.1 over the printed equation, by the re-test" in text


def test_a_conditional_screen_is_called_approximate(cancelling, riders):
    _, _, model = cancelling
    assert "false discovery rate nominally 0.1 over the screened set, by the screen; conditional" in str(model.fit_report())
    _, _, model = riders
    assert "false discovery rate at most 0.1 over the screened set, by the screen" in str(model.fit_report())


def test_the_rows_of_each_stage(cancelling):
    X, y, _ = cancelling
    model = BeamFeatRegressor(random_state=0, exact_form=False, max_search_rows=50).fit(X[:400], y[:400])
    assert model.fit_report().rows == {"search": 50, "checked": 200, "selection": 200, "retest": 0}
    with pytest.warns(UserWarning, match="same rows the search used"):
        model = BeamFeatRegressor(random_state=0, selection_holdout=None).fit(X[:400], y[:400])
    report = model.fit_report()
    assert report.rows["selection"] == 400 and report.selection_reused
    assert "on 400 rows the search had used" in str(report)


def test_an_input_test_that_was_not_applied_is_reported():
    """A junk column passes in every formula offered, so the certified terms are used without the input test."""
    rng = np.random.default_rng(1)
    X = rng.uniform(1, 3, (400, 2))
    y = X[:, 0] + 0.1 * rng.normal(size=400)
    applied = BeamFeatRegressor(random_state=0, input_test=True, exact_form=False).fit(X, y).fit_report()
    assert applied.input_test == "applied" and applied.inputs_not_rejected == ()
    settings = {"random_state": 0, "exact_form": False, "include_originals": False, "max_depth": 1,
                "unary_ops": (), "binary_ops": ("mul",), "fitted_ops": (), "input_test": True}
    with pytest.warns(UserWarning, match="as if input_test were False"):
        report = BeamFeatRegressor(**settings).fit(X, y).fit_report()
    assert [term.formula for term in report.terms] == ["(x0 * x1)"]
    assert report.input_test.startswith("not applied") and report.inputs_not_rejected == ("x1",)
    assert "so the equation reads x1, whose null was not rejected" in str(report)


def test_an_input_the_equation_test_did_not_read_is_reported_as_untested():
    """The tested equation reads x1 and the screen certifies x0, so x0 has no test: no null failed to be rejected."""
    a, b, noise = np.random.default_rng(171).normal(size=(3, 72))
    model = BeamFeatRegressor(max_depth=0, exact_form=False, input_test="equation", random_state=0)
    with pytest.warns(UserWarning, match="did not test") as caught:
        model.fit(np.column_stack([a, b]), 0.36 * (a + b) + noise)
    assert not any("failed to reject" in str(w.message) for w in caught)
    report = model.fit_report()
    assert model.formulas() == ["x0"] and [row["column"] for row in model.input_report_] == ["x1"]
    assert report.inputs_not_tested == ("x0",) and report.inputs_not_rejected == ()
    assert "so the equation reads x0, which it did not test" in str(report)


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
    for shift in ([0.0, 0.0, 0.0], [1e10, 0.0, -1e4]):
        accuracy = 1e-3 if shift[0] else 1e-6
        for j, (estimate, (low, high), rows) in enumerate(_intervals(X * [1.0, 1e6, 1e-6] + shift, y)):
            scale = [1.0, 1e6, 1e-6][j]
            assert 10 < rows <= 60
            if j == 2 and shift[0]:  # a column of width 1e-6 beside 1e4 keeps about six digits
                accuracy = 1e-2
            assert estimate * scale == pytest.approx(beta[j + 1], rel=accuracy)
            assert (high - low) / 2 * scale == pytest.approx(t.ppf(0.975, min(rows - 1, 56)) * errors[j + 1], rel=accuracy)


def test_a_dependent_column_has_no_interval():
    rng = np.random.default_rng(9)
    X = rng.uniform(1, 2, (60, 2))
    found = _intervals(np.column_stack([X, X[:, 0] + X[:, 1]]), rng.standard_normal(60))
    assert all(low == -np.inf and high == np.inf for _, (low, high), _ in found)


def test_terms_are_matched_by_structure_and_not_by_how_they_print():
    """A column named like the product of two others, beside that product."""
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    X = rng.uniform(1, 3, (900, 3))
    y = X[:, 0] * X[:, 1] + 0.3 * X[:, 2] + 0.05 * rng.standard_normal(900)
    settings = {"random_state": 0, "max_depth": 1, "unary_ops": (), "binary_ops": ("mul",), "fitted_ops": (),
                "parsimony_holdout": 0.4}
    plain, awkward = (
        BeamFeatRegressor(**settings).fit(pd.DataFrame(X, columns=names), y)
        for names in (["a", "b", "c"], ["a", "b", "(a * b)"])
    )
    assert "(a * b)" in awkward.formulas()
    left, right = plain.fit_report(), awkward.fit_report()
    assert (left.retest.tested, left.retest.rejected) == (right.retest.tested, right.retest.rejected)
    for one, other in zip(left.terms, right.terms, strict=True):
        assert (one.p_value, one.q_value, one.retest_p_value) == (other.p_value, other.q_value, other.retest_p_value)


def test_new_rows_are_corrected_as_the_screen_was(riders):
    from beamfeat.selection import PermutationSelector

    X, y, _ = riders
    fits = [BeamFeatRegressor(random_state=0, exact_form=False, selection_correction=unused,
                              selector=PermutationSelector(correction="bh")).fit(X[:500], y[:500]) for unused in ("by", "bh")]
    reports = [model.fit_report(X[500:], y[500:]) for model in fits]
    assert reports[0].terms == reports[1].terms and reports[0].correction == "bh"


@pytest.mark.parametrize("offset", [0, 1])
def test_a_knockoff_screen_has_a_report(offset, capsys):
    from beamfeat.selection import KnockoffSelector

    rng = np.random.default_rng(0)
    X = rng.normal(size=(1200, 12))
    y = X @ np.r_[np.ones(11), 0.0] + 0.5 * rng.normal(size=1200)
    model = BeamFeatRegressor(random_state=0, max_depth=0, selector=KnockoffSelector(offset=offset), verbose=2,
                              parsimony=None, parsimony_holdout=0.5).fit(X[:900], y[:900])
    assert "W=" in capsys.readouterr().out
    report = model.fit_report(X[900:], y[900:])
    assert report.modified_fdr == (offset == 0) and report.retest.test == "knockoff"
    assert ("modified false discovery rate" in str(report)) == (offset == 0)
    assert all(term.p_value is None and term.new_p_value is not None for term in report.terms)


def test_a_first_test_is_not_called_again(cancelling):
    X, y, _ = cancelling
    model = BeamFeatRegressor(random_state=0, selector=None, max_depth=0).fit(X[:600], y[:600])
    text = str(model.fit_report(X[600:], y[600:]))
    assert "nulls rejected, each term" in text and "rejected again" not in text


def test_a_model_saved_before_these_records_has_a_report(cancelling):
    import pickle

    X, y, _ = cancelling
    model = BeamFeatRegressor(random_state=0, exact_form=False, parsimony_holdout=0.3).fit(X[:600], y[:600])
    for name in ("_stage_rows_", "_training_keys_", "_condition_", "_correction_", "_whole_status_", "_input_status_",
                 "_retested_", "_term_places_", "_modified_fdr_", "_heuristic_", "whole_equation_used_", "constants_rounded_"):
        vars(model).pop(name, None)
    for record in model.selection_report_:
        del record["test"], record["given"]
    model = pickle.loads(pickle.dumps(model))
    assert model.equation() and model.equations()
    report = model.fit_report(X[600:], y[600:])
    assert list(report.hypotheses) == ["not recorded"] and report.rows == {} and report.new_rows.overlap == "unknown"
    assert report.new_rows.n_tested == 0 and "saved before 0.11.0" in str(report)
    assert model.fit_report(X[600:], y[600:], independent=True).new_rows.n_tested == 300


def test_a_slope_too_small_for_float64_is_not_reported_as_zero():
    rng = np.random.default_rng(1)
    X, y = rng.uniform(0.1, 1.9, (600, 1)), rng.uniform(0.2, 1.7, 600)
    X, y = X * 1e150, (X[:, 0] + 0.2 * y) * 1e-175
    model = BeamFeatRegressor(random_state=0, max_depth=0, alpha=0).fit(X[:400], y[:400])
    report = model.fit_report(X[400:], y[400:])
    term, (low, high) = report.terms[0], report.terms[0].new_interval
    assert 0 < low < term.new_coefficient < high and low < term.coefficient < high
    assert "e-325*x0" in model.equation()
    assert isinstance(json.loads(json.dumps(report.to_dict(), allow_nan=False))["terms"][0]["coefficient"], str)
    pytest.importorskip("sympy")
    exported = model.sympy_equation()
    assert exported.diff(*exported.free_symbols) != 0


def test_the_searchs_own_output_shows_what_the_screen_found():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(300, 3)), rng.normal(size=300)
    with pytest.warns(UserWarning, match="UNFILTERED"):
        model = BeamFeatRegressor(on_no_discoveries="fallback", max_depth=1, random_state=0).fit(X[:200], y[:200])
    report = model.fit_report(X[200:], y[200:])
    assert not any(row["kept"] for row in model.selection_report_)
    assert all(term.p_value > 0.001 for term in report.terms)
    assert "nulls rejected, each term" in str(report) and "rejected again" not in str(report)


def test_the_benjamini_hochberg_condition_is_stated_beside_a_conditional_test(cancelling):
    X, y, _ = cancelling
    text = str(BeamFeatRegressor(random_state=0, selection_correction="bh").fit(X[:400], y[:400]).fit_report())
    assert "positively (Benjamini-Hochberg); conditional tests are approximate" in text


def test_missing_classes_are_refused():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 2))
    y = np.where(X[:, 0] > 0, "a", "b").astype(object)
    model = BeamFeatClassifier(max_depth=0, random_state=0).fit(X, y)
    y[0] = None
    with pytest.raises(ValueError, match="y_new contains missing values"):
        model.fit_report(X, y)
