"""Prediction contracts, derivatives and enclosures of fitted regression trees."""

import math
import pickle
import warnings

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from beamfeat import (
    BeamFeatRegressor,
    ExtrapolationPolicy,
    ExtrapolationReport,
    ExtrapolationWarning,
    GrowthPenalty,
    combine,
    leaf,
    transform,
)
from beamfeat._interval import Domain
from beamfeat._sensitivity import _gradient
from beamfeat.extrapolation import _growth_costs, _patterns

a, b = leaf("x0"), leaf("x1")
ratio = combine("div", a, b)
growth = transform("exp_scaled", ratio, 0.5)
decay = transform("exp_scaled", ratio, -0.5)


class Fixed(BeamFeatRegressor):
    def _search(self, *args):
        return self.nodes


def fixed(*nodes, policy="warn", X=None, y=None):
    if X is None:
        X = np.random.default_rng(551).uniform(0.5, 1.5, (128, 2))
    if y is None:
        y = np.exp(X[:, 0] / (2 * X[:, 1]))
    m = Fixed(selector=None, alpha=0.0, extrapolation=policy)
    m.nodes = nodes
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(X, y)
    return m, X, y


def test_exponent_and_weighted_bounds_keep_distinct_reference_ranges():
    m, X, y = fixed(growth)
    bounds = {"x0": (0.5, 1.5), "x1": (0.014, 1.5)}
    r = m.domain_report(X, bounds=bounds)
    assert r.status == "clear" and "change from training max" in str(r)
    (t,) = r.growth.terms
    (e,) = t.exponents
    assert t.patterns == ("exponential of ratio",)
    assert e.training_max == pytest.approx(math.log(y.max()))
    assert e.observed_max == pytest.approx(e.training_max)
    assert e.reference_box[1] == pytest.approx(X[:, 0].max() / (2 * X[:, 1].min()))
    assert e.bounds == pytest.approx((1 / 6, 0.75 / 0.014))
    assert e.increase == pytest.approx(e.bounds[1] - e.training_max)
    assert dict(e.upper_by_input)["x1"] > dict(e.upper_by_input)["x0"]
    assert e.largest_extension == "x1"
    assert t.excursion_sd == pytest.approx((t.bounds[1] - t.observed[1]) / y.std())
    assert not e.overflow_possible
    assert r.growth.prediction_bounds == pytest.approx(np.exp(e.bounds))
    assert t.bounds == pytest.approx(np.exp(e.bounds) - y.mean())
    assert t.observed == pytest.approx([y.min() - y.mean(), y.max() - y.mean()])
    assert r.growth.sensitivities == t.sensitivities
    assert "Largest sampled" in str(r)
    assert pickle.loads(pickle.dumps(m)).domain_report(X, bounds=bounds) == r
    other = m.domain_report(X[:7], bounds=bounds).growth.terms[0].exponents[0]
    assert other.training_max == e.training_max
    assert other.observed_max == pytest.approx(math.log(y[:7].max()))
    assert m.domain_report(X).growth.terms[0].bounds is None


def test_exponent_overflow_is_distinct_from_a_mathematical_violation():
    model, X, _ = fixed(growth)
    box = dict(x0=(1, 1.5), x1=(0.001, 1))
    check = model.domain_report(X, bounds=box)
    assert check.status == "clear" and "possible exponential overflow" in str(check)
    entry = check.growth.terms[0].exponents[0]
    assert entry.overflow_possible and entry.bounds[1] == pytest.approx(750)
    assert check.growth.prediction_bounds is None
    box["x1"] = (-0.01, 1)
    check = model.domain_report(X, bounds=box)
    assert check.status == "violation" and check.growth.prediction_bounds is None
    assert check.growth.terms[0].exponents[0].overflow_possible is None
    assert check.growth.terms[0].exponents[0].increase is None
    assert check.growth.terms[0].exponents[0].largest_extension is None
    assert dict(check.growth.terms[0].exponents[0].upper_by_input)["x1"] is None
    assert model.domain_report(bounds={"x0": (0.1, 1)}).growth.prediction_bounds is None


def test_signed_arguments_repeated_features_and_trig_divisors():
    node = combine("div", decay, transform("cos_scaled", b, 0.5))
    model, X, _ = fixed(node)
    box = {"x0": (0.5, 1.5), "x1": (0.05, 1.5)}
    check = model.domain_report(X, bounds=box)
    item = check.growth.terms[0]
    (e,) = item.exponents
    assert set(item.patterns) == {"exponential of ratio", "trigonometric divisor"}
    assert e.bounds == pytest.approx((-15, -1 / 6))
    assert e.factor == -0.5 and e.training_max < 0
    assert _patterns(transform("exp", transform("sin", a))) == ("exponential of trigonometric expression",)
    assert _patterns(transform("pow", transform("cos", a), -2)) == ("trigonometric divisor",)
    assert not _patterns(transform("exp_scaled", a, -1))
    assert model.domain_report(X, bounds={**box, "x1": (0.1, 4)}).status == "violation"


def test_reference_and_operating_box_derivatives_for_repeated_input():
    X = np.linspace(0.4, 1.6, 120)[:, None]
    y = 4 * (X[:, 0] ** 2 - X[:, 0]) + 7
    term = combine("sub", transform("square", a), a)
    m, _, _ = fixed(term, X=X, y=y)
    r = m.domain_report(X, bounds={"x0": (0, 3)})
    (s,) = r.growth.sensitivities
    assert s.observed == pytest.approx(4 * (2 * 1.6 - 1))
    assert s.observed == s.reference_boundary
    assert s.boundary == pytest.approx(20)
    assert s.boundary_sd == pytest.approx(20 * X.std() / y.std())
    assert s.observed_count == 120 and s.boundary_count == 2
    # The interval overestimates the polynomial, but encloses its true extrema.
    lo, hi = r.growth.prediction_bounds
    assert lo <= 6 and hi >= 31 - 1.0e-10
    q = m.domain_report(bounds={"x0": (0, 3)}).growth.sensitivities[0]
    assert q.boundary_sd is None and q.observed is None


@pytest.mark.parametrize(
    "term",
    [
        growth,
        decay,
        ratio,
        transform("sqrt", a),
        transform("abs", a),
        transform("inv_shift", a, 1.2),
        transform("log_shift", b, 0.5),
        transform("sin_scaled", a, -2.5),
        transform("cos", b),
        transform("pow", a, 1.3),
        transform("reciprocal", transform("cube", a)),
        combine("mul", combine("add", a, b), transform("log", a)),
        combine("div", combine("sub", a, b), combine("add", a, b)),
    ],
)
def test_chain_rule_agrees_with_central_differences(term):
    from beamfeat import Evaluator

    X = np.random.default_rng(739).uniform(0.4, 1.6, (40, 2))
    data = dict(x0=X[:, 0], x1=X[:, 1])
    v, g = _gradient(term, data)
    np.testing.assert_allclose(v, Evaluator(data).transform_values(term))
    assert set(g) == term.columns()
    for k, d in g.items():
        h = 1.0e-6
        plus = Evaluator({**data, k: data[k] + h}).transform_values(term)
        minus = Evaluator({**data, k: data[k] - h}).transform_values(term)
        np.testing.assert_allclose(d, (plus - minus) / (2 * h), rtol=2e-6, atol=2e-8)


def test_total_slope_allows_cancellation_and_zero_scales():
    m, X, _ = fixed(a, transform("square", a))
    # At x0=1 the two local derivatives cancel.
    m.coef_ = np.array([2.0, -1.0]) * m.scaler_.scale_
    report = m.domain_report(X, bounds={"x0": (1, 1)})
    assert all(t.sensitivities[0].boundary == pytest.approx(2) for t in report.growth.terms)
    assert report.growth.sensitivities[0].boundary == 0.0
    m, X, _ = fixed(transform("abs", a))
    s = m.domain_report(X, bounds={"x0": (0, 0)}).growth.sensitivities[0]
    assert s.boundary_count == 0 and s.boundary is None
    m, X, _ = fixed(transform("sign_shift", a, -1))
    assert m.domain_report(X).growth.sensitivities[0].observed is None


def test_dependency_refinement_and_nonfinite_reference():
    d = combine("sub", a, transform("square", a))
    m, X, _ = fixed(transform("inv_shift", d, 0.1))
    check = m.domain_report(X, bounds={"x0": (0, 1)})
    assert check.status == "clear" and check.growth.prediction_bounds is not None
    m, _, _ = fixed(growth)
    Z = np.array([[1.0, 0.0], [1.0, 0.7]])
    t = m.domain_report(Z).growth.terms[0]
    assert t.observed is None and t.exponents[0].observed_max is None
    assert all(s.observed_count == 1 for s in t.sensitivities)


def test_high_dimensional_boundaries_are_sampled_one_axis_at_a_time():
    term = a
    for i in range(1, 8):
        term = combine("add", term, leaf(f"x{i}"))
    X = np.random.default_rng(34).uniform(0, 1, (100, 8))
    m, _, _ = fixed(term, X=X, y=X.sum(axis=1))
    report = m.domain_report(X, bounds={f"x{j}": (0, 2) for j in range(8)})
    assert all(s.boundary_count == 16 for s in report.growth.sensitivities)
    assert all(s.boundary == pytest.approx(1) for s in report.growth.sensitivities)


def test_each_exponent_has_its_own_training_max_and_policy_is_row_local():
    second = transform("exp_scaled", a, 4.0)
    m, X, _ = fixed(growth, second)
    before = pickle.dumps(m)
    Q = np.array([[0.8, 0.8], [1.0, 0.1], [1.0, 0.0], [1.0, 0.0005]])
    with pytest.warns(UserWarning):
        raw = m.predict(Q)
    r = m.extrapolation_report(Q)
    assert isinstance(r, ExtrapolationReport)
    np.testing.assert_array_equal(r.raw, raw)
    np.testing.assert_array_equal(r.undefined, [False, False, True, True])
    assert pickle.dumps(m) == before
    p = ExtrapolationPolicy("mask", max_exponent_shift=2.0)
    m.set_params(extrapolation=p)
    r = m.extrapolation_report(Q)
    assert r.above_budget[1] and 5.0 < max(m.exponent_maxima_)
    assert r.exponent_shift[1] == pytest.approx(5 - m.exponent_maxima_[0])
    assert np.isnan(m.predict(Q)[1:]).all()
    np.testing.assert_allclose(m.predict(Q), [m.predict(x[None])[0] for x in Q], equal_nan=True)
    assert m.extrapolation_report(X).flagged.sum() == 0
    with pytest.raises(ValueError, match="R\\^2"):
        m.score(Q, np.arange(4))
    m.set_params(extrapolation=ExtrapolationPolicy("raise", max_exponent_shift=2.0))
    with pytest.raises(ValueError, match="3 of 4"):
        m.predict(Q)
    np.testing.assert_array_equal(m.extrapolation_report(Q).raw, raw)
    assert m.predict(Q[:1])[0] == pytest.approx(raw[0])


def test_renaming_units_and_scaling_response_preserve_normalized_sensitivity():
    m, X, y = fixed(growth)
    box = {"x0": (0.1, 2), "x1": (0.25, 3)}
    original = m.domain_report(X, bounds=box).growth
    scaled = X.copy()
    scaled[:, 1] *= 100
    other, _, _ = fixed(transform("exp_scaled", ratio, 50), X=scaled, y=7 + 4 * y)
    report = other.domain_report(scaled, bounds={**box, "x1": (25, 300)}).growth
    for s, t in zip(original.sensitivities, report.sensitivities, strict=True):
        assert s.observed_sd == pytest.approx(t.observed_sd)
        assert s.boundary_sd == pytest.approx(t.boundary_sd)
    assert original.terms[0].excursion_sd == pytest.approx(report.terms[0].excursion_sd)
    assert original.terms[0].exponents[0].increase == pytest.approx(report.terms[0].exponents[0].increase)


def test_interval_encloses_dense_reference_and_signed_weighted_sum():
    term = combine("mul", decay, transform("sin_scaled", b, -2))
    X = np.random.default_rng(193).uniform(0.3, 1.7, size=(310, 2))
    y = 3.1 - 2.5 * np.exp(-0.5 * X[:, 0] / X[:, 1]) * np.sin(-2 * X[:, 1]) + 0.2 * X[:, 0]
    model, _, _ = fixed(term, a, X=X, y=y)
    bounds = dict(x0=(0.1, 2), x1=(0.01, 2))
    audit = model.domain_report(X, bounds=bounds)
    assert audit.status == "clear"
    low, high = audit.growth.prediction_bounds
    rng = np.random.default_rng(111)
    raw = model.extrapolation_report(rng.uniform([0.1, 0.01], [2, 2], (20000, 2))).raw
    assert low <= min(raw) <= max(raw) <= high


def test_unbounded_custom_policy_rejects_invalid_rows_and_never_touches_the_screen():
    X = np.random.default_rng(552).uniform(0.1, 2.0, (180, 2))
    policy = ExtrapolationPolicy("raise", output_bounds=(0.0, 0.001))
    m = BeamFeatRegressor(max_depth=1, extrapolation=policy).fit(X, X[:, 0])
    control = BeamFeatRegressor(max_depth=1).fit(X, X[:, 0])
    assert m.selection_report_ == control.selection_report_
    assert m.formulas() == control.formulas()
    np.testing.assert_array_equal(m.extrapolation_report(X).raw, control.predict(X))
    with pytest.raises(ValueError, match="180 of 180"):
        m.predict(X)
    with pytest.raises(ValueError, match="NaN"):
        m.extrapolation_report([[np.nan, 0.0]])


def test_default_feature_trigger_and_explicit_limits_override():
    X = np.linspace(1, 2, 100)[:, None]
    m, _, _ = fixed(a, policy="mask", X=X, y=X[:, 0])
    Q = np.array([[1.0], [2.0], [8.0]])
    np.testing.assert_allclose(m.predict(Q), [1, 2, np.nan], equal_nan=True)
    m.set_params(extrapolation="raise")
    with pytest.raises(ValueError, match="1 of 3"):
        m.predict(Q)
    m.set_params(extrapolation=ExtrapolationPolicy("mask", input_bounds={"x0": (2.0, 8.0)}))
    r = m.extrapolation_report(Q)
    np.testing.assert_array_equal(r.feature_warning, [False, False, True])
    np.testing.assert_array_equal(r.flagged, [True, False, False])
    np.testing.assert_allclose(m.predict(Q), [np.nan, 2, 8], equal_nan=True)
    m.set_params(extrapolation=ExtrapolationPolicy("warn", output_bounds=(0.0, 3.0)))
    with pytest.warns(ExtrapolationWarning, match="1 of 3"):
        np.testing.assert_allclose(m.predict(Q), [1, 2, 8])


@pytest.mark.parametrize("policy", ["warn", ExtrapolationPolicy("warn")])
@pytest.mark.parametrize("count", [14, 500])
def test_warning_counts_rows_once_per_batch_even_with_overlapping_features(policy, count):
    model, _, _ = fixed(a, b, policy=policy)
    Q = np.ones((500, 2))
    Q[:count, 0] = 10
    Q[:count // 2, 1] = -10
    audit = model.extrapolation_report(Q)
    np.testing.assert_array_equal(audit.feature_warning, np.arange(len(Q)) < count)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(2):
            np.testing.assert_array_equal(model.predict(Q), audit.raw)
    assert len(caught) == 2
    assert all(w.category is ExtrapolationWarning and f"{count} of 500" in str(w.message) for w in caught)


def test_zero_width_feature_ignores_roundoff_without_hiding_other_excursions():
    X = np.column_stack((np.full(128, 0.5), np.linspace(0.0, 1.0, 128)))
    model, _, _ = fixed(a, b, X=X, y=X[:, 1])
    np.testing.assert_array_equal(model.feature_ranges_, [[0.5, 0.5], [0, 1]])
    Q = np.array([[np.nextafter(0.5, 1.0), 2.0], [np.nextafter(0.5, 0.0), -1.0]])
    with np.errstate(all="raise"), warnings.catch_warnings():
        warnings.simplefilter("error")
        assert not model.extrapolation_report(Q).flagged.any()
        np.testing.assert_allclose(model.predict(Q), Q[:, 1])
        Q[0, 1] = np.nextafter(2.0, 3.0)
        with pytest.warns(ExtrapolationWarning, match="1 of 2") as caught:
            model.predict(Q)
        assert len(caught) == 1 and "'x1'" in str(caught[0].message) and "'x0'" not in str(caught[0].message)
        np.testing.assert_array_equal(model.extrapolation_report(Q).feature_warning, [True, False])


def test_clipping_counts_only_changes_and_keeps_the_raw_equation():
    X = np.tile([[-1.0, 1.0], [1.0, 1.0]], (32, 1))
    model, _, _ = fixed(ratio, X=X, y=X[:, 0])
    text, latex, symbolic = model.equation(), model.latex(), model.sympy_equation()
    Q = np.array([[-2, 1], [-1, 1], [0, 1], [1, 1], [2, 1], [1, 0]], dtype=float)
    policy = ExtrapolationPolicy("clip", output_bounds=(-1, 1))
    model.set_params(extrapolation=policy)
    before = pickle.dumps(model)
    audit = model.extrapolation_report(Q)
    np.testing.assert_array_equal(audit.raw, [-2, -1, 0, 1, 2, np.nan])
    np.testing.assert_array_equal(audit.clipped, [True, False, False, False, True, False])
    assert audit.n_clipped == 2 and audit.clipped_fraction == 2 / 6 and audit.flagged.sum() == 3
    with pytest.warns(ExtrapolationWarning, match="undefined"):
        np.testing.assert_array_equal(model.predict(Q), [-1, -1, 0, 1, 1, np.nan])
    notice = "predict() clips finite outputs to [-1.0, 1.0]"
    assert notice in model.equation() and notice in model.latex()
    assert model.domain_report().equation == model.equation()
    assert model.equation(note=False) == text and model.latex(note=False) == latex
    assert model.sympy_equation() == symbolic
    assert pickle.dumps(model) == before
    for mode, action in [("warn", "warns"), ("raise", "raises"), ("mask", "returns NaN")]:
        model.set_params(extrapolation=ExtrapolationPolicy(mode, output_bounds=(-1, 1)))
        other = model.extrapolation_report(Q)
        assert other.outside_output.sum() == 2 and not other.clipped.any()
        assert other.n_clipped == other.clipped_fraction == 0
        assert action in model.equation() and action in model.latex()
    model.set_params(extrapolation=ExtrapolationPolicy())
    assert model.equation() == text and model.latex() == latex
    assert audit.policy == policy and audit.n_clipped == 2


def test_explicit_output_clipping_and_empty_predictor():
    policy = ExtrapolationPolicy("clip", output_bounds=(0.0, 1.0))
    m, _, _ = fixed(ratio, policy=policy)
    Q = np.array([[1.0, 0.0], [1.0, 0.1], [0.5, 1.0], [10.0, 0.1]])
    info = m.extrapolation_report(Q)
    with pytest.warns(ExtrapolationWarning, match="undefined"):
        np.testing.assert_array_equal(m.predict(Q), np.clip(info.raw, 0.0, 1.0))
    assert np.isnan(info.raw[0]) and info.outside_output[-1]
    empty, X, y = fixed(policy=policy)
    assert empty.extrapolation_report(Q).clipped_fraction == 1.0
    assert "clips" in empty.equation() and "clips" in empty.latex()
    assert empty.equation(note=False) == empty.latex(note=False)
    assert empty.domain_report(X, bounds={"x0": (1.0, 2.0)}).growth.prediction_bounds == (y.mean(), y.mean())
    assert np.all(empty.predict(Q) == 1.0)
    empty.set_params(extrapolation=ExtrapolationPolicy("mask", input_bounds={"x0": (0.5, 2.0)}))
    assert np.isnan(empty.predict(Q)[-1])


def test_model_saved_before_new_options():
    m, X, _ = fixed(growth)
    raw = m.predict(X)
    for key in ("exponent_maxima_", "target_scale_", "extrapolation", "growth_penalty", "growth_penalties_"):
        del vars(m)[key]
    saved = pickle.loads(pickle.dumps(m))
    np.testing.assert_array_equal(saved.predict(X), raw)
    assert saved.domain_report(X).growth.terms[0].exponents[0].training_max is None
    assert np.isnan(saved.extrapolation_report(X).exponent_shift).all()
    saved.set_params(extrapolation=ExtrapolationPolicy("mask", max_exponent_shift=2))
    with pytest.raises(ValueError, match="Refit"):
        saved.predict(X)


@pytest.mark.parametrize(
    "option",
    [
        "clip",
        "invalid",
        0,
        ExtrapolationPolicy("mask", max_exponent_shift=-1),
        ExtrapolationPolicy("clip", output_bounds=(2, 1)),
        ExtrapolationPolicy("raise", input_bounds={"missing": (1, 2)}),
        ExtrapolationPolicy("clip", output_bounds=(0, 1), max_exponent_shift=5),
        ExtrapolationPolicy(output_bounds=(0, np.inf)),
        ExtrapolationPolicy("mask", max_exponent_shift=True),
    ],
)
def test_invalid_configurations_restore_previous_fit(option):
    X = np.random.default_rng(1).normal(size=(90, 2))
    m = BeamFeatRegressor(max_depth=1).fit(X, X[:, 0])
    expected = m.predict(X)
    m.set_params(extrapolation=option)
    with pytest.raises(ValueError):
        m.fit(X, X[:, 0])
    m.set_params(extrapolation="warn")
    np.testing.assert_array_equal(m.predict(X), expected)


@pytest.mark.parametrize(
    "option",
    [
        0.25,
        GrowthPenalty(-0.1),
        GrowthPenalty(interval=np.inf),
        GrowthPenalty(interval=0.2, bounds={"x0": (0, 1)}),
        GrowthPenalty(bounds={"x0": (0, 1)}),
        GrowthPenalty(composition=1.0e308, interval=1.0e308),
    ],
)
def test_growth_config_validation(option):
    with pytest.raises(ValueError):
        BeamFeatRegressor(growth_penalty=option).fit(np.eye(3), np.arange(3))


def test_cost_uses_only_eligible_terms_and_unresolved_is_not_a_violation():
    X = np.arange(1, 11, dtype=float)
    nodes = [a, ratio, transform("reciprocal", transform("sign", a)), growth]
    Z = np.tile(X[:, None], (1, 4))
    costs, info = _growth_costs(
        GrowthPenalty(0.002, 0.003, {"x0": (1, 10), "x1": (-1, 1)}), nodes, [0, 1, 2], Z
    )
    np.testing.assert_allclose(costs, [0, 0.003, 0, 0])
    assert info[2]["interval_fraction"] is None
    assert Domain({"x0": (1, 2)}).enclose(b) == ("possible", None)
    with pytest.raises(ValueError, match="selector"):
        BeamFeatRegressor(selector=None, growth_penalty=GrowthPenalty(0.1)).fit(Z, X)


def test_penalty_uses_neither_validation_nor_certification_rows():
    X = np.random.default_rng(812).uniform(0.5, 1.5, (520, 2))
    y = np.exp(0.5 * X[:, 0] / X[:, 1])
    box = dict(x0=(0.1, 2.0), x1=(0.01, 2.0))
    cfg = GrowthPenalty(0.002, 0.003, box)
    proto = BeamFeatRegressor(
        max_depth=2, parsimony_holdout=0.4, equation_selection="backward", random_state=5
    )
    ctrl = clone(proto).fit(X, y)
    m = clone(proto).set_params(growth_penalty=cfg).fit(X, y)
    assert m.growth_penalties_ and any(r["cost"] > 0 for r in m.growth_penalties_)
    assert all(m.selection_report_[s["index"]]["screened"] for s in m.growth_penalties_)
    np.testing.assert_array_equal(ctrl.selection_result_.p_values, m.selection_result_.p_values)
    altered = X.copy()
    rows = np.concatenate([m.validation_indices_, m._certify_rows_])
    altered[rows] *= 1.02
    other = clone(m).fit(altered, y)
    assert other.growth_penalties_ == m.growth_penalties_
    np.testing.assert_array_equal(other.selection_result_.p_values, m.selection_result_.p_values)
    assert not np.intersect1d(m.validation_indices_, m._certify_rows_).size
    assert all(not r["kept"] or r["screened"] for r in m.selection_report_)
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(m)).predict(X), m.predict(X))


def test_named_contract_pipeline_and_serialization():
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame(np.random.default_rng(9).uniform(0.1, 2.0, (100, 2)), columns=["mass", "volume"])
    cfg = ExtrapolationPolicy("mask", input_bounds={"volume": (0.7, 1.4)}, output_bounds=(0, 1.9))
    m = BeamFeatRegressor(max_depth=1, extrapolation=cfg)
    m.fit(frame, frame.mass)
    assert m.extrapolation_report(frame).outside_input.sum() > 0
    with pytest.raises(ValueError, match="feature names"):
        m.predict(frame[["volume", "mass"]])
    assert clone(m).get_params() == m.get_params()
    assert pickle.loads(pickle.dumps(m)).extrapolation == cfg
    pipe = make_pipeline(StandardScaler(), BeamFeatRegressor(max_depth=1))
    cv = GridSearchCV(pipe, {"beamfeatregressor__growth_penalty": [None, GrowthPenalty(0.001)]}, cv=2)
    cv.fit(frame, frame.mass)
    assert cv.predict(frame).shape == (len(frame),)


def test_infinite_boundary_slopes_and_zero_weight_terms():
    # Vertical tangent of sqrt at 0 and overflowed slope of exp(709*x) at 1 stay infinite.
    X_exp = np.linspace(0.0, 0.01, 50)[:, None]
    m_exp, _, _ = fixed(transform("exp_scaled", a, 709.0), X=X_exp, y=np.exp(709.0 * X_exp[:, 0]))
    s_exp = m_exp.domain_report(X_exp, bounds={"x0": (0.0, 1.0)}).growth.sensitivities[0]
    assert math.isinf(s_exp.boundary) and math.isinf(s_exp.boundary_sd) and s_exp.boundary_count == 1
    X_sq = np.linspace(0.1, 1.0, 50)[:, None]
    m_sq, _, _ = fixed(transform("sqrt", a), X=X_sq, y=np.sqrt(X_sq[:, 0]))
    s_sq = m_sq.domain_report(X_sq, bounds={"x0": (0.0, 1.0)}).growth.sensitivities[0]
    assert math.isinf(s_sq.boundary) and math.isinf(s_sq.boundary_sd) and s_sq.boundary_count == 1
    # A zero-weight non-differentiable term does not poison another term's slope.
    m_mix, X_mix, _ = fixed(transform("sign", a), a, X=X_sq, y=2.0 * X_sq[:, 0])
    m_mix.coef_ = np.array([0.0, 2.0 * m_mix.scaler_.scale_[1]])
    s_mix = m_mix.domain_report(X_mix, bounds={"x0": (0.1, 1.0)}).growth.sensitivities[0]
    assert s_mix.boundary == pytest.approx(2.0)


def test_float64_enclosure_limits_and_six_variable_term_corners():
    X_tr = np.linspace(-1.0, 1.0, 50)[:, None]
    m_exp, _, _ = fixed(transform("exp", a), X=X_tr, y=np.exp(X_tr[:, 0]))
    r_705 = m_exp.domain_report(X_tr, bounds={"x0": (0.0, 705.0)})
    assert not r_705.growth.terms[0].exponents[0].overflow_possible
    assert r_705.growth.prediction_bounds is not None
    assert math.isfinite(r_705.growth.prediction_bounds[1])
    m_sq, _, _ = fixed(transform("square", a), X=X_tr, y=X_tr[:, 0] ** 2)
    r_over = m_sq.domain_report(X_tr, bounds={"x0": (1e200, 2e200)})
    assert r_over.growth.prediction_bounds is None and r_over.growth.terms[0].excursion_sd is None
    # Above 5 active inputs, full sensitivity still inspects each low-dimensional term's corners.
    rng = np.random.default_rng(77)
    X6 = rng.uniform(0.5, 1.5, (100, 6))
    nodes6 = [growth] + [leaf(f"x{i}") for i in range(2, 6)]
    m6, _, _ = fixed(*nodes6, X=X6, y=np.exp(0.5 * X6[:, 0] / X6[:, 1]) + X6[:, 2:].sum(axis=1))
    box6 = {"x0": (0.5, 1.5), "x1": (0.05, 1.5), **{f"x{i}": (0.5, 1.5) for i in range(2, 6)}}
    rep6 = m6.domain_report(X6, bounds=box6)
    term_slope = next(s.boundary for s in rep6.growth.terms[0].sensitivities if s.variable == "x1")
    full_slope = next(s.boundary for s in rep6.growth.sensitivities if s.variable == "x1")
    assert full_slope == pytest.approx(term_slope)


def test_undefined_exponential_does_not_hide_another_exponents_finite_shift():
    second = transform("exp_scaled", a, 2.0)
    m, X, _ = fixed(growth, second, policy=ExtrapolationPolicy("warn", max_exponent_shift=2.0))
    Q = np.array([[10.0, 0.0], [10.0, 1.0]])
    rep = m.extrapolation_report(Q)
    expected = 20.0 - m.exponent_maxima_[1]
    assert rep.exponent_shift[0] == pytest.approx(expected)
    assert rep.above_budget[0] and rep.undefined[0]


def test_scale_ratio_handles_large_intermediate_products():
    from beamfeat._sensitivity import _scale_ratio

    assert _scale_ratio(1e250, 1e100, 1e100) == pytest.approx(1e250)
    assert _scale_ratio(1e-250, 1e-100, 1e-100) == pytest.approx(1e-250)
    assert math.isinf(_scale_ratio(math.inf, 2.0, 3.0))


def test_default_extrapolation_policy_matches_warn_string():
    X = np.linspace(1.0, 3.0, 60)[:, None]
    y = np.log(X[:, 0])
    m, _, _ = fixed(transform("log", a), X=X, y=y)
    Q_undef = np.array([[-1.0], [2.0]])
    Q_far = np.array([[100.0], [2.0]])

    def capture(policy, Q):
        m.set_params(extrapolation=policy)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pred = m.predict(Q)
        return pred, [(w.category, str(w.message)) for w in caught]

    base_undef, base_undef_w = capture("warn", Q_undef)
    base_far, base_far_w = capture("warn", Q_far)
    assert base_undef_w == [(UserWarning, base_undef_w[0][1])] and "'log(x0)'" in base_undef_w[0][1]
    assert base_far_w == [(ExtrapolationWarning, base_far_w[0][1])] and "'log(x0)'" in base_far_w[0][1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError) as base_err:
            m.score(Q_undef, np.zeros(2))

    for equiv in (ExtrapolationPolicy(), ExtrapolationPolicy("warn")):
        pred_u, warn_u = capture(equiv, Q_undef)
        np.testing.assert_array_equal(pred_u, base_undef)
        assert warn_u == base_undef_w
        pred_f, warn_f = capture(equiv, Q_far)
        np.testing.assert_array_equal(pred_f, base_far)
        assert warn_f == base_far_w
        assert m.equation() == m.equation(note=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(ValueError) as err:
                m.score(Q_undef, np.zeros(2))
        assert str(err.value) == str(base_err.value)

    # Empty fitted model and invalid policy validation remain consistent.
    empty, _, y_empty = fixed(X=X, y=y)
    empty.set_params(extrapolation=ExtrapolationPolicy("warn"))
    np.testing.assert_allclose(empty.predict(Q_undef), np.full(2, y_empty.mean()))
    for invalid in (
        ExtrapolationPolicy("warn", input_bounds={}),
        ExtrapolationPolicy("warn", input_bounds={"missing": (0.0, 1.0)}),
    ):
        m.set_params(extrapolation=invalid)
        with pytest.raises(ValueError):
            m.predict(Q_far)
