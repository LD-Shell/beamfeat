"""Post-fit domain reports use the same feature trees as prediction."""

import math
import pickle
import sys

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from beamfeat import BeamFeatRegressor, DomainReport, combine, leaf, transform
from beamfeat.domain import _report

x, y = leaf("x0"), leaf("x1")


class FixedSearch(BeamFeatRegressor):
    """Exercise the full fit and prediction paths with a known shortlist."""

    def _search(self, *args):
        return self.shortlist


def known_fit(data, *features):
    m = FixedSearch(selector=None)
    m.shortlist = list(features)
    return m.fit(data, np.asarray(data)[:, 0])


def reference():
    return np.column_stack((np.linspace(1, 2, 500), np.linspace(-2, 2, 500)))


def cosine(scale=0.72):
    return combine("div", x, transform("cos_scaled", y, scale))


def test_cosine_reports_both_poles_and_separates_the_input_box():
    X = reference()
    model = known_fit(X, cosine())
    symbolic = model.domain_report()
    assert isinstance(symbolic, DomainReport)
    assert symbolic.equation == model.equation()
    (rule,) = symbolic.restrictions
    assert rule.condition == "cos(0.72*x1) != 0"
    assert rule.operand == "x1"
    assert rule.observed_range is rule.distance is rule.sd is rule.distance_sd is None
    assert not rule.boundaries and symbolic.status is None
    pole = math.pi / 1.44
    report = model.domain_report(X)
    assert report.status is None and not report.bounds
    (entry,) = report.restrictions
    assert entry.observed_range == (-2, 2)
    assert entry.boundaries == pytest.approx((-pole, pole))
    assert entry.distance == pytest.approx(pole - 2)
    assert entry.distance_sd == pytest.approx((pole - 2) / X[:, 1].std())
    assert "0.15701 SD" in str(report)
    assert model.domain_report(X, bounds={"x1": (-2, 2)}).status == "clear"
    for rows in (None, X):
        checked = model.domain_report(rows, bounds={"x1": (-2.2, 2.2)})
        assert checked.status == "violation"
        assert checked.restrictions[0].boundaries == pytest.approx((-pole, pole))
        assert "violation" in str(checked)
    # These bounds include several roots with no change of sign at the endpoints.
    assert model.domain_report(bounds={"x1": (-10, 10)}).status == "violation"


def test_real_fit_uses_named_columns_and_no_new_estimator_parameter():
    pd = pytest.importorskip("pandas")
    X = pd.DataFrame(np.random.default_rng(19).uniform(1, 4, (250, 2)), columns=["mass", "volume"])
    model = BeamFeatRegressor(max_depth=1, random_state=2).fit(X, X.mass / X.volume)
    report = model.domain_report(X, bounds={"volume": [1, 100]})
    assert report.status == "clear"
    (item,) = report.restrictions
    assert item.condition == "volume != 0"
    assert item.distance == X.volume.min()
    assert item.sd == pytest.approx(X.volume.std(ddof=0))
    with pytest.raises(ValueError, match="feature names"):
        model.domain_report(X[["volume", "mass"]])
    with pytest.raises(ValueError, match="Unknown input"):
        model.domain_report(bounds={"x1": (1, 100)})
    assert "bounds" not in model.get_params()
    with pytest.raises(NotFittedError):
        clone(model).domain_report()


def test_repeated_calls_round_trip_and_refit_have_no_state():
    X = reference()
    model = known_fit(X, cosine())
    before = model.predict(X)
    saved = pickle.dumps(model)
    report = model.domain_report(X, bounds={"x1": (-3, 3)})
    assert pickle.dumps(model) == saved
    assert pickle.loads(pickle.dumps(report)) == report
    restored = pickle.loads(saved)
    assert restored.domain_report(X, bounds={"x1": (-3, 3)}) == report
    np.testing.assert_array_equal(before, restored.predict(X))
    model.shortlist = [x]
    model.fit(X, X[:, 0])
    assert not model.domain_report().restrictions
    assert "No domain restrictions" in str(model.domain_report())


def test_empty_model_and_invalid_reference():
    X = reference()
    model = BeamFeatRegressor().fit(X, np.ones(len(X)))
    report = model.domain_report(X)
    assert not report.restrictions and "no feature selected" in report.equation
    with pytest.raises(ValueError, match="features"):
        model.domain_report(X[:, :1])
    bad = X.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        model.domain_report(bad)


@pytest.mark.parametrize(
    "bad",
    [
        {},
        [],
        {"typo": (0, 1)},
        {"x0": 5},
        {"x0": (1,)},
        {"x0": [1, 2, 3]},
        {"x0": (1, -1)},
        {"x0": (True, 1)},
        {"x0": ("1", 2)},
        {"x0": (1, np.inf)},
        {"x0": (np.nan, 2)},
    ],
)
def test_rejects_bad_bounds(bad):
    model = known_fit(reference(), cosine())
    with pytest.raises(ValueError):
        model.domain_report(bounds=bad)


def test_requires_interval_dependency_only_for_box(monkeypatch):
    model = known_fit(reference(), cosine())
    monkeypatch.delitem(sys.modules, "beamfeat._interval", raising=False)
    monkeypatch.setitem(sys.modules, "mpmath", None)
    assert model.domain_report(reference()).restrictions
    with pytest.raises(ImportError, match="display"):
        model.domain_report(bounds={"x1": (-1, 1)})


@pytest.mark.parametrize(
    ("node", "expected"),
    [
        (combine("mul", x, transform("cos_scaled", y, 0.72)), None),
        (transform("sin", y), None),
        (transform("reciprocal", y), "x1 != 0"),
        (transform("inv_shift", y, -1.23456789012), "x1 != 1.23456789012"),
        (transform("log_shift", y, 2.5), "x1 > -2.5"),
        (transform("log", x), "x0 > 0"),
        (transform("sqrt", x), "x0 >= 0"),
        (transform("pow", x, -1.5), "x0 > 0"),
        (transform("pow", x, 1.2345), "x0 >= 0"),
    ],
)
def test_supported_operations(node, expected):
    report = _report(node.name, [node], ["x0", "x1"], None, None)
    assert [r.condition for r in report.restrictions] == ([] if expected is None else [expected])


def test_input_units_do_not_change_the_standardized_gap():
    original = reference()
    scaled = original.copy()
    scaled[:, 1] *= 100
    a = known_fit(original, cosine()).domain_report(original).restrictions[0]
    b = known_fit(scaled, cosine(0.72 / 100)).domain_report(scaled).restrictions[0]
    assert b.distance == pytest.approx(100 * a.distance)
    assert b.distance_sd == pytest.approx(a.distance_sd)
    assert b.boundaries == pytest.approx(np.multiply(a.boundaries, 100))
    constant = scaled.copy()
    constant[:, 1] = 1
    item = known_fit(original, cosine()).domain_report(constant).restrictions[0]
    assert item.sd == 0 and item.distance_sd is None
    assert "SD unavailable" in str(item)


def test_derived_distance_is_measured_on_each_row_before_taking_the_range():
    X = np.array([[1.0, 0.0], [3.0, 1.0], [5.0, 3.0], [6.0, 3.0]])
    difference = combine("sub", x, y)
    model = known_fit(X, transform("reciprocal", difference))
    report = model.domain_report(X, bounds={"x0": (1, 6), "x1": (0, 3)})
    (item,) = report.restrictions
    assert item.observed_range == (1, 3)
    assert item.sd == pytest.approx(np.std([1, 2, 2, 3]))
    assert item.distance == 1
    # The explicitly requested rectangle contains x0 == x1 despite the paired data.
    assert report.status == "violation"
    assert model.domain_report(X, bounds={"x0": (1, 6)}).status == "possible"


def test_nested_divisor_repeated_terms_and_missing_bounds():
    den = combine("mul", x, transform("cos_scaled", y, 0.72))
    node = transform("reciprocal", den)
    report = _report(node.name, [node, cosine()], ["x0", "x1"], reference(), {"x1": (-2.2, 2.2)})
    assert len(report.restrictions) == 2
    assert {r.status for r in report.restrictions} == {"possible", "violation"}
    assert report.status == "violation"


def test_stable_positive_denominator_and_unresolved_dependency():
    square = transform("square", x)
    box = {"x0": (-10, 10)}
    positive = transform("inv_shift", square, 1)
    assert _report("", [positive], ["x0"], None, box).status == "clear"
    quadratic = transform("inv_shift", combine("sub", square, x), 1)
    # The old single bisection left this strictly positive quadratic unresolved.
    assert _report("", [quadratic], ["x0"], None, box).status == "clear"
    # With a minimum only one float above zero the bounded refinement
    # still cannot certify the sign, and must not invent a pole.
    near = transform("inv_shift", combine("sub", square, x), math.nextafter(0.25, 1.0))
    unknown = _report("", [near], ["x0"], None, box)
    assert unknown.status == "possible"
    assert "could not be resolved" in str(unknown)
    assert _report("", [quadratic], ["x0"], None, {"x0": (0, 1)}).status == "clear"


def test_reference_rows_and_continuous_interval_are_different_questions():
    model = known_fit(reference(), transform("reciprocal", x))
    data = np.array([[-1.0, 0.0], [1.0, 0.0]])
    report = model.domain_report(data, bounds={"x0": (-1, 1)})
    (rule,) = report.restrictions
    assert report.status == "violation"
    assert rule.n_violations == 0 and rule.distance == 0
    assert "No reference row violates" in str(report)
    with_zero = model.domain_report(np.vstack([data, [0, 1]]))
    assert with_zero.restrictions[0].n_violations == 1
    assert with_zero.status is None
    assert "Reference rows violating" in str(with_zero)


def test_invalid_nested_operand_does_not_silently_drop_rows():
    node = transform("reciprocal", transform("log", x))
    data = np.array([[-2.0], [0.0], [2.0]])
    report = _report("", [node], ["x0"], data, {"x0": (0, 2)})
    log, divisor = report.restrictions
    assert log.n_violations == 2 and log.status == "violation"
    assert divisor.observed_range is divisor.n_violations is None


@pytest.mark.parametrize(("side", "expected"), [(-2, "violation"), (-1, "clear"), (0, "clear")])
def test_unscaled_cosine_recognizes_interior_zeros(side, expected):
    expr = transform("reciprocal", transform("cos", x))
    assert _report("", [expr], ["x0"], None, {"x0": (side, -side)}).status == expected


@pytest.mark.parametrize(
    ("expr", "low", "high", "status"),
    [
        (transform("inv_shift", x, 5), 0, 10, "clear"),
        (transform("inv_shift", x, -1), 1, 10, "violation"),
        (transform("log_shift", x, 5), -5, 1, "violation"),
        (transform("sqrt", x), 0, 5, "clear"),
        (transform("sqrt", x), -0.01, 5, "violation"),
        (transform("pow", x, -1.5), 0, 1, "violation"),
        (transform("reciprocal", transform("sin_scaled", x, -2.1)), 0.2, 7, "violation"),
        (transform("reciprocal", transform("square", x)), 1, 100, "clear"),
        (transform("reciprocal", transform("square", x)), -1, 100, "violation"),
        (transform("reciprocal", transform("sign", x)), -1, 1, "possible"),
        (transform("log", transform("exp", x)), 0, 900, "possible"),
        (transform("sqrt", combine("mul", x, transform("cube", x))), 1, 2, "clear"),
        (transform("reciprocal", combine("add", x, transform("cube", x))), 1, 2, "clear"),
    ],
)
def test_special_domains(expr, low, high, status):
    report = _report("", [expr], ["x0"], None, {"x0": (low, high)})
    assert report.status == status


@pytest.mark.parametrize("scale", [1e-250, 1e250])
def test_standard_deviation_uses_stable_scale(scale):
    report = _report(
        "", [transform("reciprocal", x)], ["x0"], np.array([[scale], [2 * scale], [3 * scale]]), None
    )
    (item,) = report.restrictions
    assert item.distance_sd == pytest.approx(math.sqrt(1.5))


def test_scale_is_measured_before_sine_application():
    node = combine("div", x, transform("sin_scaled", y, -1.75))
    data = np.column_stack([np.ones(5), np.linspace(0.1, 1.4, 5)])
    (item,) = _report("", [node], ["x0", "x1"], data, {"x1": (0.1, 1.4)}).restrictions
    assert item.boundaries == pytest.approx((0, math.pi / 1.75))
    assert item.observed_range == (0.1, 1.4)
    assert item.distance_sd == pytest.approx(0.1 / data[:, 1].std())


@pytest.mark.parametrize(
    ("operand", "expected"),
    [
        (combine("div", x, y), "clear"),
        (transform("sqrt", x), "clear"),
        (transform("abs", y), "clear"),
        (transform("exp_scaled", x, -0.5), "clear"),
        (transform("inv_shift", x, -5), "violation"),
        (transform("log_shift", x, -0.5), "violation"),
        (transform("log", combine("div", x, y)), "violation"),
        (combine("add", transform("sign", x), transform("sqrt", y)), "possible"),
    ],
)
def test_domain_of_a_nested_logarithm(operand, expected):
    expr = transform("log", operand)
    box = {"x0": (1, 4), "x1": (1, 4)}
    report = _report("", [expr], list(box), None, box)
    assert report.status == expected
    assert report.restrictions[-1].status == expected


def test_periodic_root_near_an_endpoint_uses_the_stored_frequency():
    pole = math.pi / 1.44
    below = np.nextafter(pole, 0.0)
    above = np.nextafter(pole, math.inf)
    model = known_fit(reference(), cosine())
    assert model.domain_report(bounds={"x1": (-1, below)}).status == "clear"
    assert model.domain_report(bounds={"x1": (-1, above)}).status == "violation"


def test_uncertain_phases_do_not_prove_a_root():
    from mpmath import iv

    from beamfeat._interval import contains_root

    assert not contains_root("sin", [iv.mpf([-1, 1]), iv.mpf([-0.5, 0.5])])
    assert not contains_root("sin", [iv.mpf(1e16), iv.mpf(1e17)])
    assert not contains_root("cos", [iv.mpf(-1), iv.mpf(1)])
    values = np.array([[1.0, 1e16], [1.0, 1e17]])
    (item,) = known_fit(reference(), cosine()).domain_report(values).restrictions
    assert item.boundaries == () and item.distance_sd is None


@pytest.mark.parametrize(
    ("exponent", "bad_rows", "condition", "lower"),
    [
        (1 / 3, 1, "x0 >= 0", 0.0),
        (-1.5, 2, "x0 > 0", 1.0),
        (-2, 1, "x0 != 0", 1.0),
        (4, 0, None, -1.0),
    ],
)
def test_power_conditions_follow_prediction(exponent, bad_rows, condition, lower):
    model = known_fit(reference(), transform("pow", x, exponent))
    inputs = np.array([[-1.0, 1.0], [0.0, 1.0], [1.0, 1.0]])
    report = model.domain_report(inputs, bounds={"x0": (-1, 1)})
    assert [r.condition for r in report.restrictions] == ([condition] if condition else [])
    assert sum(r.n_violations for r in report.restrictions) == bad_rows
    assert np.count_nonzero(~np.isfinite(model.predict(inputs))) == bad_rows
    usable = inputs[inputs[:, 0] >= lower]
    checked = model.domain_report(usable, bounds={"x0": (lower, 1)})
    assert checked.status == "clear"
    assert not any(r.n_violations for r in checked.restrictions)


def test_nested_positive_power_keeps_zero_as_a_pole_only_in_a_divisor():
    power = transform("pow", x, 1 / 3)
    box = {"x0": (0, 1)}
    assert _report("", [power], ["x0"], None, box).status == "clear"
    for expr in [transform("log", power), transform("reciprocal", power)]:
        assert _report("", [expr], ["x0"], None, box).status == "violation"
    log_fourth = transform("log", transform("pow", x, 4))
    assert _report("", [log_fourth], ["x0"], None, {"x0": (-2, -1)}).status == "clear"


def test_six_variable_denominators_and_priority_refinement():
    vars6 = [leaf(f"x{i}") for i in range(6)]
    total = vars6[0]
    for v in vars6[1:]:
        total = combine("add", total, v)
    box = {f"x{i}": (-1.0, 1.0) for i in range(6)}
    assert _report("", [transform("reciprocal", total)], list(box), None, box).status == "violation"
    assert _report("", [transform("log", total)], list(box), None, box).status == "violation"
    # Repeated x0 is prioritized over five linear single-occurrence variables.
    quad = combine("sub", transform("square", vars6[0]), vars6[0])
    summed = quad
    for v in vars6[1:]:
        summed = combine("add", summed, v)
    pos_box = {"x0": (-10.0, 10.0), **{f"x{i}": (0.0, 1.0) for i in range(1, 6)}}
    assert _report("", [transform("inv_shift", summed, 1.0)], list(pos_box), None, pos_box).status == "clear"


def test_global_mpmath_precision_and_float64_underflow_do_not_corrupt_report():
    from mpmath import iv

    expr = transform("log", transform("square", x))
    assert _report("", [expr], ["x0"], None, {"x0": (1e-200, 2e-200)}).status == "possible"
    model = known_fit(reference(), transform("square", x))
    baseline = model.domain_report(reference(), bounds={"x0": (1.0, 2.0)}).growth.prediction_bounds
    previous = iv.prec
    try:
        iv.dps = 2
        degraded = model.domain_report(reference(), bounds={"x0": (1.0, 2.0)}).growth.prediction_bounds
    finally:
        iv.prec = previous
    assert degraded == baseline
