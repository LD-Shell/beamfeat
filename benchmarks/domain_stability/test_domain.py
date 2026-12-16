"""Tests of interval witnesses, reporting and separation of fitting rows."""

import gzip
import json
import math

import numpy as np
import pytest
from _domain import CLEAR, POSSIBLE, VIOLATION, Domain, expanded
from pilot import OPS, ROOT, Pilot, simulated
from proximity import describe, distance, guard_examples, nearest_roots

from beamfeat import BeamFeatRegressor, Evaluator, combine, leaf, transform

x, y = leaf("x"), leaf("y")


def reciprocal(expr):
    return transform("reciprocal", expr)


@pytest.mark.parametrize(
    ("node", "bounds", "status"),
    [
        (reciprocal(x), (1, 100), CLEAR),
        (reciprocal(x), (-1, 1), VIOLATION),
        (transform("inv_shift", x, 5), (0, 10), CLEAR),
        (transform("inv_shift", x, -1), (1, 10), VIOLATION),
        (reciprocal(transform("square", x)), (0.1, 100), CLEAR),
        (reciprocal(transform("cos", x)), (-1, 1), CLEAR),
        (reciprocal(transform("cos", x)), (-2, 2), VIOLATION),
        (reciprocal(transform("cos_scaled", x, 0.72)), (-2, 2), CLEAR),
        (reciprocal(transform("cos_scaled", x, 0.72)), (-2.2, 2.2), VIOLATION),
        (transform("cos_scaled", x, 0.72), (-10, 10), CLEAR),
        (reciprocal(transform("sin_scaled", x, -2.1)), (0.2, 7), VIOLATION),
        (transform("log_shift", x, 2), (-2, 1), VIOLATION),
        (transform("log_shift", x, 2), (-1.9, 1), CLEAR),
        (transform("sqrt", x), (0, 10), CLEAR),
        (transform("sqrt", x), (-1, 5), VIOLATION),
        (transform("pow", x, -1.4), (0, 1), VIOLATION),
        (transform("pow", x, 1 / 3), (0, 1), VIOLATION),
        (transform("pow", x, -1.4), (0.01, 1), CLEAR),
        (transform("inv_shift", transform("square", x), 1), (-12, 10), CLEAR),
        (transform("sign", x), (-1, 1), POSSIBLE),
        (transform("exp", x), (0, 950), POSSIBLE),
    ],
)
def test_boundaries(node, bounds, status):
    guard = Domain({"x": bounds})
    assert guard.check(node) == status
    size = len(guard.cache)
    assert guard.check(node) == status and len(guard.cache) == size


def test_contained_root_with_equal_endpoint_signs():
    denominator = transform("cos_scaled", x, 0.72)
    expr = combine("div", y, denominator)
    assert np.cos(0.72 * 2.2) < 0 and np.cos(-0.72 * 2.2) < 0
    assert Domain(dict(x=(-2.2, 2.2), y=(0, 1))).check(expr, refine=False) == VIOLATION
    assert Domain(dict(x=(-2.0, 2.0), y=(0, 1))).check(expr) == CLEAR
    assert Domain(dict(x=(-2.2, 2.2), y=(0, 1))).check(combine("mul", y, denominator)) == CLEAR


def test_unresolved_dependency_is_not_a_witness():
    # x² - x + 1 is positive. Bounds on x and x² separately admit zero.
    difference = combine("sub", transform("square", x), x)
    expression = transform("inv_shift", difference, 1.0)
    assert Domain(dict(x=(-10, 10))).check(expression) == POSSIBLE
    assert Domain(dict(x=(0, 1))).check(expression, refine=False) == POSSIBLE
    assert Domain(dict(x=(0, 1))).check(expression) == CLEAR


def test_true_pole_outside_required_range():
    node = transform("inv_shift", x, -2.45)
    box = dict(x=(0.2, 2.35))
    assert Domain(box).check(node) == CLEAR
    assert Domain(expanded(box)).check(node) == VIOLATION
    for bad in [(math.nan, 2), (1, math.inf), (2, 1)]:
        with pytest.raises(ValueError):
            Domain(dict(x=bad))


def test_distance_is_unit_invariant_and_degenerate_case_has_no_scale():
    assert distance(-2, 2, 2 / math.sqrt(3), math.pi / 1.44) == pytest.approx(0.15733, abs=1e-4)
    assert distance(-2, 2, 0, 2.1) is None
    assert distance(-2, 2, 1, 0) == 0
    assert distance(10, 30, 4, 35) == distance(123, 323, 40, 373)
    assert nearest_roots("sin", 1, -0.2, 0.2) == pytest.approx((-math.pi, 0, math.pi))
    assert nearest_roots("cos_scaled", -0.72, -2, 2) == pytest.approx((-math.pi / 1.44, math.pi / 1.44))
    rows = list(guard_examples())
    for original, scaled in zip(rows[:9], rows[9:], strict=True):
        assert original["distance"] == pytest.approx(scaled["distance"])
        assert original["admissible"] == scaled["admissible"]
    assert [r["admissible"] for r in rows[3:6]] == [False, False, True]


def test_composite_argument_uses_its_own_scale():
    data = Evaluator(dict(x=np.arange(1.0, 6.0), y=np.array([0.0, 0.0, 1.0, 1.0, 2.0])))
    node = reciprocal(combine("sub", x, y))
    (row,) = describe(node, data)
    assert not row["direct"]
    assert row["distance"] == pytest.approx(1 / np.std([1, 2, 2, 3, 3]))


def test_search_box_does_not_read_screening_rows():
    samples, _ = simulated("product", 2)
    X, y = samples[0]

    def fit(X, y):
        model = Pilot(random_state=2, fitted_ops=OPS)
        model.arm = "D"
        return model.fit(X, y)

    first = fit(X, y)
    screen = first._holdout_rows_
    assert len(screen) > 0
    U = X.copy()
    U[screen, :] += 3
    v = y.copy()
    v[screen] *= -1
    second = fit(U, v)
    assert first.original == second.original
    assert (first.removed, first.charged, first.uncertain) == (
        second.removed,
        second.charged,
        second.uncertain,
    )


def test_pilot_keeps_plain_fit_and_filters_only_the_shortlist():
    parts, box = simulated("near_pole", 0)
    X, y = parts[0]
    baseline = BeamFeatRegressor(random_state=0, fitted_ops=OPS).fit(X, y)
    for arm in "ABCD":
        m = Pilot(random_state=0, fitted_ops=OPS)
        m.arm = arm
        m.required = box
        m.fit(X, y)
        assert m.search_result_.nodes == baseline.search_result_.nodes
        assert set(m.features_).isdisjoint(m.removed)
        if arm == "A":
            np.testing.assert_array_equal(m.predict(parts[1][0]), baseline.predict(parts[1][0]))
        if arm in "AC":
            np.testing.assert_array_equal(m.selection_result_.p_values, baseline.selection_result_.p_values)


def test_paired_archive_and_small_sample_scope():
    with gzip.open(ROOT / "paired.jsonl.gz", "rt") as f:
        rows = list(map(json.loads, f))
    assert len(rows) == 116
    for row in rows:
        fits = row["fits"]
        assert len({a["allocation"] for a in fits.values()}) == 1
        assert len({a["original"] for a in fits.values()}) == 1
        assert fits["A"]["screen"] == fits["C"]["screen"]
        assert fits["B"]["screen"] == fits["D"]["screen"]
        for fit in fits.values():
            if not fit["held_out"]:
                assert not fit["controlled"]
            elif fit["rejected"]:
                assert fit["controlled"]
