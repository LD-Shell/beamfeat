"""Permutation batches preserve the fixed-seed reference and selection decisions."""

import numpy as np
import pytest

import beamfeat.selection as selection


@pytest.mark.parametrize("dtype", [np.float64, np.int64])
def test_batched_permutations_are_repeated_single_shuffles(dtype):
    values = np.arange(37, dtype=dtype)
    rng = np.random.default_rng(42)
    expected = np.array([rng.permutation(values) for _ in range(19)])
    batches = list(selection._permutation_batches(values, 19, np.random.default_rng(42), limit=4 * len(values)))
    assert [len(a) for a in batches] == [4, 4, 4, 4, 3]
    np.testing.assert_array_equal(np.vstack(batches), expected)
    np.testing.assert_array_equal(values, np.arange(37))


@pytest.mark.parametrize("classes", [2, 3, 7, 20])
def test_batched_eta_matches_reference(classes):
    rng = np.random.default_rng(509)
    x = rng.integers(-2, 3, size=(219, 12)).astype(float)
    x[:, 1] = 0.0
    y = np.arange(len(x)) % classes
    z = selection._standardise(x)
    stat = selection.PermutationSelector._classification_stat
    target = stat(z, y, classes) * (1 - 1e-12)
    ref = np.sum([stat(z, rng.permutation(y), classes) >= target for _ in range(607)], axis=0)
    rng = np.random.default_rng(509)
    rng.integers(-2, 3, size=x.shape)
    np.testing.assert_array_equal(selection._class_exceedances(z, y, target, 607, rng), ref)


def test_conditional_blocks_do_not_change_tests(monkeypatch):
    rng = np.random.default_rng(43)
    x = rng.normal(size=(127, 6))
    x[:, 1] = x[:, 0]
    y = x[:, 4] + rng.normal(size=len(x))
    test = selection._ConditionalPermutationSelector(n_permutations=509, random_state=4)
    joint = test.select(x, y)
    monkeypatch.setattr(selection, "_BLOCK_ELEMENTS", 10)
    serial = test.select(x, y)
    np.testing.assert_array_equal(joint.p_values, serial.p_values)
    assert joint.p_values[0] == joint.p_values[1] == 1.0
    assert serial.warnings_raised == joint.warnings_raised


@pytest.mark.parametrize("case", ["ordinary", "ties", "high_leverage", "almost_collinear"])
def test_single_projection_matches_two_pass_hc3(case):
    rng = np.random.default_rng(532)
    x = rng.integers(-1, 2, size=(103, 4)).astype(float)
    y = rng.integers(-1, 2, size=len(x)).astype(float)
    if case == "ordinary":
        x += rng.normal(size=x.shape)
    if case == "high_leverage":
        x[:, 0] = 0
        x[0, 0] = 1
    if case == "almost_collinear":
        x[:, 1] = x[:, 0] + rng.normal(scale=1e-8, size=len(x))
    x = selection._standardise(x)
    basis = selection._orthonormal_basis(np.column_stack((np.ones(len(x)), x[:, 1:])))
    direction = selection._residual(basis, x[:, 0])
    direction /= np.linalg.norm(direction)
    weights = selection._hc3_weights(basis, direction)
    full = np.column_stack((basis, direction))
    residual = selection._residual(basis, y)
    order = list(selection._permutation_batches(np.arange(len(x)), 400, rng))
    rows = np.vstack([residual[part] for part in order])
    # Compare equal, reversed, near-zero, and random draws in each batch.
    rows[:4] = [residual, -residual, np.zeros_like(y), residual * (1 + 1e-13)]
    reference = selection._studentised(rows, basis, direction, weights)
    for observed in [0.0, reference[0], reference[8], 1.5, np.inf]:
        expected = np.count_nonzero(reference >= observed * (1.0 - 1e-12))
        assert selection._null_exceedances(rows, full, weights, observed) == expected
