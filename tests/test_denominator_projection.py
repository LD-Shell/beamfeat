"""Compare the projected least-squares loss to the original full solve."""

import itertools

import numpy as np
import pytest

from beamfeat._whole_equation import _DenominatorScan


@pytest.mark.parametrize("n_inputs", [1, 2, 3, 4])
@pytest.mark.parametrize("factor", [False, True])
def test_projected_scan(n_inputs, factor):
    rng = np.random.default_rng(843)
    x = rng.uniform(.8, 2.5, (400, n_inputs))
    f = rng.uniform(.3, 2.3, len(x)) if factor else np.ones(len(x))
    y = rng.normal(size=len(f))
    scan = _DenominatorScan(x, f, y)
    assert scan._basis is not None
    cols = scan.monomials.T
    for i, m in enumerate(cols):
        q = m + 1.28
        assert scan.loss(q, i) == pytest.approx(scan.loss(q), rel=1e-10)
    for (i, a), (j, b) in itertools.combinations(enumerate(cols), 2):
        for sign in (1, -1):
            q = a + sign * b
            assert scan.loss(q, j) == pytest.approx(scan.loss(q), rel=1e-10)


@pytest.mark.parametrize("kind", ["wide", "dependent", "exact"])
def test_full_solve_for_ambiguous_cases(kind):
    rng = np.random.default_rng(744)
    x = rng.uniform(1, 4, (24 if kind == "wide" else 400, 3))
    if kind == "dependent":
        x[:, 1] = x[:, 0]
    y = x[:, 1]**2 if kind == "exact" else rng.normal(size=len(x))
    scan = _DenominatorScan(x, np.ones(len(x)), y)
    assert scan._basis is None
    assert scan.loss(x[:, 0] + 1, 0) == scan.loss(x[:, 0] + 1)


@pytest.mark.parametrize("n_rows, low, high, denominator", [
    (120, 0.9, 1.1, lambda x: x**2 - 3), (64, 88.0, 112.0, lambda x: x**2 - 27500), (128, 88.0, 112.0, lambda x: x**2 - 7000),
])
def test_narrow_inputs_leave_little_beside_the_polynomial(n_rows, low, high, denominator):
    """Over a narrow range the quotients nearly repeat the polynomial, where the normal equations lose digits."""
    rng = np.random.default_rng(0)
    x, y = np.linspace(low, high, n_rows), rng.normal(size=n_rows)
    scan = _DenominatorScan(x[:, None], np.ones(n_rows), y)
    q = denominator(x)
    values = [scan.loss(q, 1), *scan.losses(np.stack([q, q - 1.0]), 1)]
    exact = []
    for d in (q, q, q - 1.0):
        # Legendre polynomials of the centred input span the same space, well conditioned.
        u = (2 * x - low - high) / (high - low)
        powers = np.polynomial.legendre.legvander(u, 3)
        design = np.hstack([powers, powers / d[:, None]])
        design /= np.linalg.norm(design, axis=0)
        left, singular, _ = np.linalg.svd(design, full_matrices=False)
        left = left[:, singular > 1e-12 * singular[0]]
        exact.append(float(np.sum((y - left @ (left.T @ y)) ** 2)))
    np.testing.assert_allclose(values, exact, rtol=2e-3)
