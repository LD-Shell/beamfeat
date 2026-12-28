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
