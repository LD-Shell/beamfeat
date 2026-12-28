"""Use one stream without changing either selector's individual budget."""

import numpy as np
import pytest

import beamfeat.selection as sel


@pytest.mark.parametrize("n, p, k", [(50, 11, 1), (127, 32, 4), (500, 50, 7), (101, 5, 2)])
@pytest.mark.parametrize("case", ["continuous", "discrete", "constant", "aliased"])
def test_paired_dispatch_equals_two_screens(n, p, k, case, monkeypatch):
    rng = np.random.default_rng(267)
    x = rng.normal(size=(n, p))
    z = rng.normal(size=(n, k))
    if case == "discrete":
        x[:] = np.rint(x)
        z[:] = np.rint(z)
    if case == "aliased" and k > 1:
        z[:, 1:] = z[:, :1]
    y = z[:, 0] + rng.normal(size=n) if case != "constant" else np.ones(n)
    options = dict(random_state=95, correction="by", auto_permutations=False)
    ordinary = sel.PermutationSelector(n_permutations=283, **options)
    conditional = sel._ConditionalPermutationSelector(n_permutations=413, **options)
    expected = ordinary.select(x, y), conditional.select(z, y)
    # Force the wide-marginal and the multi-block conditional branches.
    if n == 127:
        monkeypatch.setattr(sel, "_MARGINAL_ELEMENTS", 4096)
        monkeypatch.setattr(sel, "_BLOCK_ELEMENTS", 1300)
    actual = sel._paired_select(ordinary, x, conditional, z, y)
    for a, b in zip(expected, actual):
        for key in ("selected", "p_values", "q_values", "statistics", "threshold", "warnings_raised"):
            np.testing.assert_array_equal(getattr(a, key), getattr(b, key), err_msg=key)


def test_selector_subclass_dispatch():
    class Recorder(sel.PermutationSelector):
        calls = 0

        def select(self, *args):
            self.calls += 1
            return super().select(*args)

    n = 50
    x = np.arange(n, dtype=float)[:, None]
    ordinary = Recorder(n_permutations=211)
    test = sel._ConditionalPermutationSelector(n_permutations=211)
    sel._paired_select(ordinary, x, test, x, x[:, 0] ** 2)
    assert ordinary.calls == 1
