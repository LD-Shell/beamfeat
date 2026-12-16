"""Protect the paired design and compare the runner with the public estimator."""

import pickle
from collections import Counter
from itertools import product

import numpy as np
import pytest
import sympy as sp
from fresh_laws import FAMILIES, SIZES, STRENGTHS, WIDTHS, data, jobs, law, profile_cell
from run_path import ARMS, fit, key, tasks, validation
from sklearn.base import clone

from beamfeat import BeamFeatRegressor

from design import FAMILIES as PREVIOUS  # isort: skip


def toy():
    rng = np.random.default_rng(775)
    X = rng.uniform(0.6, 1.9, (180, 6))
    y = X[:, 0] * X[:, 1] + X[:, 2] + rng.normal(0, 0.5, size=len(X))
    return X, y


def test_repetitions_and_balanced_profiles():
    assert set(FAMILIES).isdisjoint(name for names in PREVIOUS.values() for name in names)
    cells = list(jobs("fresh"))
    assert len(cells) == len(set(map(key, cells))) == 864
    assert Counter(j["strength"] for j in cells) == dict.fromkeys(STRENGTHS, 288)
    assert sum(j["correlated"] for j in cells) == 432
    profiles = Counter((j["family"], j["n"], j["p"]) for j in cells if profile_cell(j))
    assert profiles == Counter(product(FAMILIES, SIZES, WIDTHS))
    assert [len(list(tasks(m))) for m in ("raw", "profile", "repeat")] == [1008, 480, 96]


def test_calibration_and_splits():
    cases = list(jobs("fresh"))
    X, y, Xt, yt, seed, _, _ = data(cases[0])
    U, v, Ut, vt, other, _, _ = data(cases[1])
    assert seed != other
    assert set(map(tuple, X)).isdisjoint(map(tuple, Xt))
    assert len(X) == len(Xt) == cases[0]["n"]
    assert dict(zip(map(tuple, np.vstack((X, Xt))), np.r_[y, yt])) == dict(
        zip(map(tuple, np.vstack((U, Ut))), np.r_[v, vt])
    )
    np.testing.assert_array_equal(X, data(cases[0])[0])
    for name in FAMILIES:
        _, _, sd = law(name, "sparse")
        assert sd > 0
        for strength, ratio in (("weak", 0.1), ("strong", 1.0)):
            terms, _, _ = law(name, strength)

            sample = np.random.default_rng(63098).uniform(0.5, 2, (6, 32000))
            for term in terms[-2:]:
                out = sp.lambdify(sp.symbols("x0:6", real=True), term, "numpy")(*sample)
                assert np.std(out) / sd == pytest.approx(ratio, rel=0.025)


def test_public_equivalence_and_replay():
    X, y = toy()
    cache = {}
    fitted = {m: fit(m, X, y, 7, cache) for m in ARMS}
    assert len(cache) == 4
    small = fitted["P"]
    public = BeamFeatRegressor(
        random_state=7, node_penalty=0.0001, beam_penalty=0.002, equation_selection="path"
    )
    result = clone(public).fit(X, y)
    assert result.get_params() == small.get_params()
    assert result.formulas() == small.formulas()
    assert result.equation_validation_ == small.equation_validation_
    assert small.fdr_scope_ == result.fdr_scope_
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(small)).predict(X), result.predict(X))
    for reserve, path, backward in ("BCD", "QPH"):
        a, b, c = [fitted[m] for m in (reserve, path, backward)]
        assert a.equation_validation_ is None
        assert validation(b)["path"] == validation(c)["path"]
        assert len(b.features_) <= len(a.features_)
        assert set(b.features_) <= set(a.features_)
        assert b.selection_result_.n_selected == c.selection_result_.n_selected


def test_reserve_cannot_change_screen_or_forward_order():
    X, y = toy()
    cache = {}
    reserve = fit("Q", X, y, 7, cache)
    changed = y.copy()
    changed[reserve.validation_indices_] += 900

    def screen(m):
        return [{k: v for k, v in r.items() if k != "kept"} for r in m.selection_report_]

    for arm in "QPH":
        other = fit(arm, X, changed, 7)
        np.testing.assert_array_equal(other.partition.search, reserve.partition.search)
        np.testing.assert_array_equal(other.partition.selection, reserve.partition.selection)
        assert screen(other) == screen(reserve)
        assert [r["features"] for r in other.equations_] == [r["features"] for r in reserve.equations_]
        if arm == "Q":
            assert other.formulas() == reserve.formulas()
            assert other.intercept_ != reserve.intercept_


@pytest.mark.parametrize("n", [15, 25, 45])
def test_small_fit_uses_the_full_penalized_allocation(n):
    X, y = toy()
    baseline = fit("J", X[:n], y[:n], 3)
    for arm in "QPH":
        result = fit(arm, X[:n], y[:n], 3)
        assert not len(result.validation_indices_)
        np.testing.assert_array_equal(result.predict(X), baseline.predict(X))


def test_comparisons_keep_the_complete_pool_and_direction():
    from compare import bootstrap, comparison

    rows = list(jobs("fresh"))[:4]
    for i, row in enumerate(rows):
        for m in ("P", "H"):
            gain = 0.1 if i < 2 else -0.1
            row[m] = dict(
                nodes=4 if m == "P" else 5,
                r2=0.5 + gain if m == "P" else 0.5,
                features=[m],
                terms=1,
                screen=0,
                prediction=m,
                structure=(i == 0 if m == "P" else i == 1),
            )
    draws = bootstrap(rows, 300)
    np.testing.assert_array_equal(draws[:, ::2] + 1, draws[:, 1::2])
    result = comparison(rows, draws, "PH")
    assert result["mean_delta"] == 0
    assert result["gain005"] == result["loss005"] == 2
    assert result["lost_twice"] == 1
    assert result["gained"] == result["lost"] == 1
    assert result["same_prediction"] == 0
    assert result["same_screen"] == result["shorter"] == 4
    assert result["size_ratio"] == 0.8
    assert result["mean_low"] == pytest.approx(-0.1)
    assert result["mean_high"] == pytest.approx(0.1)


def test_no_nomination_from_a_tie_or_recovery_loss():
    from compare import decide

    details = []
    for m in "AJP":
        for group in ("overall", "family", "family_n"):
            details.append(
                dict(
                    group=group,
                    arm=m,
                    mean_delta=0,
                    mean_low=0,
                    median_delta=0,
                    pool_loss05=0,
                    median_nodes=50,
                    med_ratio=0.7,
                    size_ratio=0.7,
                    recovery_delta=0,
                    undefined=0,
                    cpu_ratio=1,
                    peak_mib_ratio=1,
                )
            )
    null = [dict(group="family", level="null", arm=m, null_low=0.01) for m in "AJP"]
    effects = [
        dict(group="overall", contrast="P-H", mean_low=0.0001, recovery_delta=-0.01),
        dict(group="overall", contrast="P-J", size_ratio=0.8),
    ]
    assert decide(details, null, effects)["supported"]
    for field, value in (("mean_low", 0), ("recovery_delta", -0.011), ("size_ratio", 0.801)):
        failure = [dict(row, **{field: value}) for row in effects]
        assert not decide(details, null, failure)["supported"]


def test_affine_audit_proves_changes_of_basis_without_rounding():
    from recovery_check import relation

    a, b, c = sp.symbols("a b c", real=True)
    assert relation([1 / (1 + a / b)], (a - b) / (a + b)) == ["1", "-2"]
    assert relation([a * c, a * c - b**2], b**2 - 4 * a * c) == ["0", "-3", "-1"]
    assert relation([a * c, a * c - b], b**2 - 4 * a * c) is None
    assert relation([a, b], a) is None
    assert relation([a, 2 * a], a) is None
    assert relation([sp.log(a / b)], (a - b) / (a + b)) is None
    assert relation([1 / (1 + a / b + sp.Float("1e-14"))], (a - b) / (a + b)) is None
    assert relation([sp.log(a), sp.sqrt(b)], sp.log(a) + 2 * sp.sqrt(b)) == ["0", "1", "2"]
