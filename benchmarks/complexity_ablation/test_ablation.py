"""Check split controls, selection isolation, replay and clustered estimates."""

import pickle
import warnings
from collections import Counter

import numpy as np
import pytest
from design import FAMILIES, data, jobs, key
from experiment import profile_cell
from methods import ARMS, CAPS, StudyRegressor, _predict_prefixes, cross_fit_cap, fit_arm, settings
from report import bootstrap, contrast, write
from sklearn.base import clone

from beamfeat import BeamFeatRegressor


def toy():
    rng = np.random.default_rng(929)
    X = rng.uniform(0.6, 1.9, (220, 5))
    y = X[:, 0] * X[:, 1] + 0.4 * X[:, 2] - X[:, 3] + rng.normal(scale=0.5, size=len(X))
    return X, y


def test_near_constant_errors_survive_the_report(tmp_path):
    path = tmp_path / "values.csv"
    write(path, [{"rmse": 1.3e-16, "r2": 1 - 3e-12}])
    error, score = map(float, path.read_text().splitlines()[1].split(","))
    assert error == 1.3e-16 and score < 1


def test_stages_and_pairing():
    laws = [name for group in FAMILIES.values() for name in group]
    assert len(laws) == len(set(laws))
    for stage, count in (("development", 432), ("validation", 216), ("control", 144), ("final", 432)):
        tasks = list(jobs(stage))
        assert len(tasks) == len(set(map(key, tasks))) == count
        if stage != "control":
            assert sum(map(profile_cell, tasks)) == len(FAMILIES[stage]) * 6
            assert len(set(Counter(j["strength"] for j in tasks).values())) == 1
    r, s = list(jobs("development"))[:2]
    X, y, Xt, yt, seed, _, _ = data(r)
    U, v, Ut, vt, other, _, _ = data(s)
    assert other != seed
    np.testing.assert_array_equal(np.sort(np.r_[X, Xt], axis=0), np.sort(np.r_[U, Ut], axis=0))
    np.testing.assert_array_equal(np.sort(np.r_[y, yt]), np.sort(np.r_[v, vt]))
    assert set(map(tuple, X)).isdisjoint(map(tuple, Xt))


@pytest.mark.parametrize("n", [14, 21, 48, 95, 96, 384, 1536])
def test_allocation_controls(n):
    rows = {}
    for arm in "ABCDRST":
        model = StudyRegressor(random_state=19, **settings(arm, n))
        model.arm = arm
        rows[arm] = model._split_rows(n)
        s, t, v = set(rows[arm].search), set(rows[arm].selection), set(model.validation_indices_)
        assert s | t | v == set(range(n))
        assert not (s & t or s & v or t & v)
    for arm in "CD":
        np.testing.assert_array_equal(rows[arm].search, rows["B"].search)
        np.testing.assert_array_equal(rows[arm].selection, rows["B"].selection)
    assert len(rows["A"].selection) == len(rows["R"].selection)
    assert len(rows["A"].search) == len(rows["R"].search)
    assert set(rows["R"].search) == set(rows["T"].search) >= set(rows["B"].search)
    assert set(rows["R"].selection) == set(rows["S"].selection) >= set(rows["B"].selection)
    np.testing.assert_array_equal(rows["B"].search, rows["S"].search)
    np.testing.assert_array_equal(rows["B"].selection, rows["T"].selection)


def test_reserve_cannot_select_terms_or_change_screen():
    X, y = toy()
    a = fit_arm("B", X, y, 8)
    changed = y.copy()
    changed[a.validation_indices_] += 1000
    b = fit_arm("B", X, changed, 8)
    assert a.formulas() == b.formulas()
    assert a.selection_report_ == b.selection_report_
    assert a.intercept_ != b.intercept_
    subset = np.sort(np.r_[a.partition.search, a.partition.selection])
    reference = BeamFeatRegressor(random_state=8).fit(X[subset], y[subset])
    assert a.formulas() == reference.formulas()
    assert a.selection_report_ == reference.selection_report_

    # Validation can change the printed subset. Compare the full screen,
    # including every statistic, p-value and rejection decision.
    def screen(model):
        return [{k: v for k, v in r.items() if k != "kept"} for r in model.selection_report_]

    for arm in ("C", "D", "SE", "PF"):
        test = fit_arm(arm, X, changed, 8)
        assert screen(test) == screen(a)


def test_cross_fit_caps_only_see_fold_training_labels(monkeypatch):
    import methods

    X, y = toy()
    calls = []
    original = methods._predict_prefixes

    def check_fold(model, train, response, valid):
        assert set(map(tuple, train)).isdisjoint(map(tuple, valid))
        assert len(train) + len(valid) == len(y)
        assert set(response) == {y[i] for i, x in enumerate(X) if tuple(x) in set(map(tuple, train))}
        calls.extend(map(tuple, valid))
        return original(model, train, response, valid)

    monkeypatch.setattr(methods, "_predict_prefixes", check_fold)
    assert cross_fit_cap(X, y, 39) in CAPS
    assert Counter(calls) == Counter(map(tuple, X))
    assert cross_fit_cap(X, np.ones_like(y), 39) is None


def test_out_of_fold_scores_use_refitted_prefixes():
    X, y = toy()
    train, test = X[:160], X[160:]
    baseline = BeamFeatRegressor(random_state=10).fit(train, y[:160])
    predictions = _predict_prefixes(baseline, train, y[:160], test)
    for i in (0, 1, 4, -1):
        model = StudyRegressor(random_state=10)
        model.arm, model.cap = "XF", CAPS[i]
        predicted = model.fit(train, y[:160]).predict(test)
        np.testing.assert_allclose(
            predictions[:, i], np.where(np.isfinite(predicted), predicted, y[:160].mean())
        )


def test_replay_and_ridge_refits():
    X, y = toy()
    cache = {}
    assert clone(StudyRegressor(**settings("A", len(X)))).get_params() == BeamFeatRegressor().get_params()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for arm in ARMS:
            fit = fit_arm(arm, X, y, 31, cache)
            restored = pickle.loads(pickle.dumps(fit))
            np.testing.assert_array_equal(restored.predict(X), fit.predict(X))
            if arm in "ACDEFGHJKL":
                other = BeamFeatRegressor(random_state=31, **settings(arm, len(y))).fit(X, y)
            else:
                other = fit_arm(arm, X, y, 31)
            np.testing.assert_array_equal(fit.predict(X), other.predict(X))
            assert fit.selection_report_ == other.selection_report_
            assert fit.formulas() == other.formulas()
            assert fit.equation_nodes_ == other.equation_nodes_


def test_paired_check_detects_different_splits_with_equal_medians():
    rows = list(jobs("development"))[:4]
    for row, sign in zip(rows, (-1, 1, -1, 1)):
        for arm, s in [("A", sign), ("D", -sign)]:
            row[arm] = dict(r2=s, terms=1, nodes=4, features=[s], prediction=s, screen=1)
    samples = bootstrap(rows, 40)
    assert np.all(samples[:, ::2] + 1 == samples[:, 1::2])
    paired = contrast(rows, samples, ("D",), ("A",))
    assert paired["mean_low"] == paired["mean_high"] == paired["median_delta"] == 0
    assert paired["same_features"] == paired["same_prediction"] == 0
    assert paired["gain005"] == paired["loss005"] == 2
    assert paired["same_screen"] == 4
