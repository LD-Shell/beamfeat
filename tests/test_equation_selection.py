"""Screening, validation, complexity costs and coefficient refits."""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from beamfeat import BeamFeatRegressor, BeamSearch
from beamfeat._complexity import choose_equation, term_cost
from beamfeat.expression import Evaluator, combine, leaf, transform


def data():
    rng = np.random.default_rng(55)
    X = rng.normal(size=(600, 5))
    return X, X[:, 0] + 0.7 * X[:, 1] + 0.03 * X[:, 2] + rng.normal(size=len(X)) * 0.12


def estimator(**kwargs):
    return BeamFeatRegressor(max_depth=1, beam_width=16, random_state=81, **kwargs)


@pytest.mark.parametrize("alpha", [0, 0.5, "auto"])
def test_each_trial_refits_coefficients_without_validation_rows(alpha):
    X, y = data()
    X[:, 1] = 0.7 * X[:, 0] + 0.4 * X[:, 1]
    X[:, [1, 2]] = X[:, [2, 1]]
    args = X[:450, :3], y[:450], X[450:, :3], y[450:], [4, 17, 4]
    path = choose_equation(*args, alpha=alpha, tolerance=0.005, backward=False)
    pruned = choose_equation(*args, alpha=alpha, tolerance=0.005, backward=True)
    assert path["choice"]["positions"] == (0, 1, 2)
    assert pruned["choice"]["positions"] == (0, 2)
    assert pruned["choice"]["nodes"] == 9
    assert pruned["best_r2"] - pruned["choice"]["r2"] <= 0.005
    for trial in pruned["trials"]:
        cols = list(trial["positions"])
        scale = StandardScaler().fit(X[:450, cols])
        ridge = Ridge(alpha=pruned["alpha"]).fit(scale.transform(X[:450, cols]), y[:450])
        assert trial["r2"] == pytest.approx(ridge.score(scale.transform(X[450:, cols]), y[450:]), abs=1e-12)


def test_cumulative_loss_bound_and_repeated_columns():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(800, 5))
    X[:, 4] = X[:, 0]
    y = X[:, 0] + 0.06 * X[:, 1:4].sum(axis=1)
    trial = choose_equation(
        X[:400], y[:400], X[400:], y[400:], [4] * 5, alpha=0, tolerance=0.005, backward=True
    )
    assert trial["best_r2"] == pytest.approx(1)
    assert trial["choice"]["r2"] >= 0.995
    assert len(trial["choice"]["positions"]) >= 3


@pytest.mark.parametrize("method", ["path", "backward"])
def test_validation_target_cannot_change_search_screen_or_forward_order(method):
    X, y = data()
    model = estimator(equation_selection=method)
    a = model.fit(X, y)
    altered = y.copy()
    altered[a.validation_indices_] = 100 * np.random.default_rng(4).normal(size=120)
    b = clone(model).fit(X, altered)
    assert a.search_result_.nodes == b.search_result_.nodes
    np.testing.assert_array_equal(a.selection_result_.p_values, b.selection_result_.p_values)
    assert [r["formulas"] for r in a.equations_] == [r["formulas"] for r in b.equations_]
    assert a.equation_validation_["alpha"] == b.equation_validation_["alpha"]
    assert a.equation_validation_["best_r2"] != b.equation_validation_["best_r2"]
    assert a.equations_[0]["validation_r2"] == a.equation_validation_["prefixes"][0]["r2"]
    assert a.equations_[0]["equation_nodes"] == 1 + term_cost(a.equations_[0]["features"][0])


def test_certification_cannot_choose_validation_subset():
    X, y = data()
    opts = dict(equation_selection="backward", parsimony_holdout=0.4, input_test="equation")
    a = estimator(**opts).fit(X, y)
    indices = clone(a)._split_rows(len(X))
    parts = [indices.search, indices.selection, indices.validation, indices.certify]
    assert [len(s) for s in parts] == [240, 144, 120, 96]
    np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(len(X)))
    altered = y.copy()
    altered[indices.certify] = np.random.default_rng(2).normal(size=96)
    b = estimator(**opts).fit(X, altered)
    assert a.equation_validation_ is not None
    assert a.equation_validation_ == b.equation_validation_
    assert a.certification_result_.n_selected > 0
    assert a.fdr_scope_ == "printed equation"
    assert b.certification_result_.n_selected == 0
    assert b.fdr_scope_ == ("printed equation" if b.fdp_inflation_ == 1 else "screened set")


def test_reproducible_refit_and_screen_scope():
    X, y = data()
    model = estimator(equation_selection="backward", node_penalty=0.0001, beam_penalty=0.002)
    a = model.fit(X, y)
    b = clone(model).fit(X, y)
    np.testing.assert_array_equal(a.validation_indices_, b.validation_indices_)
    np.testing.assert_array_equal(a.predict(X), b.predict(X))
    assert a.equation_validation_ == b.equation_validation_
    assert a.n_features_out_ < a.selection_result_.n_selected
    assert a.fdr_scope_ == "screened set"
    assert a.fdp_inflation_ == a.selection_result_.n_selected / len(a.features_)
    matrix = np.column_stack([Evaluator(X).transform_values(node) for node in a.features_])
    np.testing.assert_allclose(a.scaler_.mean_, matrix.mean(axis=0))
    before = a.predict(X)
    with pytest.raises(ValueError, match="validation_fraction"):
        a.set_params(validation_fraction=1).fit(X, y)
    np.testing.assert_array_equal(a.predict(X), before)


@pytest.mark.parametrize("n", [4, 24, 45])
def test_small_sample_keeps_original_splits(n):
    plain = estimator()
    compact = estimator(equation_selection="path")
    before, after = plain._split_rows(n), compact._split_rows(n)
    assert after.validation is None
    for name in ("search", "selection", "certify"):
        np.testing.assert_array_equal(getattr(before, name), getattr(after, name))
    assert before.use_holdout == after.use_holdout


def test_too_few_certification_rows_preserve_retest():
    rows = estimator(equation_selection="path", parsimony_holdout=0.25)._split_rows(80)
    assert rows.validation is None and rows.use_certify
    assert len(rows.certify) == 10


def test_empty_screen_constant_response_and_disabling_validation():
    X, y = data()
    a = estimator(equation_selection="path").fit(X, np.full(len(X), 3.0))
    assert not a.features_ and a.equation_validation_ is None
    np.testing.assert_array_equal(a.predict(X), 3.0)
    a.fit(X, y)
    assert a.equation_validation_
    a.set_params(equation_selection=None).fit(X, y)
    assert a.equation_validation_ is None and not len(a.validation_indices_)
    assert all("validation_r2" not in record for record in a.equations_)


def test_forward_cost_counts_intercept_and_occurrences():
    x = leaf("x")
    product = combine("mul", x, leaf("y"))
    assert term_cost(product) == 6
    assert term_cost(transform("sin_scaled", product, const=3.0)) == 8
    X, y = data()
    ranked = estimator()._forward_path(X, y, [0, 1])
    penalized = estimator()._forward_path(X, y, [0, 1], np.array([0.8, 0.0]))
    assert ranked[0][0] == 0 and penalized[0][0] == 1
    assert penalized[2] == 1
    assert penalized[1][-1] == pytest.approx(ranked[1][-1])


def test_beam_cost_preserves_reported_scores():
    x = leaf("x")
    nodes = [transform("square", x), x]
    values = np.linspace(-1, 1, 30)
    matrix = np.column_stack((values**2, values))
    scores = np.array([0.9, 0.899])
    for penalty, expected in [(0, 0), (0.002, 1)]:
        search = BeamSearch(beam_penalty=penalty)
        kept, _, reported, _ = search._prune_redundant(nodes, matrix, scores, 1)
        assert kept == [nodes[expected]]
        assert reported[0] == scores[expected]
    np.testing.assert_array_equal(scores, [0.9, 0.899])


@pytest.mark.parametrize(
    "setting,value",
    [
        ("node_penalty", -1),
        ("beam_penalty", np.nan),
        ("beam_penalty", True),
        ("equation_tolerance", np.inf),
        ("validation_fraction", 1),
        ("validation_fraction", 0),
        ("equation_selection", "invalid"),
    ],
)
def test_invalid_settings(setting, value):
    with pytest.raises(ValueError, match=setting):
        estimator(**{setting: value}).fit(*data())


@pytest.mark.parametrize("extra", [{"selector": None}, {"parsimony": None}, {"selection_holdout": None}])
def test_validation_needs_a_separate_screen(extra):
    with pytest.raises(ValueError):
        estimator(equation_selection="path", **extra).fit(*data())


def test_nonprefix_choice_and_full_equation_size():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 5))
    y = X[:, 0] + 0.7 * X[:, 1] + 0.2 * X[:, 2] + 0.1 * X[:, 3] + rng.normal(size=400) * 0.6
    model = BeamFeatRegressor(
        max_depth=1, beam_width=20, random_state=0, equation_selection="backward", equation_tolerance=0.01
    ).fit(X, y)
    assert model.equation_validation_["choice"]["positions"] == (0, 2)
    assert not any(record["model"] for record in model.equations_)
    assert "backward elimination" in model.equations()
    assert "equations() lists all" in model.equation()
    for record in model.equations_:
        assert record["equation_nodes"] == 1 + sum(term_cost(n) for n in record["features"])
    assert model.equation_nodes_ == model.equation_validation_["choice"]["nodes"] == 13
    assert model.fdr_scope_ == "screened set"


def test_undefined_prefix_never_scores_only_favorable_rows():
    from beamfeat._complexity import validate_path

    model = estimator(equation_selection="path")
    rows = model._split_rows(200)
    X = np.linspace(1.0, 5.0, 200)[:, None]
    X[rows.validation[0]] = -1
    y = X[:, 0]
    nodes = [leaf("x"), transform("log", leaf("x"))]
    result = validate_path(X, y, rows, ["x"], None, nodes, [0, 1], selection="path", alpha=0.0, tolerance=0.0)
    assert len(result["prefixes"]) == 1
    assert result["choice"]["positions"] == (0,)
    assert (
        validate_path(X, y, rows, ["x"], None, nodes, [1, 0], selection="path", alpha=0.0, tolerance=0.0)
        is None
    )


def test_constant_validation_falls_back_without_an_r2():
    X, y = data()
    a = estimator(equation_selection="backward")
    y[clone(a)._split_rows(len(y)).validation] = 0.0
    a.fit(X, y)
    assert a.equation_validation_ is None
    assert a.n_features_out_ == a._forward_stop_


@pytest.mark.parametrize("value", [-1.0, None, True, np.inf])
def test_beam_search_rejects_invalid_penalty(value):
    with pytest.raises(ValueError, match="beam_penalty"):
        BeamSearch(beam_penalty=value)


def test_equation_scope_requires_every_retested_term_on_final_rows():
    from types import SimpleNamespace

    model = estimator(equation_selection="backward")
    model.fdr_controlled_ = True
    model.selection_result_ = SimpleNamespace(n_selected=5)
    model.certification_result_ = SimpleNamespace(n_selected=2)
    x = leaf("x")
    model._finalise(np.array([[-1.0], [1.0], [2.0]]), [x, transform("log", x)], [], None, ["x"], None)
    assert model.features_ == [x]
    assert model.fdr_scope_ == "screened set"
    assert model.fdp_inflation_ == 5
    assert "after its re-test" not in model._path_scope_note(5)


def test_choose_equation_stays_accurate_on_collinear_and_extreme_scale_targets():
    rng = np.random.default_rng(42)
    u, u_val = rng.normal(size=100), rng.normal(size=100)
    eps = 1e-8
    M_tr = np.column_stack([u, u + eps * rng.normal(size=100)])
    y_tr = M_tr[:, 0] + (1.0 / eps) * (M_tr[:, 1] - M_tr[:, 0])
    M_va = np.column_stack([u_val, u_val + eps * rng.normal(size=100)])
    y_va = M_va[:, 0] + (1.0 / eps) * (M_va[:, 1] - M_va[:, 0])
    res = choose_equation(M_tr, y_tr, M_va, y_va, [4, 4], alpha=1e-16, tolerance=0.005, backward=False)
    assert res["prefixes"][1]["r2"] > 0.9999
    for scale in (1e-170, 1e200):
        scaled = choose_equation(
            M_tr[:, :1], scale * u, M_va[:, :1], scale * u_val, [4], alpha="auto", tolerance=0.005, backward=False
        )
        assert scaled is not None and scaled["prefixes"][0]["r2"] == pytest.approx(1.0)
