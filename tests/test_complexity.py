"""Equation complexity costs, node accounting and parameter guards."""

import pickle
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from beamfeat import BeamFeatClassifier, BeamFeatRegressor, BeamFeatTransformer, BeamSearch
from beamfeat._complexity import term_cost
from beamfeat.expression import combine, leaf, transform


def data(n=420):
    rng = np.random.default_rng(252)
    X = rng.uniform(0.5, 2.0, (n, 6))
    y = X[:, 0] * X[:, 1] + 0.14 * X[:, 2] - 0.09 * X[:, 3] + 0.035 * X[:, 4] + rng.normal(0, 0.31, n)
    return X, y


def estimator(**kwargs):
    return BeamFeatRegressor(max_depth=1, beam_width=24, random_state=177, **kwargs)


def test_default_constructor_and_regression_only_penalties():
    reg = BeamFeatRegressor()
    assert reg.beam_width == 50 and type(reg.beam_width) is int
    assert reg.node_penalty == 0.0 and reg.beam_penalty == 0.0
    for cls in (BeamFeatTransformer, BeamFeatClassifier):
        params = cls().get_params()
        assert "node_penalty" not in params and "beam_penalty" not in params


def test_forward_cost_counts_intercept_and_occurrences():
    x = leaf("x")
    product = combine("mul", x, leaf("y"))
    assert term_cost(product) == 6
    assert term_cost(transform("sin_scaled", product, const=3.0)) == 8
    X, y = data()
    ranked = estimator()._forward_path(X, y, [0, 1])
    top = ranked[0][0]
    costs = np.zeros(2)
    costs[top] = 0.8
    penalized = estimator()._forward_path(X, y, [0, 1], costs)
    assert penalized[0][0] == 1 - top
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


def test_penalized_fit_clones_pickles_and_reports_equation_nodes():
    X, y = data()
    base = estimator().fit(X, y)
    model = estimator(node_penalty=0.0003, beam_penalty=0.005)
    params = model.get_params(deep=False)
    model.fit(X, y)
    assert model.get_params(deep=False) == params
    assert model.equation_nodes_ == 1 + sum(term_cost(n) for n in model.features_)
    for record in model.equations_:
        assert record["equation_nodes"] == 1 + sum(term_cost(n) for n in record["features"])
    assert "penalty per equation node" in model.equations()
    if len(model.features_) < model.selection_result_.n_selected:
        assert "equations() lists all" in model.equation()
        assert model.fdr_scope_ == "screened set"
    for other in (clone(model).fit(X, y), pickle.loads(pickle.dumps(model))):
        assert other.formulas() == model.formulas()
        assert other.equation_nodes_ == model.equation_nodes_
        np.testing.assert_array_equal(other.predict(X), model.predict(X))
        assert other.get_params() == params
    # Resetting costs restores the default fit.
    model.set_params(node_penalty=0.0, beam_penalty=0.0).fit(X, y)
    assert model.formulas() == base.formulas()
    np.testing.assert_array_equal(model.predict(X), base.predict(X))


def test_constant_response_and_grid_search_with_penalties():
    X, y = data()
    model = estimator(node_penalty=0.0001, beam_penalty=0.002).fit(X[:30], np.ones(30))
    assert not model.features_ and model.equation_nodes_ == 1
    np.testing.assert_array_equal(model.predict(X[:8]), np.ones(8))
    pipeline = make_pipeline(StandardScaler(), estimator())
    search = GridSearchCV(
        pipeline,
        {"beamfeatregressor__node_penalty": [0.0, 0.0003]},
        cv=2,
        error_score="raise",
    ).fit(X, y)
    assert np.isfinite(search.cv_results_["mean_test_score"]).all()
    np.testing.assert_array_equal(
        search.predict(X), clone(pipeline).set_params(**search.best_params_).fit(X, y).predict(X)
    )


@pytest.mark.parametrize(
    "setting,value",
    [
        ("node_penalty", -1),
        ("node_penalty", "auto"),
        ("beam_penalty", np.nan),
        ("beam_penalty", True),
        ("beam_width", 0),
        ("beam_width", 2.5),
        ("beam_width", True),
        ("beam_width", "auto"),
        ("beam_width", None),
    ],
)
def test_invalid_settings_restore_previous_fit(setting, value):
    X, y = data()
    model = estimator().fit(X, y)
    predicted = model.predict(X)
    with pytest.raises(ValueError, match=setting):
        model.set_params(**{setting: value}).fit(X, -y)
    np.testing.assert_array_equal(model.predict(X), predicted)


@pytest.mark.parametrize("extra", [{"selector": None}, {"parsimony": None}])
def test_node_penalty_requires_selector_and_forward_parsimony(extra):
    X, y = data()
    with pytest.raises(ValueError, match="node_penalty"):
        estimator(node_penalty=0.0003, **extra).fit(X, y)
    full = estimator(beam_penalty=0.005, parsimony=None).fit(X, y)
    assert full.fdr_scope_ == "printed equation"


@pytest.mark.parametrize("value", [-1.0, None, True, np.inf])
def test_beam_search_rejects_invalid_penalty(value):
    with pytest.raises(ValueError, match="beam_penalty"):
        BeamSearch(beam_penalty=value)


def test_equation_scope_requires_every_retested_term_on_final_rows():
    model = estimator()
    model.fdr_controlled_ = True
    model.selection_result_ = SimpleNamespace(n_selected=5)
    model.certification_result_ = SimpleNamespace(n_selected=2)
    x = leaf("x")
    model._finalise(np.array([[-1.0], [1.0], [2.0]]), [x, transform("log", x)], [], None, ["x"], None)
    assert model.features_ == [x]
    assert model.fdr_scope_ == "screened set"
    assert model.fdp_inflation_ == 5
    assert "after its re-test" not in model._path_scope_note(5)
