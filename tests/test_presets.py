"""Regression preset behaviour through the public estimator API."""

import pickle

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from beamfeat import BeamFeatClassifier, BeamFeatRegressor, BeamFeatTransformer

PRESETS = ("default", "compact", "minimal")


@pytest.mark.parametrize(
    ("name", "overrides", "width", "node", "beam"),
    [
        ("default", {}, 50, 0, 0),
        ("compact", {}, 25, 0, 0),
        ("minimal", {}, 50, 0.0003, 0.005),
        ("compact", {"beam_width": 50}, 50, 0, 0),
        ("compact", {"beam_width": 100}, 100, 0, 0),
        ("minimal", {"node_penalty": 0}, 50, 0, 0.005),
        ("minimal", {"beam_penalty": 0}, 50, 0.0003, 0),
        ("minimal", {"beam_penalty": 0, "node_penalty": 0}, 50, 0, 0),
    ],
)
def test_matches_explicit_parameters(name, overrides, width, node, beam):
    X, y = sample()
    fitted = BeamFeatRegressor(preset=name, **overrides).fit(X, y)
    explicit = BeamFeatRegressor(beam_width=width, node_penalty=node, beam_penalty=beam).fit(X, y)
    assert (fitted.beam_width_, fitted.node_penalty_, fitted.beam_penalty_) == (width, node, beam)
    assert not len(fitted.validation_indices_)
    same_fit(fitted, explicit, X)


def test_explicit_overrides_remain_until_reset():
    X, y = sample()
    model = reg(beam_penalty=0, node_penalty=0).set_params(preset="minimal").fit(X, y)
    same_fit(model, reg().fit(X, y), X)
    model.set_params(beam_penalty="auto", node_penalty="auto").fit(X, y)
    same_fit(model, reg(preset="minimal").fit(X, y), X)


@pytest.mark.parametrize("width", [0, 2.5, True, "25", None])
def test_bad_width(width):
    with pytest.raises(ValueError, match="beam_width"):
        BeamFeatRegressor(preset="compact", beam_width=width).fit(*sample())


def test_minimal_requires_forward_selection_unless_cost_is_overridden():
    X, y = sample()
    with pytest.raises(ValueError, match="forward"):
        reg(preset="minimal", parsimony=None).fit(X, y)
    full = reg(preset="minimal", parsimony=None, node_penalty=0).fit(X, y)
    assert full.fdr_scope_ == "printed equation"


def sample(n=420):
    rng = np.random.default_rng(252)
    X = rng.uniform(0.5, 2, (n, 6))
    y = X[:, 0] * X[:, 1] + 0.14 * X[:, 2] - 0.09 * X[:, 3] + 0.035 * X[:, 4] + rng.normal(0, 0.31, n)
    return X, y


def reg(**params):
    return BeamFeatRegressor(max_depth=1, beam_width=24, random_state=177, **params)


def same_fit(a, b, X):
    assert a.formulas() == b.formulas()
    assert a.equation_nodes_ == b.equation_nodes_
    assert a.equations() == b.equations()
    assert a.fdr_scope_ == b.fdr_scope_
    np.testing.assert_array_equal(a.selection_result_.p_values, b.selection_result_.p_values)
    np.testing.assert_array_equal(a.validation_indices_, b.validation_indices_)
    np.testing.assert_array_equal(a.predict(X), b.predict(X))


@pytest.mark.parametrize("name", PRESETS)
def test_clone_refit_and_serialization(name):
    X, y = sample()
    model = reg(preset=name)
    params = model.get_params(deep=False)
    model.fit(X, y)
    assert model.get_params(deep=False) == params
    for other in [clone(model).fit(X, y), pickle.loads(pickle.dumps(model))]:
        same_fit(model, other, X)
        assert other.get_params() == params
    assert model.selection_correction == "by" and model.target_fdr == 0.10
    assert model.fdr_controlled_
    if len(model.features_) < model.selection_result_.n_selected:
        assert model.fdr_scope_ == "screened set"


def test_default_and_switching_back_restore_original_behaviour():
    X, y = sample()
    a = reg().fit(X, y)
    assert a.get_params()["preset"] == "default"
    b = reg(preset="minimal").fit(X, y)
    b.set_params(preset="default").fit(X, y)
    same_fit(a, b, X)
    b.set_params(preset="compact").fit(X, y)
    same_fit(b, reg(preset="compact").fit(X, y), X)


@pytest.mark.parametrize("name", [None, True, "", "Compact", "combined", [], 123])
def test_invalid_preset_does_not_destroy_previous_fit(name):
    X, y = sample()
    model = reg().fit(X, y)
    predicted = model.predict(X)
    with pytest.raises(ValueError, match="preset"):
        model.set_params(preset=name).fit(X, -y)
    np.testing.assert_array_equal(model.predict(X), predicted)


def test_preset_is_regression_only():
    for cls in (BeamFeatTransformer, BeamFeatClassifier):
        assert "preset" not in cls().get_params()


@pytest.mark.parametrize("name", PRESETS)
def test_validation_is_independent_of_search_and_screen(name):
    X, y = sample()
    a = reg(preset=name, equation_selection="path").fit(X, y)
    changed = y.copy()
    assert len(a.validation_indices_) == round(len(X) * 0.2)
    changed[a.validation_indices_] *= -1000
    b = clone(a).fit(X, changed)
    assert a.search_result_.nodes == b.search_result_.nodes
    np.testing.assert_array_equal(a.selection_result_.p_values, b.selection_result_.p_values)
    assert [r["formulas"] for r in a.equations_] == [r["formulas"] for r in b.equations_]
    assert a.equation_validation_["best_r2"] != b.equation_validation_["best_r2"]


@pytest.mark.parametrize("name", PRESETS)
def test_refit_tiny_and_constant_responses(name):
    X, y = sample()
    model = reg(preset=name).fit(X, y)
    model.fit(X[:30], np.ones(30))
    assert not len(model.validation_indices_)
    np.testing.assert_array_equal(model.predict(X[:8]), np.ones(8))
    assert model.equation_nodes_ == 1
    same_fit(model.fit(X, y), reg(preset=name).fit(X, y), X)


def test_pipeline_and_grid_search():
    X, y = sample()
    pipeline = make_pipeline(StandardScaler(), reg())
    param = "beamfeatregressor__preset"
    search = GridSearchCV(pipeline, {param: list(PRESETS)}, cv=2, error_score="raise").fit(X, y)
    assert search.best_params_[param] in PRESETS
    assert np.isfinite(search.cv_results_["mean_test_score"]).all()
    np.testing.assert_array_equal(
        search.predict(X), clone(pipeline).set_params(**search.best_params_).fit(X, y).predict(X)
    )
