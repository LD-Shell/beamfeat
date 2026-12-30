"""What the classes are called plays no part in a classifier's fit."""

from itertools import permutations

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from beamfeat import BeamFeatClassifier, BeamFeatTransformer
from beamfeat._forward import _chance_p_value, _forward_basis, _numeric_target, _project_out, forward_path
from beamfeat.scoring import CorrelationScorer, SpearmanScorer

COLOURS = np.array(["teal", "amber", "plum"])


@pytest.fixture(scope="module")
def sample():
    rng = np.random.default_rng(12)
    y = rng.integers(0, 3, 500)
    X = rng.normal(size=(500, 5))
    X[:, 0] += y - 1
    X[:, 1] += 3 * (y == 1)
    return X, y


@pytest.mark.parametrize("options", [{}, {"scorer": "spearman"}, {"parsimony_alpha": 0.05}, {"input_test": True}])
def test_renaming_the_classes_changes_nothing(sample, options):
    X, y = sample
    options = {"beam_width": 10, "max_depth": 1, "random_state": 4, **options}
    first = BeamFeatClassifier(**options).fit(X, y)
    namings = [np.array(order) for order in permutations(range(3))][1:4] + [COLOURS]
    for names in namings:
        other = BeamFeatClassifier(**options).fit(X, names[y])
        assert other.feature_formulas_ == first.feature_formulas_
        np.testing.assert_array_equal(other.selection_result_.p_values, first.selection_result_.p_values)
        np.testing.assert_array_equal(other.predict(X), names[first.predict(X)])
        columns = [list(other.classes_).index(name) for name in names]
        # The same numbers: the logistic model is fitted on the classes numbered as they appear.
        np.testing.assert_array_equal(other.coef_[columns], first.coef_)
        np.testing.assert_array_equal(other.intercept_[columns], first.intercept_)
        np.testing.assert_array_equal(other.decision_function(X)[:, columns], first.decision_function(X))
        np.testing.assert_allclose(other.predict_proba(X)[:, columns], first.predict_proba(X), rtol=1e-12)


@pytest.mark.parametrize("seed", [1, 6, 7])
def test_two_classes_can_swap_names(seed):
    """The inputs are small whole numbers, so candidates tie and rounding decides between them."""
    rng = np.random.default_rng(seed)
    X = rng.integers(1, 4, (200, 6)).astype(float)
    y = ((X[:, 0] == X[:, 1]) | (X[:, 4] == 1)).astype(int)
    first, second = (BeamFeatClassifier(beam_width=40, random_state=0).fit(X, t) for t in (y, 1 - y))
    assert first.feature_formulas_ == second.feature_formulas_
    np.testing.assert_array_equal(first.predict(X), 1 - second.predict(X))
    np.testing.assert_array_equal(first.coef_, -second.coef_)
    np.testing.assert_array_equal(first.decision_function(X), -second.decision_function(X))
    np.testing.assert_allclose(first.predict_proba(X), second.predict_proba(X)[:, ::-1], atol=1e-12)


def test_the_logistic_model_is_that_of_the_labels(sample):
    """Fitted on codes and renamed, it is the model fitted on the labels, in the order of classes_."""
    X, y = sample
    for labels in (COLOURS[y], COLOURS[y % 2]):
        model = BeamFeatClassifier(random_state=0, max_depth=1).fit(X, labels)
        design = model.scaler_.transform(model._apply(X))
        direct = LogisticRegression(max_iter=2000).fit(design, labels)
        assert list(model.model_.classes_) == list(model.classes_) == list(direct.classes_)
        np.testing.assert_allclose(model.predict_proba(X), direct.predict_proba(design), atol=1e-2)
        assert model.model_.predict(design).tolist() == model.predict(X).tolist()


@pytest.mark.parametrize("names", [np.array([0, 1]), np.array([1, 0]), np.array(["z", "a"])])
def test_equal_classes_tie_in_the_order_they_appear(names):
    rng = np.random.default_rng(0)
    y = np.tile([0, 1], 150)
    none = BeamFeatClassifier(random_state=0).fit(rng.normal(size=(300, 2)), names[y])
    assert none.n_features_out_ == 0 and (none.predict(np.zeros((3, 2))) == names[0]).all()
    X = np.exp(rng.normal(size=(300, 2)))
    X[:, 0] *= np.exp(2 * y)
    model = BeamFeatClassifier(random_state=0, unary_ops=("log",), binary_ops=(), fitted_ops=(),
                               include_originals=False, max_depth=1).fit(X, names[y])
    assert model.feature_formulas_ == ["log(x0)"]
    with pytest.warns(UserWarning):
        assert model.predict(np.full((1, 2), -1.0))[0] == names[0]


def test_the_transformer_ignores_names_too(sample):
    X, y = sample
    options = {"problem_type": "classification", "beam_width": 10, "max_depth": 1}
    fits = [BeamFeatTransformer(**options).fit(X, labels) for labels in (y, 2 - y, COLOURS[y])]
    assert fits[0].feature_formulas_ == fits[1].feature_formulas_ == fits[2].feature_formulas_


@pytest.mark.parametrize("scorer", [CorrelationScorer, SpearmanScorer])
def test_scores_ignore_names(sample, scorer):
    X, y = sample
    scorer = scorer("classification")
    for incumbent in (None, X[:, [0, 2]]):
        expected = scorer.score_batch(X, y, incumbent)
        for names in (np.array([2, 0, 1]), COLOURS):
            np.testing.assert_array_equal(scorer.score_batch(X, names[y], incumbent), expected)


def test_a_middle_class_is_seen():
    """A column that sets the middle class apart is not correlated with the class numbers."""
    y = np.arange(600) % 3
    X = np.random.default_rng(0).normal(size=(600, 2))
    X[:, 1] += 4 * (y == 1)
    scores = CorrelationScorer("classification").score_batch(X, y)
    assert scores[1] > 0.5 > 0.2 > scores[0]


def test_path_r2_is_that_of_the_indicators(sample):
    X, y = sample
    order, r2, _ = forward_path(
        X, y, list(range(5)), classification=True, parsimony_tol=0.01, parsimony_alpha=None, random_state=0
    )
    indicators = (y[:, None] == np.arange(3)).astype(float)
    total = np.sum((indicators - indicators.mean(axis=0)) ** 2)
    for k, value in enumerate(r2, start=1):
        design = np.column_stack([np.ones(len(y)), X[:, order[:k]]])
        left = indicators - design @ np.linalg.lstsq(design, indicators, rcond=None)[0]
        assert value == pytest.approx(1 - np.sum(left**2) / total)


def test_chance_check_with_one_residual_per_class(sample):
    X, y = sample
    numeric = _numeric_target(y, True)
    for k in (1, 3):
        basis = _forward_basis(X, list(range(k)))
        residual = _project_out(basis, numeric)
        columns = _project_out(basis, X[:, k:])
        columns /= np.linalg.norm(columns, axis=0)
        noise = np.random.default_rng(k).standard_normal((len(y), 200))
        draws = [_project_out(basis, column[:, None] * noise) for column in residual.T]
        gains = sum((columns.T @ draw) ** 2 for draw in draws) / sum(np.sum(draw**2, axis=0) for draw in draws)
        observed = np.max(np.sum((columns.T @ residual) ** 2, axis=1)) / np.sum(residual**2)
        expected = (1 + np.sum(gains.max(axis=0) >= observed)) / 201
        found = _chance_p_value(X, numeric, list(range(k)), list(range(k, 5)), np.random.default_rng(k))
        assert found == expected


@pytest.mark.parametrize("names", [["a", "b"], ["b", "a"]])
def test_a_tie_goes_to_the_class_seen_first(names):
    X = np.tile([-1.0, 1.0], 200)[:, None]
    y = np.where(X[:, 0] > 0, names[1], names[0])
    model = BeamFeatClassifier(max_depth=0, random_state=0).fit(X, y)
    assert model.decision_function([[0.0]])[0] == 0.0 and model.predict([[0.0]])[0] == names[0]


def test_a_tie_of_three_classes_goes_to_the_first_seen():
    from types import SimpleNamespace

    from sklearn.preprocessing import StandardScaler

    from beamfeat._prediction import _classifier_output

    scores = np.array([[1.0, 3.0, 3.0], [2.0, 2.0, 2.0], [5.0, 1.0, 0.0]])
    model = SimpleNamespace(classes_=np.array(["a", "b", "c"]), coef_=np.eye(3), intercept_=np.zeros(3),
                            predict=lambda rows: np.array(["a", "b", "c"])[scores.argmax(axis=1)],
                            decision_function=lambda rows: scores)
    scaler = StandardScaler().fit(np.eye(3))
    assert _classifier_output(np.eye(3), scaler, model, "predict", np.array([2, 0, 1])).tolist() == ["c", "c", "a"]
