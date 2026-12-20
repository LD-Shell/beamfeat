"""Check split pairing, fold scoring, tie handling and the wrapper export."""

import itertools
import json
import warnings

import numpy as np
import pytest
import selection
import sweep
from sklearn.model_selection import GridSearchCV, KFold


def test_pairing_and_isolation():
    sweep.read_panel()
    for (name, seed), parts in sweep.PARTS.items():
        tr, test = parts[-1]
        assert not set(tr) & set(test)
        np.testing.assert_array_equal(np.concatenate([b for _, b in parts[:-1]]), tr)
        expected = 2 if len(tr) == 4 else 3
        assert len(parts) == expected + 1
        for fit, val in parts[:-1]:
            assert not set(fit) & set(val)
            assert set(fit) | set(val) == set(tr)
            assert len(val) >= 2
        assert len(tr) + len(test) == len(sweep.DATA[name][0])


def test_alias_uses_only_rows_being_fitted():
    X = np.arange(200.0).reshape(100, 2)
    X[:60, 0] %= 3
    assert sweep.aliases(X[:60])[:6] == list(range(6))
    assert sweep.aliases(X)[:6] == [0, 1, 5, 0, 1, 5]


def test_tie_rules_and_size_limit():
    cv = [
        [
            dict(r2=0.81, nodes=70),
            dict(r2=0.784, nodes=5),
            dict(r2=0.79, nodes=39),
            dict(r2=0.81, nodes=70),
        ],
        [
            dict(r2=0.79, nodes=70),
            dict(r2=0.80, nodes=9),
            dict(r2=0.802, nodes=21),
            dict(r2=0.79, nodes=12),
        ],
    ]
    assert selection.select(cv, range(4))[0] == 0
    assert selection.select(cv, range(4), True)[0] == 2
    assert selection.select(cv, [0, 1, 3], True)[0] == 3


def test_grid_matches_sklearn_and_outer_response_stays_out(tmp_path, monkeypatch):
    rng = np.random.default_rng(772)
    X = rng.uniform(1, 4, (104, 3))
    X[:, 0] = np.arange(len(X)) % 3
    y = X[:, 2] / X[:, 1] + (X[:, 0] == 1) + rng.normal(size=len(X)) * 0.08
    train, held = np.arange(90), np.arange(90, 104)
    parts = list(KFold(n_splits=3).split(train))
    monkeypatch.setattr(sweep, "ROOT", tmp_path)
    (tmp_path / "cv").mkdir()
    (tmp_path / "test").mkdir()
    name, seed = "example", 21
    monkeypatch.setitem(sweep.DATA, name, (X, y, ["group", "a", "b"]))
    monkeypatch.setitem(sweep.PARTS, (name, seed), parts + [(train, held)])
    part = dict(dataset=name, seed=seed, folds=[])
    for f, (a, _) in enumerate(parts):
        labels = sweep.aliases(X[a])
        part["folds"].append({"alias": labels})
        for i in sorted(set(labels)):
            sweep.measure((name, seed, f, i))
    records = selection.cv_data(tmp_path, part)
    decisions = selection.choices(part, records)
    grid = [{k: [v] for k, v in params.items()} for params in sweep.GRID]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est = sweep.clone(sweep.wrapper.est).set_params(random_state=seed)
        ref = GridSearchCV(est, grid, cv=3, refit=False, error_score="raise").fit(X[train], y[train])
    scores = ref.cv_results_["mean_test_score"]
    rule = "shared" if len(grid) == 6 else "expanded"
    assert decisions[rule]["index"] == ref.best_index_
    for i in range(len(grid)):
        np.testing.assert_allclose(scores[i], np.mean([records[f, i]["r2"] for f in range(3)]))
    task = (name, seed, -1, int(ref.best_index_))
    sweep.measure(task)
    before = json.loads(sweep.path_for(task).read_bytes())
    y[held] += 500
    sweep.measure(task)
    after = json.loads(sweep.path_for(task).read_bytes())
    assert before["prediction"] == after["prediction"] and before["r2"] != after["r2"]
    assert selection.choices(part, selection.cv_data(tmp_path, part)) == decisions
    with pytest.raises(FileNotFoundError):
        selection.cv_data(tmp_path / "missing", part)


def test_replay_two_small_sample_exceptions():
    """Check the untuned Kepler discrepancy and the fallback in the lowest Bode score."""
    sweep.read_panel()
    for name, seed, index in [("first_principles_kepler", 11284, 5), ("first_principles_bode", 21575, 0)]:
        tr, te = sweep.PARTS[name, seed][-1]
        X, y, _ = sweep.DATA[name]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = sweep.clone(sweep.wrapper.est).set_params(**sweep.GRID[index], random_state=seed)
            model.fit(X[tr], y[tr])
            prediction = model.predict(X[te])
            raw = sweep.beamfeat.BeamFeatRegressor.predict(model, X[te])
        assert not model.fdr_controlled_
        if name.endswith("kepler"):
            trial = next(row for row in model.selection_report_ if row["formula"] == "log(x0)")
            feature = np.log(X[tr, 0])
            stats = [abs(np.corrcoef(feature, yp)[0, 1]) for yp in itertools.permutations(y[tr])]
            assert len(stats) == 24 and sum(v >= stats[0] - 1e-12 for v in stats) == 1
            assert trial["p_value"] == pytest.approx((1 if sweep.VERSION == "090" else 86) / 2001)
        else:
            assert len(raw) == 2 and np.isnan(raw[0]) and X[te[0], 0] == -1000
            assert prediction[0] == pytest.approx(y[tr].mean())
            assert sweep.r2_score(y[te], prediction) == pytest.approx(-199.770612, abs=1e-5)
