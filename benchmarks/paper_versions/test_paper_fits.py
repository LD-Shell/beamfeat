"""Check the splits, model seed, exported sizes and training-only selection."""

import json

import numpy as np
import paper_fits as runner
import pytest
from paper_choices import ALL, TRIG, choose
from sklearn.model_selection import KFold

sweep = runner.sweep


@pytest.mark.parametrize("study", ["suite", "feynman", "independent"])
def test_matches_reference_partitions(study):
    for name, X, y, _ in runner.sources(study):
        for rep in range(5):
            a, b = runner.rows(study, len(y), rep)
            assert not set(a) & set(b)
            if study == "suite":
                A, c, B, d, *_ = runner.H.load_item(study, f"{name}:{rep}")
            else:
                A, c, B, d, *_ = runner.reference.data(study, f"{name}:{rep}")
            for actual, expected in zip((X[a], y[a], X[b], y[b]), (A, c, B, d), strict=True):
                np.testing.assert_array_equal(actual, expected)


def test_eight_settings_exclude_compact_and_minimal():
    assert TRIG == (0, 1, 2, 3, 4, 5, 10, 11)
    folds = [dict(alias=list(range(12))) for _ in range(3)]
    part = dict(dataset="toy", seed=3, folds=folds)
    rows = [
        dict(dataset="toy", seed=3, fold=f, index=i, r2=score, nodes=nodes, fit=1, score=2, export=3)
        for f in range(3)
        for i, (score, nodes) in enumerate([(0.7, 30)] * 6 + [(0.99, 1)] * 4 + [(0.91, 64), (0.906, 7)])
    ]
    decisions = choose(part, rows)
    assert decisions["expanded"]["index"] == 6
    assert decisions["trig"]["index"] == 10
    assert decisions["trig_small"]["index"] == 11
    assert decisions["trig_small"]["tune"] == 24 * 6
    assert decisions["trig"]["tune"] == 24 * 3
    with pytest.raises(AssertionError):
        choose(part, rows[1:])


def test_outer_holdout_cannot_change_fit(tmp_path, monkeypatch):
    key = "feynman_ohmic_power"
    _, X, y, _ = next(r for r in runner.sources("feynman") if r[0] == "ohmic_power")
    rep = 3
    tr, te = runner.rows("feynman", len(y), rep)
    folds = [(tr[i], tr[j]) for i, j in KFold(3).split(tr)]
    np.testing.assert_array_equal(np.concatenate([v for _, v in folds]), tr)
    monkeypatch.setattr(sweep, "ROOT", tmp_path)
    (tmp_path / "test").mkdir()
    (tmp_path / "cv").mkdir()
    monkeypatch.setitem(sweep.DATA, key, (X, y, ["x0", "x1"]))
    monkeypatch.setitem(sweep.PARTS, (key, rep), [*folds, (tr, te)])
    monkeypatch.setitem(runner.SEEDS, (key, rep), 0)
    monkeypatch.setitem(runner.TOKENS, key, None)

    def run(fold):
        task = (key, rep, fold, 5)
        runner.fit(task)
        return json.loads(sweep.path_for(task).read_bytes())

    before, final = run(0), run(-1)
    assert "exact" not in before and final["exact"] and final["nodes"] > final["terms"]
    X[te] *= 2
    y[te] += 10
    after, changed = run(0), run(-1)
    assert all(before[k] == after[k] for k in ("r2", "prediction", "nodes", "terms"))
    assert final["formula"] == changed["formula"] and final["r2"] != changed["r2"]
    direct = sweep.wrapper.BeamFeatRegressor(random_state=0).fit(X[tr], y[tr])
    assert str(sweep.equation(direct)) == final["formula"]


def test_classification_does_not_use_regression_presets():
    import classifier

    for i in classifier.INDICES:
        assert "preset" not in sweep.GRID[i]
    assert set(ALL["shared"][0]) <= set(classifier.INDICES)
