"""Integration checks using the release harness and 0.9.1.dev0."""

import json

import numpy as np
import pytest
import run_refits as runner
from inputs import folds
from size_rules import summarize_folds


def test_outer_holdout_is_only_used_after_choices(tmp_path, monkeypatch):
    sweep = runner.sweep
    key, rep = "feynman_ohmic_power", 3
    _, X, y, _ = next(r for r in runner.paper_fits.sources("feynman") if r[0] == "ohmic_power")
    tr, te = runner.paper_fits.rows("feynman", len(y), rep)
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    (tmp_path / "feynman").mkdir()
    monkeypatch.setitem(sweep.DATA, key, (X, y, ["x0", "x1"]))
    monkeypatch.setitem(sweep.PARTS, (key, rep), [(tr, te)])
    monkeypatch.setitem(runner.paper_fits.TOKENS, key, None)
    part, cv = next((p, rows) for p, rows in folds("feynman")[1] if (p["dataset"], p["seed"]) == (key, rep))
    assert sweep.digest(tr) == part["train"] and sweep.digest(te) == part["test"]
    task = ("feynman", key, rep, part["state"], summarize_folds(part, cv))
    dest = runner.path_for(task)
    path = dest.with_suffix(".choices.json")
    original = runner.evaluate

    def guarded(*args):
        assert path.exists() and len(json.loads(path.read_bytes())["picks"]) == 18
        return original(*args)

    monkeypatch.setattr(runner, "evaluate", guarded)
    runner.run_split(task)
    before = json.loads(dest.read_bytes())
    X[te] *= 1.5
    y[te] += 200
    runner.run_split(task)
    after = json.loads(dest.read_bytes())
    assert before["decision"] == after["decision"] == json.loads(path.read_bytes())
    assert [r["formula"] for r in before["refits"]] == [r["formula"] for r in after["refits"]]
    assert before["results"]["5"]["r2"] != after["results"]["5"]["r2"]
    with pytest.raises(ValueError):
        runner.locked(path, {})
    # Changing fit order and removing the held-out rows cannot affect selection.
    models, fits, decision = runner.fit_candidates(X[tr], y[tr], task[3], task[4], 135)
    assert decision == before["decision"]
    for f in before["refits"]:
        model = models[f["index"]]
        assert fits[f["index"]]["formula"] == f["formula"]
        assert sweep.nodes(sweep.equation(model)) == f["nodes"]
        np.testing.assert_equal(len(model.features_), f["terms"])
