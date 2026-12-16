"""Partition, search and selection checks that do not read evaluation scores."""

import json

import fresh
import numpy as np
import pytest
from compare_single import validate_grid
from nominate import CANDIDATES, nominate, stage_data
from panels_single import LAWS, REAL, STAGES, cases, split
from settings import OLD_IDS, SETTINGS, params


def test_design_and_nomination():
    for mapping in (LAWS, REAL):
        keys = [name for group in mapping.values() for name in group]
        assert len(keys) == len(set(keys))
    assert [len(cases(stage)) for stage in STAGES] == [30, 33, 131, 132]
    assert len(SETTINGS) == len(set(SETTINGS.values())) == 15
    for role, entries in CANDIDATES.items():
        assert role not in entries and all(k in SETTINGS for k in entries)

    def trial(panel, winner):
        return dict(panel=panel, models={k: dict(r2=int(k == winner), nodes=5) for k in SETTINGS})

    dev = [trial("synthetic", "A"), trial("real", "B")]
    val = [trial("synthetic", "B"), trial("real", "C")]
    results = nominate(dev, val)
    assert results["choices"]["balanced"] == "B"  # C was absent from the shortlist.
    with pytest.raises(ValueError):
        stage_data(None, "final")


def test_group_split():
    groups = np.repeat(np.arange(18), 5)
    data = {"attenu": np.column_stack([groups, np.arange(90), np.arange(90) ** 2])}
    X, y, Xt, yt, cv, info = split("final", "attenu", 0, data)
    assert X.shape[1] == 1 and info["condition"] == "grouped"
    assert not set(X.ravel() // 5) & set(Xt.ravel() // 5)
    assert len(y) + len(yt) == 90
    for tr, va in cv:
        assert not set(X[tr, 0] // 5) & set(X[va, 0] // 5)


def test_fixed_choices_match_the_release_grid():
    assert fresh.sweep.VERSION == "091"
    for i, method in OLD_IDS.items():
        config = params(method)
        for k, v in fresh.sweep.GRID[i].items():
            assert config[k] == v
        if method not in ("B", "C"):
            assert "fitted_ops" not in config
    assert params("D")["beam_width"] == 25
    assert params("E")["fitted_ops"][-2:] == ("sin_scaled", "cos_scaled")
    assert params("minimal3t")["preset"] == "minimal"


def test_selection_precedes_outer_prediction(tmp_path, monkeypatch):
    # A development problem exercises the full tuning code with new test rows.
    X, y, Xt, yt, cv, info = split("development", "cube_difference", 0, {})
    monkeypatch.setattr(fresh, "ROOT", tmp_path)
    (tmp_path / "final").mkdir()
    monkeypatch.setattr(fresh, "split", lambda *args: (X, y, Xt, yt, cv, info))
    job = ("final", "cube_difference", 0)
    path = fresh.result_path(*job)
    original = fresh.harness.evaluate

    def guard(*args):
        assert path.with_suffix(".choices.json").is_file()
        return original(*args)

    monkeypatch.setattr(fresh.harness, "evaluate", guard)
    fresh.run(job)
    a = json.loads(path.read_bytes())
    validate_grid(a)
    assert fresh.resume(job) == (job[1], job[2], "saved")
    Xt *= 1.8
    yt += 50
    fresh.run(job)
    b = json.loads(path.read_bytes())
    assert validate_grid(a) == validate_grid(b)
    assert a["decision"]["nodes"] == b["decision"]["nodes"]
    assert a["digests"][:2] == b["digests"][:2] and a["digests"][2:] != b["digests"][2:]
    for name, m in a["models"].items():
        assert m["formula"] == b["models"][name]["formula"]
    assert a["models"]["balanced"]["r2"] != b["models"]["balanced"]["r2"]
