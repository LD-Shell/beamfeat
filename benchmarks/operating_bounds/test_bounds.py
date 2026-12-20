"""Independent consistency checks on the operating bounds study."""

import gzip
import json

import numpy as np
import pandas as pd
import pytest
from design import HERE, LAWS, RULES, synthetic
from report_bounds import ARCHIVE, check


def frame(name):
    return pd.read_csv(HERE / f"{name}.csv", keep_default_na=False, na_values=[""])


def test_screens_fingerprints_and_baselines():
    records = json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    check(records)
    first = records[0]
    first["models"]["original"]["screen"] = "changed"
    with pytest.raises(AssertionError):
        check(records)


def test_all_views_paired_and_clean_labels_separate():
    f = frame("splits")
    assert len(f) == 4544
    keys = ["panel", "dataset", "seed", "setting", "view"]
    assert f.groupby(keys).size().eq(len(RULES)).all()
    assert f.groupby(keys).screen.nunique().eq(1).all()
    assert f.groupby(keys).prediction.nunique().max() > 1
    eligible = (f.panel == "synthetic") & ~f.noisy
    assert (f.exact.notna() == eligible).all()
    r = f.pivot(index=keys, columns="rule", values="r2")
    d = f.pivot(index=keys, columns="rule", values="delta")
    np.testing.assert_allclose(r.sub(r.original, axis=0), d, rtol=1e-6, atol=1e-10)
    assert f[f.rule == "original"].delta.eq(0).all()
    assert f[f.panel == "null"].groupby("seed").screened.nunique().eq(1).all()


def test_input_box_and_labels_precede_query():
    for name in LAWS:
        for seed in range(12):
            (X, y), tests, box, noisy = synthetic(name, seed)
            assert len(X) == len(y)
            assert (seed >= 6) == noisy
            for q, actual in tests.values():
                assert np.isfinite(actual).all() and not np.array_equal(X, q)
                for j, (lo, hi) in enumerate(box.values()):
                    assert np.all((q[:, j] >= lo) & (q[:, j] <= hi))
            assert not np.intersect1d(X[:, 1], tests["tail"][0][:, 1]).size


def test_abstentions_do_not_become_correct_predictions():
    actions = frame("actions")
    assert (actions.accepted <= actions.rows - actions.undefined).all()
    clips = actions[actions.trigger == "clip"]
    assert len(clips) == 384 and clips.accepted.eq(clips.rows - clips.undefined).all()
    mask = actions[actions.trigger != "clip"]
    assert (mask.missed <= mask.accepted).all()
    assert (mask.base_severe - mask.missed <= mask.rows - mask.accepted).all()
    assert set(mask.trigger) == {"input", "feature", "shift"}


def test_replayed_controls_and_retries():
    earlier = frame("earlier")
    paired = earlier[earlier.panel == "mechanism"].groupby(["dataset", "seed"])
    assert paired.digest.nunique().eq(1).all()
    assert paired.budget.nunique().eq(1).all()
    historical = earlier[earlier.dataset == "ratio_products"]
    assert len(historical) == 2 and (historical["shift"] > 30).all()
    np.testing.assert_allclose(historical.test_box, historical.x6_only)
    time = frame("arithmetic")
    by_case = time.groupby(["retries", "distinct"])
    assert by_case.digest.nunique().eq(1).all()
    assert by_case.version.nunique().eq(2).all()
