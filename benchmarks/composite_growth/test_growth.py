"""Checks of the research-only guards, signals and replayed measurements."""

from __future__ import annotations

import gzip
import json
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from attribute_growth import check_counts, split_record
from growth import alarms, diagnose, evaluate, inspect_box, nested_ratio, stress
from policies import POLICIES, Trial, groups
from report_growth import ARCHIVE, RULES, check, selective
from run_growth import Fixed, digest, make_fit, score
from samples import HERE, MECHANISMS, mechanism

from beamfeat import BeamFeatRegressor, combine, leaf, transform


def fixed(name="weak"):
    (X, y), test, _ = mechanism(name, 0)
    model, _ = make_fit(("mechanism", name, 0, "fixed"), 42, X, y)
    return model, X, y, test["lawful"][0]


def test_explanation_depends_only_on_the_query_row_and_training():
    model, X, y, Q = fixed()
    first = diagnose(model, X, y, Q[:1])[0]
    assert first["divisor"] == "x1" and first["factor"] == 0.5
    assert first["argument"] == pytest.approx(Q[0, 0] / (2 * Q[0, 1]))
    assert first["argument_increase"] == pytest.approx(first["argument"] - np.max(X[:, 0] / (2 * X[:, 1])))
    assert first["train_min_abs"] == pytest.approx(X[:, 1].min())
    assert first["ratio"] == pytest.approx(Q[0, 1] / X[:, 1].min())
    assert first["output_alarm"] and first["feature_warning"]
    repeated = diagnose(pickle.loads(pickle.dumps(model)), X, y, Q)[0]
    for key in first:
        if isinstance(first[key], float):
            assert first[key] == pytest.approx(repeated[key])
        else:
            assert first[key] == repeated[key]
    with pytest.raises(ValueError, match="column"):
        diagnose(model, X, y, Q[:, :-1])
    with pytest.raises(ValueError, match="scale"):
        diagnose(model, X, np.zeros(len(y)), Q)
    with pytest.raises(ValueError, match="ranges"):
        diagnose(model, X * 0.5, y, Q)


def test_box_can_be_clear_with_extreme_finite_growth():
    model, X, y, Q = fixed("strong")
    box = {f"x{j}": (0.5, 1.5) for j in range(4)}
    box["x1"] = (0.014, 1.5)
    info = inspect_box(model, X, y, box)
    assert info["domain"] == "clear" and info["probes"] == 7
    assert info["arguments"][0]["upper"] == pytest.approx(0.75 / 0.014)
    assert any(x["output_alarm"] for x in info["flagged"])
    box["x1"] = (-1, 1)
    crossed = inspect_box(model, X, y, box)
    assert crossed["domain"] == "violation"
    assert crossed["arguments"][0]["upper"] is None
    assert any(r["prediction"] is None for r in crossed["flagged"])
    with pytest.raises(ValueError, match="interval"):
        inspect_box(model, X, y, {"x0": (-1, 1)})


def test_negative_scale_and_named_data():
    X = pd.DataFrame(np.random.default_rng(411).uniform(0.5, 1.5, (200, 2)), columns=["mass", "volume"])
    model = Fixed(selector=None, alpha=0.0)
    ratio = combine("div", leaf("mass"), leaf("volume"))
    model.shortlist = [transform("exp_scaled", ratio, -0.5)]
    y = np.exp(-X.mass / (2 * X.volume))
    model.fit(X, y)
    box = dict(mass=(0.5, 1.5), volume=(0.014, 1.5))
    report = inspect_box(model, X, y, box)
    limits = report["arguments"][0]
    assert limits["upper"] == pytest.approx(-0.5 * 0.5 / 1.5)
    assert limits["lower"] == pytest.approx(-0.5 * 1.5 / 0.014)
    assert not any(r["output_alarm"] for r in report["flagged"])
    with pytest.raises(ValueError, match="order"):
        diagnose(model, X, y, X[["volume", "mass"]])


def test_grouping_uses_unrounded_constants_and_nested_operations():
    a, b = leaf("x0"), leaf("x1")
    q = combine("div", a, b)
    first = transform("inv_shift", b, 0.1250000000001)
    second = transform("inv_shift", b, 0.1250000000002)
    nested = transform("exp", combine("add", a, first))
    assert nested_ratio(nested) and nested_ratio(transform("exp", transform("pow", a, -0.4)))
    assert not nested_ratio(combine("div", transform("exp", a), b))
    assert groups([first, second, nested, q, transform("pow", b, -2.0)]) == [
        (0, 2),
        (1,),
        (0, 2),
        (3, 4),
        (3, 4),
    ]


def test_labels_cannot_change_a_route_or_the_screen():
    model, X, y, Q = fixed()
    trial = Trial(model, X, y)
    before = (trial.drop.copy(), trial.loss.copy(), tuple(model.features_))
    a = score(trial, Q, np.linspace(-1, 1, len(Q)), y.mean(), None)
    b = score(trial, Q, np.linspace(-1e5, 1e5, len(Q)), y.mean(), None)
    for k in POLICIES:
        assert a["measures"][k]["digest"] == b["measures"][k]["digest"]
        assert a["measures"][k]["applied"] == b["measures"][k]["applied"]
    assert before == (trial.drop, trial.loss, tuple(model.features_))
    all_pred = trial.predict(Q)[0]
    single = trial.predict(Q[:1])[0]
    for k in POLICIES:
        assert single[k][0] == pytest.approx(all_pred[k][0])


def test_inverse_ratio_invalid_row_and_saturated_continuation():
    model, X, y, Q = fixed()
    Q[1, 1] = 0
    trial = Trial(model, X, y)
    predicted, _, _, _, alarm = trial.predict(Q[:3])
    assert not alarm[1]
    for key in ("original", "switch", "backup", "cap"):
        assert np.isnan(predicted[key][1])
    flag = next(r for r in diagnose(model, X, y, Q[:3]) if r["row"] == 1)
    assert flag["prediction"] is None and flag["undefined"]
    assert np.isfinite(predicted["original"][[0, 2]]).all()


def test_empty_and_unrelated_terms_have_no_growth():
    x = np.arange(60.0, dtype=float)[:, None]
    model = Fixed(selector=None)
    model.shortlist = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(x, x[:, 0])
    assert not model.features_
    assert diagnose(model, x, x[:, 0], x[:5]) == []
    assert not stress(model, x, 1.0).size
    cutoff = Trial(model, x, x[:, 0])
    for pred in cutoff.predict(x[:2])[0].values():
        np.testing.assert_array_equal(pred, np.full(2, x.mean()))


def test_ordinary_fit_screen_is_shared_and_deterministic():
    rng = np.random.default_rng(41)
    X = rng.uniform(0.5, 1.5, (180, 3))
    y = X[:, 0] / X[:, 1]
    model = BeamFeatRegressor(max_depth=1, random_state=413).fit(X, y)
    initial = repr(model.selection_report_)
    a = Trial(model, X, y)
    b = Trial(model, X, y)
    assert a.drop == b.drop
    assert repr(model.selection_report_) == initial
    assert all(not item["kept"] or item["screened"] for item in model.selection_report_)
    np.testing.assert_array_equal(a.stress_sd, b.stress_sd)
    pred = a.predict(X)[0]["original"]
    assert digest(pred) == digest(model.predict(X))
    assert not alarms(model, evaluate(model, X), pred, y.min(), y.max(), y.std())[0].any()


def test_archived_choices_and_split_pairing():
    records = json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    check(records)
    frame = pd.read_csv(HERE / "scores.csv", keep_default_na=False)
    assert len(frame) == 12984 and set(frame.rule) == set(RULES)
    keys = ["panel", "dataset", "seed", "setting", "view"]
    assert (frame.groupby(keys).rule.nunique() == len(RULES)).all()
    assert (frame[frame.rule == "original"].delta == 0).all()
    assert (frame[frame.rule == "protected"].introduced >= 0).all()
    actual = frame[frame.rule == "selective"].set_index(keys).digest.to_dict()
    for r in records:
        for view, v in r["views"].items():
            idx = tuple(r[k] for k in keys[:-1]) + (view,)
            assert v["measures"][selective(r)]["digest"] == actual[idx]
        if r["panel"] == "mechanism":
            assert r["dataset"] in MECHANISMS
            a, b = r["views"]["lawful"], r["views"]["plateau"]
            assert a["tests"][0] == b["tests"][0]
            # The alarm itself is independent of y. Its agreement with the
            # severe-error label can and should differ across continuations.
            for key, signal in a["detectors"].items():
                assert signal["flagged"] == b["detectors"][key]["flagged"]
            for method in POLICIES:
                assert a["measures"][method]["digest"] == b["measures"][method]["digest"]


def test_response_strata_reconcile_with_every_original_and_refit():
    table = pd.read_csv(HERE / "attribution.csv", keep_default_na=False)
    scores = pd.read_csv(HERE / "scores.csv", keep_default_na=False)
    check_counts(table, scores)
    # No severe error is needed to contribute test rows to the denominator.
    records = json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    sample = next(
        r
        for r in records
        if r["panel"] == "synthetic"
        and r["dataset"] == "interaction"
        and not any(
            v["severe"] or v["undefined"] for p in r["views"].values() for v in p["measures"].values()
        )
    )
    parts = list(split_record(sample))
    assert sum(r["rows"] for r in parts) == sum(p["n"] for p in sample["views"].values())
    assert all(r[k] == 0 for r in parts for k in RULES)


def test_repair_matches_previous_ordinary_fingerprints():
    records = pd.read_csv(HERE / "prediction.csv")
    runs = records.pivot(index=["rows", "overflows"], columns="version", values="digest")
    ok = runs.index.get_level_values("overflows") == 0
    assert ok.sum() == 3 and (~ok).sum() == 3
    np.testing.assert_array_equal(runs.previous[ok], runs.repair[ok])
    assert (runs.previous[~ok] == "ValueError").all()
    assert (runs.repair[~ok].str.len() == 24).all()
