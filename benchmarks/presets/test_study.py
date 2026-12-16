"""Protocol invariants. No independent scores enter the ranking tests."""

from __future__ import annotations

import json
from collections import Counter

import numpy as np
import pytest
from diagnose import cosine, divisor_ratio, refit_without
from evaluate import measure, read
from explore_presets import study
from limits import CROSSED, contrasts, interactions
from panels import HERE, LAWS, data, jobs, pool_id
from report_presets import bootstrap, wilson
from search_space import settings
from select_presets import admissible_default, paired, penalty, stats

from beamfeat import BeamFeatRegressor, combine, leaf


def test_disjoint_laws_and_pool_counts():
    assert len({key for group in LAWS.values() for key in group}) == sum(map(len, LAWS.values()))
    for stage, n, s in (
        ("development", 72, 1),
        ("validation", 90, 2),
        ("final", 288, 2),
        ("control", 144, 1),
    ):
        groups = Counter(map(pool_id, jobs(stage, {})))
        assert len(groups) == n
        assert set(groups.values()) == {s}
    assert len(settings()) == 71
    assert len({tuple(sorted(d.items())) for d in settings().values()}) == 71
    for config in settings().values():
        assert not (
            {"target_fdr", "selection_correction", "selector", "selection_holdout", "alpha"} & config.keys()
        )
        BeamFeatRegressor(**config)._validate_complexity()


def test_equal_pools_disjoint_halves_independent_seeds():
    first, second, *_ = jobs("validation", {})
    assert pool_id(first) == pool_id(second)
    X, y, Xt, yt, seed, _, _ = data(first, {})
    U, v, Ut, vt, other, _, _ = data(second, {})
    assert seed != other
    assert set(map(tuple, X)).isdisjoint(map(tuple, Xt))
    assert dict(zip(map(tuple, np.vstack([X, Xt])), np.r_[y, yt])) == dict(
        zip(map(tuple, np.vstack([U, Ut])), np.r_[v, vt])
    )
    np.testing.assert_array_equal(X, data(first, {})[0])


def test_public_presets_match_the_settings_frozen_before_final_evaluation():
    frozen = json.loads((HERE / "frozen.json").read_text())
    assert set(frozen) == {"default", "compact", "minimal"}
    for name, overrides in frozen.items():
        model = BeamFeatRegressor(preset=name)
        expected = BeamFeatRegressor(**overrides)
        assert model._validate_complexity() == expected._validate_complexity()
        assert set(overrides) <= {"beam_width", "node_penalty", "beam_penalty"}


def test_test_response_and_reference_cannot_affect_fit():
    X, y, Xt, yt, seed, truth, proxies = data(next(jobs("development", {})), {})
    params = {"max_depth": 1, "beam_width": 12, "equation_selection": "path"}
    left = measure(X, y, Xt, yt, seed, truth, proxies, params, audit=True)
    right = measure(X, y, Xt, 1 - yt, seed, [], set(), params, audit=True)
    assert left["r2"] != right["r2"]
    for key in ("screen", "allocation", "prediction", "features", "choice", "nodes"):
        assert left[key] == right[key]
    assert left["basis"] is True and not left["identity"]


def test_pairing_requires_matching_seeds_and_complete_cells():
    row = dict(id="s00", pool="p", split=0, trial=0, seed=42, n=6, p=2, test=6)
    changed = dict(row, id="s01")
    assert len(list(paired([row, changed], "s00"))) == 2
    for invalid in ([row, row], [row, dict(changed, seed=21)], [row, changed, dict(row, split=1)]):
        with pytest.raises(AssertionError):
            list(paired(invalid, "s00"))


@pytest.mark.parametrize(("stage", "splits"), [("final", 616), ("control", 144), ("repeat", 96)])
def test_plain_and_default_agree_on_all_recorded_outcomes(stage, splits):
    skip = {"id", "settings", "cpu", "seconds", "peak_mib"}
    matches = list(paired(read(stage), "baseline"))
    assert len(matches) == 4 * splits
    assert {r["id"] for r, _ in matches} == {"baseline", "default", "compact", "minimal"}
    for row, base in matches:
        assert row["allocation"] == base["allocation"] and row["reserved"] == 0
        if row["id"] == "default":
            assert row.keys() == base.keys()
            assert all(row[key] == base[key] for key in row.keys() - skip)


def test_crossed_contrasts_hold_one_limit_fixed():
    assert CROSSED == {
        "width_only": {"beam_width": 25, "max_features": 50},
        "cap_only": {"beam_width": 50, "max_features": 25},
    }
    row = dict(
        pool="p",
        panel="real",
        family="f",
        split=0,
        trial=0,
        seed=10,
        n=20,
        p=3,
        test=7,
        allocation="a",
        reserved=0,
        nodes=4,
        terms=1,
        undefined=0,
        screen="s",
        prediction="d",
        cpu=1,
        seconds=1,
        rmse=1,
    )
    scores = dict(default=0.5, width_only=0.4, cap_only=0.3, compact=0.0)
    rows = [dict(row, id=k, r2=v) for k, v in scores.items()]
    diffs = {(r["reference"], r["comparison"]): r["mean_delta"] for r in contrasts(rows)}
    assert len(diffs) == 5
    assert diffs["cap_only", "compact"] == pytest.approx(-0.3)
    assert diffs["width_only", "compact"] == pytest.approx(-0.4)
    effect = next(interactions(rows))
    assert effect["mean"] == pytest.approx(-0.2)
    assert effect["low"] is effect["high"] is None
    rows[-1]["allocation"] = "b"
    with pytest.raises(AssertionError):
        list(contrasts(rows))


def test_viewer_marks_warnings_and_keeps_post_hoc_comparisons_separate():
    real = [r for r in read("final") if r["panel"] == "real"]
    errors = {(r["family"], r["split"], r["id"]): {"warned": str(r["id"] == "minimal")} for r in real}
    rows = list(study(real, errors=errors))
    assert len(rows) == 40
    for name, (_, _, detail, n, p, scores) in rows:
        assert name == "real" and n > 0 and p > 0
        assert detail.endswith("Extrapolation warning for minimal")
        assert set(scores) == {"default", "compact", "minimal"}
    extra = [dict(r, id=key) for r in real if r["id"] == "default" for key in CROSSED]
    for name, (_, _, detail, _, _, scores) in study(real + extra, limits=True):
        assert name == "limits_real" and "Post hoc" in detail
        assert set(scores) == {"default", "compact", *CROSSED}


def test_ranking_charges_large_losses_and_extra_complexity():
    def item(f, r2, nodes):
        return dict(family=f, r2=r2, nodes=nodes, structure=True, undefined=0, test=20, cpu=0.1)

    good, bad = item("a", 0.9, 8), item("b", 0.5, 4)
    base = stats([(good, good), (bad, bad)])
    candidate = stats([(item("a", 0.92, 5), good), (item("b", 0.49, 2), bad)])
    assert candidate["ratio"] == pytest.approx(7 / 12)
    assert penalty(candidate, "compact") < penalty(base, "compact")
    assert not admissible_default({"real": base})
    assert not admissible_default({"real": dict(candidate, worst=-0.02)})
    for field, val in [("recovery", -0.1), ("cpu", 2.0), ("tail", -0.1), ("undefined", 0.2), ("mean", -0.1)]:
        assert penalty(dict(candidate, **{field: val}), "compact") > penalty(candidate, "compact")


def test_bootstrap_keeps_repeats_together_in_each_family():
    rows = [
        dict(pool=f"{law}_{j}", family=law, split=s, panel="synthetic")
        for law in ("a", "b")
        for j in range(3)
        for s in range(2)
    ]
    indices = bootstrap(rows, draws=200)
    assert np.array_equal(indices, bootstrap(rows, draws=200))
    assert np.all(indices[:, ::2] + 1 == indices[:, 1::2])
    assert np.all(indices[:, :6] < 6) and np.all(indices[:, 6:] >= 6)
    assert bootstrap(rows[:2]) is None
    assert wilson(0.0, 120)[0] == pytest.approx(0.0)
    assert wilson(0.01, 120)[1] < 0.10 < wilson(0.2, 120)[0]


def test_cosine_stress_and_divisor_measure(capsys):
    cosine()
    results = capsys.readouterr().out
    assert "end 2.0 admissible on search rows True" in results
    assert "end 2.12 admissible on search rows False" in results
    node = combine("div", leaf("x0"), leaf("x1"))
    train = np.array([[1.0, 2.0], [3.0, 4.0]])
    test = np.array([[5.0, 0.4], [2.0, -0.3]])
    ratio, name = divisor_ratio(node, train, test, 1)
    assert name == "x1" and ratio == pytest.approx(0.15)


def test_drop_refit_uses_training_scaler_and_keeps_undefined_rows():
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler

    X, y, Xt, _, seed, _, _ = data(next(jobs("development", {})), {})
    model = BeamFeatRegressor(random_state=seed, parsimony=None, max_depth=1, beam_width=12).fit(X, y)
    assert len(model.features_) >= 2
    training = model._apply(X)[:, 1:]
    test = model._apply(Xt)
    test[0, 1] = np.nan
    dropped = refit_without(model, X, y, test, 0)
    scale = StandardScaler().fit(training)
    direct = RidgeCV(alphas=np.logspace(-4, 4, 41)).fit(scale.transform(training), y)
    assert dropped[0] == pytest.approx(y.mean())
    np.testing.assert_allclose(dropped[1:], direct.predict(scale.transform(test[1:, 1:])))
