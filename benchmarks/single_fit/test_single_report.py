"""Verify raw measurements, paired decision costs and the evaluation boundary."""

import json
from copy import deepcopy

import compare_single as report
import numpy as np
import pandas as pd
import pytest
from nominate import nominate
from panels_single import cases
from settings import HERE, SETTINGS
from study_io import read_gz, verify_history


@pytest.fixture(scope="module")
def fresh():
    return read_gz(report.INDEPENDENT)


@pytest.fixture(scope="module")
def study(fresh):
    historical = read_gz(report.HISTORICAL)
    matched, scored = verify_history(historical)
    assert matched >= scored >= 395 * 3
    frame = pd.concat([report.historical(historical), report.independent(fresh)], ignore_index=True)
    return report.tables(frame, fresh["nomination"]["choices"])


def test_frozen_decisions(fresh):
    frozen = json.loads((HERE / "nominations.json").read_bytes())
    assert fresh["nomination"] == nominate(fresh["development"], fresh["validation"]) == frozen
    for stage in ("development", "validation", "final", "controls"):
        runs = [r for r in fresh[stage] if r["version"] == "091"]
        assert {(r["dataset"], r["seed"]) for r in runs} == set(cases(stage))
        # Tiny grouped problems can repeat a train sample. Identify the scheduled trials by seed.
        assert len(runs) == len(cases(stage))
        synth = [r for r in runs if r["panel"] != "real"]
        assert len({tuple(r["digests"][:2]) for r in synth}) == len(synth)
        assert all(set(SETTINGS) <= set(r["models"]) for r in runs)
    for row in fresh["final"]:
        expected = report.validate_grid(row)
        poisoned = deepcopy(row)
        for model in poisoned["models"].values():
            model["r2"] = -1e12
            model["exact"] = False
        assert report.validate_grid(poisoned) == expected
        if row["version"] == "091":
            records = {r["method"]: r for r in report.fresh_rows(row)}
            assert records["091_trig_two"]["nodes"] == min(
                records[k]["nodes"] for k in ("091_trig", "091_trig_fold")
            )
            settings = {expected["trig"], expected["fold"]}
            extra = sum(
                row["models"][s]["fit"] + int(len(settings) > 1) * row["models"][s]["export"]
                for s in settings
            )
            fold_cost = records["091_trig_fold"]["total"] - records["091_trig_fold"]["fit"]
            assert np.isclose(records["091_trig_two"]["total"], extra + fold_cost)


def test_references_and_reports(study):
    frame = study["splits"]
    base = frame[frame.method == "090_shared"]
    assert len(base) == 395 + 131 and (base.delta_r2 == 0).all()
    assert len(frame) == 395 * 24 + (30 + 33) * 15 + 131 * 20 + 132 * 19
    assert (frame[frame.method.isin(SETTINGS)].refits == 1).all()
    old = frame[frame.stage == "historical"]
    for method in ("balanced", "compact", "minimal"):
        candidate = old[old.method == method].sort_values(report.KEY)
        assert len(candidate) == 395 and (candidate.total == candidate.fit).all()
    s = study["summary"]
    assert (s.pairs == s.wins + s.ties + s.losses).all()
    assert (s[(s.stage == "final") & (s.track == "synthetic")].checkable == 48).all()
    assert (s[s.track == "feynman"].checkable == 45).all()
    assert s[s.track.str.endswith("_all")].low.isna().all()
    assert (s[s.method == "balanced"].cpu_balanced == 1).all()
    g = study["controls"]
    assert (g.loc[g.track == "null", "trials"] == 120).all()
    assert (g.low <= g.rate + 1e-12).all() and (g.high >= g.rate - 1e-12).all()


def test_full_costs_against_reference(study):
    frame = study["splits"]
    for r in study["summary"].itertuples():
        if r.track.endswith("_all"):
            continue
        rows = frame[(frame.stage == r.stage) & (frame.track == r.track)]
        a = rows[rows.method == r.reference].set_index(report.KEY)
        b = rows[rows.method == r.method].set_index(report.KEY)
        assert a.index.equals(b.index)
        assert np.isclose((b.r2 - a.r2).mean(), r.mean_delta)
        assert np.isclose(b.total.sum() / a.total.sum(), r.cpu_ratio)
        assert np.isclose(b.groupby(level="dataset").nodes.median().median(), r.nodes)


def test_diagnostics_cover_every_flagged_pair(study, fresh):
    frame = study["splits"]
    keys = ["dataset", "seed", "method"]
    fixed = frame[frame.method.isin(SETTINGS)].set_index(keys)
    final = fixed[fixed.stage == "final"]
    wide = fixed[(fixed.stage == "historical") & (fixed.track == "wide")]
    for name, panel in (("wide", wide), ("final", final)):
        expected = set(panel[panel.r2 < -1].index)
        if name == "final":
            results = panel.r2.unstack()
            for old, new in fresh["nomination"]["choices"].items():
                flag = results[new] - results[old] < -0.05
                expected.update((*k, m) for k in results[flag].index for m in (old, new))
        diagnostic = pd.read_csv(HERE / f"{name}_errors.csv").set_index(keys)
        assert diagnostic.index.is_unique and set(diagnostic.index) == expected
        assert diagnostic.test_pos.between(0, diagnostic.test_n - 1).all()
        assert diagnostic.fraction.between(0, 1).all()
        np.testing.assert_allclose(diagnostic.r2, panel.loc[diagnostic.index, "r2"])
        divisors = diagnostic[diagnostic.divisor.notna()]
        np.testing.assert_allclose(divisors.ratio, divisors.test_value / divisors.minimum_train)

    screen = pd.read_csv(HERE / "kepler_screen.csv")
    by_fit = screen.groupby(keys)
    assert len(by_fit) == 5 * len(SETTINGS)
    assert (by_fit.size() == by_fit.candidates.first()).all()
    assert (by_fit.kept.sum() == by_fit.terms.first()).all()
    assert (screen.screened | ~screen.kept).all()
    physics = fixed[fixed.track == "first_principles"]
    np.testing.assert_allclose(by_fit.r2.first(), physics.loc[by_fit.size().index, "r2"])
