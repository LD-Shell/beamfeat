"""Replay and accounting checks on the saved folds, without rerunning the fits."""

import gzip
import json
from statistics import median

import numpy as np
import pytest
import report
from check_equations import SHAPES, affine_match, parse_formula
from selection import RULES


@pytest.fixture(scope="module")
def fits():
    with gzip.open(report.ARCHIVE, "rt") as f:
        payload = json.load(f)
    yield payload, report.paired(report.unpack(payload))


def test_power_exponents_and_offsets():
    shape = SHAPES["first_principles_kepler"]
    assert affine_match(parse_formula("3.18*x0**1.5 + 0.17"), shape)
    assert not affine_match(parse_formula("3.18*x0**1.5000001 + 0.17"), shape)
    assert not affine_match(parse_formula("3.18*x0**1.5 + x0*1.0e-12"), shape)
    assert not affine_match(parse_formula("0.0"), shape)
    assert affine_match(parse_formula("0.4 + 0.3*2**x0"), SHAPES["first_principles_bode"])
    assert not affine_match(parse_formula("0.4 + 0.3*2**x0"), SHAPES["first_principles_hubble"])


def test_exact_pairing_and_alias_costs(fits):
    payload, frame = fits
    assert set(frame.seed) == {29802, 21575, 11964, 11284, 22118}
    assert set(frame.track) == {"black_box", "first_principles"}
    assert frame.groupby("track").dataset.nunique().to_dict() == {"black_box": 12, "first_principles": 13}
    assert frame[frame.method == "090_shared"].fits.sum() == 1290
    assert frame[frame.method == "091_shared"].fits.sum() == 1290
    assert frame[frame.method == "091_expanded"].fits.sum() == 3510
    assert sum(len(r["cv"]) for r in payload["records"]) == 4800
    for r in payload["records"]:
        # Subsets have the same fold scores and the same cost on the same version.
        assert r["choices"]["default"]["tune"] == 0
        assert r["choices"]["shared"]["fits"] == r["choices"]["shared_small"]["fits"]
        if r["version"] == "091":
            assert r["choices"]["expanded"]["fits"] == r["choices"]["shared"]["fits"] + 6 * len(
                r["part"]["folds"]
            )


def test_selection_tolerance_and_size(fits):
    for r in fits[0]["records"]:
        results = {(f["fold"], f["index"]): f for f in r["cv"]}
        folds = r["part"]["folds"]
        for name, pick in r["choices"].items():
            indices, small = RULES[name]
            if name == "default":
                assert pick["index"] == 5
                continue

            def summary(i, metric):
                return np.mean([results[f, fold["alias"][i]][metric] for f, fold in enumerate(folds)])

            scores = {i: summary(i, "r2") for i in indices}
            target = max(scores.values()) - (0.005 if small else 0)
            assert scores[pick["index"]] >= target - 1e-12
            if small:
                candidates = [summary(i, "nodes") for i in indices if scores[i] >= target]
                assert summary(pick["index"], "nodes") == min(candidates)


def test_summary_splits_and_totals(fits):
    data = fits[1]
    tables, summary = report.summarize(data)
    assert len(tables) == 225 and len(summary) == 18
    assert (summary.split_wins + summary.split_ties + summary.split_losses == summary.splits).all()
    assert (summary.dataset_wins + summary.dataset_ties + summary.dataset_losses == summary.datasets).all()
    np.testing.assert_allclose(summary.total_seconds, summary.tune_seconds + summary.fit_seconds)
    assert (summary[summary.method == report.BASE].mean_split_delta == 0).all()
    for row in summary.itertuples():
        part = data[(data.track == row.track) & (data.method == row.method)]
        assert row.nodes == median(median(group.nodes) for _, group in part.groupby("dataset"))
        assert row.r2 == median(median(group.r2) for _, group in part.groupby("dataset"))
        assert row.fallback_rows == sum(part.undefined)
