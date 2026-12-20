"""Replay the paired decisions and verify the archived comparison."""

import gzip
import json
from statistics import mean

import finalists
import numpy as np
import pandas as pd
import pytest
import report_size as report
import review_changes
from inputs import STUDIES, folds
from size_rules import GRIDS, PRESETS


@pytest.fixture(scope="module")
def records():
    return json.loads(gzip.decompress(report.ARCHIVE.read_bytes()))


@pytest.fixture(scope="module")
def frame(records):
    return report.audit(records)


def test_eligible_uses_only_inner_scores(records):
    by_id = {(r["study"], r["dataset"], r["seed"]): r for r in records}
    for study in STUDIES:
        for part, cv in folds(study)[1]:
            data = by_id.pop((study, part["dataset"], part["seed"]))
            decision = data["decision"]
            results = {(r["fold"], r["index"]): r for r in cv}
            scores = {}
            for i in range(12):
                scores[i] = mean(results[j, f["alias"][i]]["r2"] for j, f in enumerate(part["folds"]))
            aliases = decision["aliases"]
            sizes = {f["index"]: f["nodes"] for f in data["refits"]}
            needed = set(PRESETS.values())
            for grid, ids in GRIDS.items():
                cutoff = max(scores[j] for j in ids) - 0.005
                eligible = [i for i in ids if scores[i] >= cutoff]
                expected = min(eligible, key=lambda i: (sizes[aliases[i]], -scores[i], ids.index(i)))
                assert decision["picks"][grid + "_refit"] == expected
                needed.update(eligible)
            assert set(sizes) == {aliases[i] for i in needed}
    assert not by_id


def test_fixed_presets_and_replication(frame):
    assert len(frame) == 395 * 19
    prior = pd.read_csv(report.paper.HERE / "splits.csv")
    prior["method"] = prior.method.replace({"091_" + k: "091_" + v for k, v in report.PREVIOUS.items()})
    keys = [*report.shared.KEY, "method"]
    pair = prior.merge(frame, validate="one_to_one", on=keys, suffixes=("_a", "_b"))
    assert len(pair) == 395 * 9
    for key in ["index", "prediction", "terms", "nodes", "undefined", "fits"]:
        assert pair[key + "_a"].equals(pair[key + "_b"])
    for key in ["r2", "tune", "rmse", "mae"]:
        np.testing.assert_allclose(pair[key + "_a"], pair[key + "_b"], atol=1e-11, rtol=1e-10)
    for name, i in PRESETS.items():
        p = frame[frame.method == "091_" + name]
        assert len(p) == 395 and (p["index"] == i).all()
        assert p.cv_r2.isna().all() and p.cv_nodes.isna().all()
        assert (p.total == p.fit).all() and (p.refits == 1).all()
    check = frame[frame.method == "091_shared"]
    assert check.same_predictions.all() and (check.delta_nodes == 0).all()
    assert (
        frame.loc[frame.study != "srbench", "terms"] <= frame.loc[frame.study != "srbench", "screened"]
    ).all()


def test_tables_and_costs(frame):
    tables = report.tables(frame)
    assert len(tables["summary"]) == 9 * 19
    assert len(tables["datasets"]) == 79 * 19
    changes = tables["changes"]
    assert len(changes) == 11 * 5 * 3
    assert changes.loc[changes.comparison.str.endswith("_refit"), "larger"].sum() == 0
    assert ((changes.wins + changes.ties + changes.losses) == changes.pairs).all()
    assert (changes.loc[changes.track.str.endswith("_all"), "p025"].isna()).all()
    assert (tables["outcomes"].query("draws == 'all'").checkable == 45).all()
    for grid in GRIDS:
        data = [
            frame[frame.method == "091_" + grid + suffix].set_index(report.shared.KEY)
            for suffix in ("", "_fold", "_refit")
        ]
        score, fold, refit = data
        assert (score.cv_r2 >= refit.cv_r2).all()
        assert (score.cv_r2 - 0.005 <= refit.cv_r2).all()
        assert (fold.cv_nodes <= refit.cv_nodes).all()
        assert (fold.fold_cpu >= score.fold_cpu).all()
        assert (refit.fold_cpu == score.fold_cpu).all()
        assert (refit.refit_cpu >= refit.fit).all()
        assert (refit.nodes <= np.minimum(score.nodes, fold.nodes)).all()
        assert refit.refits.between(1, len(GRIDS[grid])).all()


def test_two_finalists(frame, records):
    selected = finalists.replay(frame, records)
    assert len(selected) == 395 * 5
    assert selected.refits.between(1, 2).all()
    assert len(list(finalists.summarize(frame, selected))) == 11 * 5
    for grid, group in selected.groupby("grid"):
        get = frame[frame.method.isin(["091_" + grid, "091_" + grid + "_fold"])]
        smallest = get.groupby(report.shared.KEY).nodes.min()
        assert smallest.equals(group.set_index(report.shared.KEY).nodes)


def test_review_matches_all_changed_predictions(frame):
    review = pd.DataFrame(review_changes.changes(frame))
    assert not review.duplicated([*report.shared.KEY, "grid"]).any()
    primary = frame.set_index([*report.shared.KEY, "method"])
    for grid in GRIDS:
        a = primary.xs("091_" + grid + "_fold", level="method")
        b = primary.xs("091_" + grid + "_refit", level="method")
        pairs = review[review.grid == grid].set_index(report.shared.KEY).sort_index()
        differences = (b.r2 - a.r2)[b.prediction != a.prediction].sort_index()
        assert pairs.index.equals(differences.index)
        np.testing.assert_allclose(pairs.delta, differences)
        assert (pairs.loc[pairs.all_constant, "refit_cv_max_terms"] == 0).all()
