"""Check the saved paper and SRBench measurements without loading estimators."""

from statistics import mean

import numpy as np
import pandas as pd
import paper_report as report
import pytest
from paper_choices import ALL, HERE, SHARED_CODE, STUDIES, TRIG


@pytest.fixture(scope="module")
def runs():
    return {s: report.read(s) for s in STUDIES}


@pytest.fixture(scope="module")
def data(runs):
    frame = pd.concat([report.unpack(s, records) for s, records in runs.items()], ignore_index=True)
    return report.tables(frame)


def test_eight_choices_and_costs(runs):
    for study in runs.values():
        for r in study["records"]:
            if r["version"] == "090":
                assert not set(r["choices"]) & {"trig", "trig_small"}
                continue
            lookup = {(x["fold"], x["index"]): x for x in r["cv"]}
            folds = r["part"]["folds"]
            nominal = {i: [lookup[f, row["alias"][i]] for f, row in enumerate(folds)] for i in TRIG}
            scores = {i: mean(x["r2"] for x in nominal[i]) for i in TRIG}
            best = max(scores.values())
            sizes = {i: sum(x["nodes"] for x in nominal[i]) for i in TRIG}
            for rule in ("trig", "trig_small"):
                limited = ALL[rule][1]
                eligible = [i for i in TRIG if scores[i] >= best - (0.005 if limited else 0)]
                index = min(eligible, key=lambda i: (sizes[i], -scores[i], i)) if limited else eligible[0]
                choice = r["choices"][rule]
                assert choice["index"] == index
                assert choice["fits"] == r["choices"]["shared"]["fits"] + 2 * len(folds)
                unique = {(x["fold"], x["index"]) for i in TRIG for x in nominal[i]}
                keys = ("fit", "score", "export") if limited else ("fit", "score")
                assert np.isclose(choice["tune"], sum(lookup[k][m] for k in unique for m in keys))


def test_all_panels_and_sizes(data):
    frame = data["splits"]
    assert frame.groupby("track").dataset.nunique().to_dict() == {
        "core": 10,
        "boundary": 2,
        "robustness": 6,
        "real": 6,
        "independent": 9,
        "wide": 9,
        "feynman": 12,
        "black_box": 12,
        "first_principles": 13,
    }
    assert len(frame) == (270 + 125) * 11
    assert (frame.nodes >= 1).all()
    assert frame[frame.study == "feynman"].exact.notna().sum() == 45 * 11
    assert (frame[frame.study == "suite"].state == frame[frame.study == "suite"].seed).all()
    assert (frame[frame.study.isin(["feynman", "independent", "wide"])].state == 0).all()
    assert (frame.loc[~frame["index"].isin([10, 11]), "trig_terms"] == 0).all()
    assert (frame[frame.method == "090_shared"].delta_r2 == 0).all()
    for method in frame.method.unique():
        by_method = frame[(frame.method == method) & (frame.track == "wide")]
        assert len(by_method) == 45 and by_method.p.max() == 4088
        assert by_method.n.max() == 7500


def test_paper_measures_and_classification(data):
    outcomes = pd.DataFrame(report.paper_outcomes(data["splits"]))
    assert len(outcomes) == 22
    assert (outcomes.exact <= outcomes.checkable).all()
    assert set(outcomes.checkable) == {9, 45}
    assert set(outcomes.physics_count) == {12, 60}
    summary = data["summary"].set_index(["method", "track"])
    for row in outcomes[outcomes.draws == "all"].itertuples():
        for track in ("core", "real"):
            assert getattr(row, track + "_nodes") == summary.loc[(row.method, track), "nodes"]
            assert np.isclose(getattr(row, track + "_r2"), summary.loc[(row.method, track), "mean_split_r2"])
    a = report.classification()
    assert len(a) == 30 and a.accuracy.between(0, 1).all()
    assert set(a["index"]) <= set(TRIG)
    assert np.allclose(a.accuracy * 171, np.rint(a.accuracy * 171))


def test_shared_grid_timing_repeat(data):
    frame = data["splits"]
    rows = frame[(frame.track == "real") & frame.method.isin(["090_shared", "091_shared"])]
    new = pd.read_csv(HERE / "repeat.csv")
    assert len(rows) == len(new) == 60
    keys = ["dataset", "method", "seed", "index", "prediction", "nodes"]
    joined = new.merge(rows, on=keys, validate="one_to_one")
    assert len(joined) == 60 and (joined.repeat_cpu > 0).all()
    assert np.allclose(joined.original_cpu, joined.fit)


def test_original_srbench_scores_unchanged(data):
    keys = ["dataset", "method", "seed"]
    cols = ["r2", "fit", "nodes", "total", "terms", "delta_r2"]
    old = pd.read_csv(SHARED_CODE / "splits.csv").set_index(keys)
    now = data["splits"].set_index(keys).loc[old.index]
    assert np.allclose(old[cols], now[cols], rtol=1e-11, atol=1e-13)
    assert list(old.prediction) == list(now.prediction)


def test_aggregates_and_output_tables(data, runs):
    common = pd.DataFrame(r for s in STUDIES for r in report.common_folds(s, runs[s])).sort_values("track")
    assert common.pairs.sum() == sum(
        len(r["cv"]) for s in STUDIES for r in runs[s]["records"] if r["version"] == "090"
    )
    outputs = dict(
        data,
        common_folds=common.reset_index(drop=True),
        outcomes=pd.DataFrame(report.paper_outcomes(data["splits"])),
        classification=report.classification(),
    )
    for name, frame in outputs.items():
        saved = pd.read_csv(HERE / f"{name}.csv")
        # CSV has one blank cell representation for None and floating NaN.
        pd.testing.assert_frame_equal(saved.isna(), frame.isna())
        pd.testing.assert_frame_equal(
            saved.convert_dtypes(), frame.convert_dtypes(), check_dtype=False, rtol=1e-10, atol=1e-12
        )
    rows = data["splits"]
    for r in data["summary"].itertuples():
        part = rows[(rows.track == r.track) & (rows.method == r.method)]
        assert np.isclose(r.mean_split_r2, part.groupby("dataset").r2.mean().mean())
        assert np.isclose(r.nodes, part.groupby("dataset").nodes.median().median())
        assert r.split_wins + r.split_ties + r.split_losses == len(part)
        assert r.split_losses == sum(part.delta_r2 < -0.005)
