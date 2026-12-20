"""Assemble the raw fits and regenerate the comparison tables without any estimator imports."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from selection import ROOT, check_pair, choices, cv_data

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "results.json.gz"
VERSIONS = ("090", "091")
BASE = "090_shared"
KEY = ["track", "dataset", "seed"]
METRICS = [
    "r2",
    "rmse",
    "mae",
    "nrmse",
    "nodes",
    "terms",
    "fit",
    "wall",
    "predict_ms",
    "tune",
    "total",
    "peak_mib",
    "native",
    "factored",
]


def collect():
    plans = {v: json.loads((ROOT / v / "plan.json").read_bytes()) for v in VERSIONS}
    check_pair(*plans.values())
    records = []
    for v, plan in plans.items():
        for part in plan["partitions"]:
            name, seed = part["dataset"], part["seed"]
            saved = json.loads((ROOT / "decisions" / f"{name}.json").read_bytes())[v][str(seed)]
            cv = cv_data(ROOT / v, part)
            assert choices(part, cv) == saved
            test = []
            for i in sorted({r["index"] for r in saved.values()}):
                path = ROOT / v / "test" / f"{name}_{seed}_-1_{i}.json"
                fit = json.loads(path.read_bytes())
                assert (fit["dataset"], fit["seed"], fit["index"], fit["fold"]) == (name, seed, i, -1)
                test.append(fit)
            records.append(dict(version=v, part=part, cv=list(cv.values()), choices=saved, test=test))
    payload = dict(
        versions={v: {k: r[k] for k in ("version", "grid", "hashes")} for v, r in plans.items()},
        records=records,
    )
    return payload


def unpack(payload):
    """Recheck every grid choice and reconstruct the paired measures from the saved folds."""
    rows = []
    plans = {v: dict(meta, partitions=[]) for v, meta in payload["versions"].items()}
    for record in payload["records"]:
        v, part = record["version"], record["part"]
        name, seed = part["dataset"], part["seed"]
        plans[v]["partitions"].append(part)
        track = "first_principles" if name.startswith("first_principles_") else "black_box"
        cv = {(f["fold"], f["index"]): f for f in record["cv"]}
        expected = {(i, j) for i, f in enumerate(part["folds"]) for j in set(f["alias"])}
        assert set(cv) == expected and len(cv) == len(record["cv"])
        assert all((f["dataset"], f["seed"]) == (name, seed) for f in record["cv"] + record["test"])
        picks = choices(part, cv)
        assert record["choices"] == picks
        test = {f["index"]: f for f in record["test"]}
        assert set(test) == {r["index"] for r in picks.values()} and len(test) == len(record["test"])
        for rule, choice in picks.items():
            i = choice["index"]
            result = test[i]
            assert result["test_sd"] > 0
            nrmse = result["rmse"] / result["test_sd"]
            assert np.isclose(1 - nrmse**2, result["r2"], atol=1e-10)
            if v == "091":
                assert result["factored"] <= result["native"]
            stats = {
                k: result[k]
                for k in (
                    "fit",
                    "wall",
                    "r2",
                    "terms",
                    "nodes",
                    "rmse",
                    "mae",
                    "undefined",
                    "controlled",
                    "scope",
                    "peak_mib",
                    "prediction",
                )
            }
            rows.append(
                dict(
                    track=track,
                    dataset=name,
                    seed=seed,
                    method=v + "_" + rule,
                    n=part["n"],
                    test_n=part["test_n"],
                    p=part["p"],
                    **choice,
                    **stats,
                    nrmse=nrmse,
                    predict_ms=result["predict"] * 1000,
                    total=choice["tune"] + result["fit"],
                    native=result.get("native"),
                    factored=result.get("factored"),
                )
            )
    check_pair(plans["090"], plans["091"])
    frame = pd.DataFrame(rows).sort_values([*KEY, "method"])
    assert len(frame) == 125 * 9 and not frame.duplicated([*KEY, "method"]).any()
    assert (frame.groupby([*KEY])["method"].nunique() == 9).all()
    assert (frame.groupby(["method", "dataset"]).size() == 5).all()
    return frame


def paired(frame):
    base = frame[frame.method == BASE].set_index(KEY)
    out = frame.join(base[["r2", "nodes", "fit", "total", "prediction"]].add_prefix("base_"), on=KEY)
    out["delta_r2"] = out.r2 - out.base_r2
    out["delta_nodes"] = out.nodes - out.base_nodes
    out["fit_ratio"] = out.fit / out.base_fit
    out["total_ratio"] = out.total / out.base_total
    out["same_predictions"] = out.prediction == out.base_prediction
    return out.drop(columns=[c for c in out if c.startswith("base_")])


def interval(group):
    values = group.groupby("dataset").delta_r2.mean().to_numpy()
    rng = np.random.default_rng(440121)
    boot = rng.choice(values, size=(10_000, len(values))).mean(axis=1)
    return np.quantile(boot, [0.025, 0.975])


def counts(values):
    wins = int((values > 0.005).sum())
    losses = int((values < -0.005).sum())
    return wins, len(values) - wins - losses, losses


def summarize(frame):
    by_data = frame.groupby(["track", "method", "dataset"])
    tables = by_data[METRICS].median()
    tables["mean_split_delta"] = by_data.delta_r2.mean()
    tables["median_split_delta"] = by_data.delta_r2.median()
    tables["worst_split_delta"] = by_data.delta_r2.min()
    tables["fallback_rows"] = by_data.undefined.sum()
    tables["same_predictions"] = by_data.same_predictions.sum()
    tables = tables.reset_index()
    reference = tables[tables.method == BASE].set_index(["track", "dataset"])
    tables = tables.join(reference[["r2", "nodes"]].add_prefix("base_"), on=["track", "dataset"])
    tables["delta_r2"] = tables.r2 - tables.base_r2
    tables["delta_nodes"] = tables.nodes - tables.base_nodes
    summary = []
    for (track, method), g in frame.groupby(["track", "method"]):
        t = tables[(tables.track == track) & (tables.method == method)]
        med = t[METRICS].median().to_dict()
        low, high = interval(g)
        win, tie, loss = counts(g.delta_r2)
        better, same, worse = counts(t.delta_r2)
        worst = g.loc[g.delta_r2.idxmin()]
        summary.append(
            dict(
                track=track,
                method=method,
                datasets=len(t),
                splits=len(g),
                **med,
                mean_dataset_r2=t.r2.mean(),
                mean_split_r2=g.r2.mean(),
                mean_split_delta=g.delta_r2.mean(),
                p025=low,
                p975=high,
                median_split_delta=g.delta_r2.median(),
                median_paired_fit=g.fit_ratio.median(),
                median_paired_total=g.total_ratio.median(),
                worst_delta=worst.delta_r2,
                worst_dataset=worst.dataset,
                worst_seed=worst.seed,
                split_wins=win,
                split_ties=tie,
                split_losses=loss,
                dataset_wins=better,
                dataset_ties=same,
                dataset_losses=worse,
                same_predictions=g.same_predictions.sum(),
                test_rows=g.test_n.sum(),
                fallback_rows=g.undefined.sum(),
                negative=(g.r2 < 0).sum(),
                fit_seconds=g.fit.sum(),
                tune_seconds=g.tune.sum(),
                total_seconds=g.total.sum(),
                inner_fits=g.fits.sum(),
                max_peak_mib=g.peak_mib.max(),
                added=(g["index"] >= 6).sum(),
            )
        )
    return tables, pd.DataFrame(summary)


def write(payload):
    frame = paired(unpack(payload))
    tables, summary = summarize(frame)
    for name, data in [("splits", frame), ("datasets", tables), ("summary", summary)]:
        data.to_csv(HERE / f"{name}.csv", index=False, float_format="%.12g")
    print(
        summary[
            [
                "track",
                "method",
                "r2",
                "mean_dataset_r2",
                "nodes",
                "fit",
                "total_seconds",
                "mean_split_delta",
                "split_wins",
                "split_ties",
                "split_losses",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    if args.collect:
        runs = collect()
        write(runs)
        ARCHIVE.write_bytes(
            gzip.compress(json.dumps(runs, sort_keys=True, allow_nan=False).encode(), mtime=0)
        )
    else:
        write(json.loads(gzip.decompress(ARCHIVE.read_bytes())))
