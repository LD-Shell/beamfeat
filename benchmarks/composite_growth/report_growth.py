"""Reconstruct each comparison from recorded fits. No raw dataset access."""

from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from panels import PANELS, tasks
from policies import LOSS, POLICIES, STATIC
from samples import HERE, SETTINGS

ARCHIVE = HERE / "results.json.gz"
ID = ["panel", "dataset", "seed", "setting"]
RULES = (*POLICIES, "selective")


def collect():
    directory = Path(os.environ["RUNS"]) / "growth"
    return [
        json.loads((directory / panel / ("_".join(map(str, job[1:])) + ".json")).read_bytes())
        for panel in PANELS
        for job in tasks(panel)
    ]


def check(records):
    expected = {task for panel in PANELS for task in tasks(panel)}
    assert len(records) == len(expected) == 867
    assert {tuple(r[k] for k in ID) for r in records} == expected
    identities = {}
    for r in records:
        if r["panel"] in ("real", "synthetic"):
            key = r["panel"], r["dataset"], r["seed"]
            parts = r["train"], r["state"], {k: v["tests"] for k, v in r["views"].items()}
            assert identities.setdefault(key, parts) == parts
            assert set(r["views"]) == {"inside", "tail"}
        original = r["forms"]["original"]
        assert original["terms"] == len(r["features"]) == len(r["groups"])
        assert r["screened"] is None or r["screened"] >= original["terms"]
        assert set(r["extra"]) == set(POLICIES)
        losses = {tuple(k["drop"]): k["loss"] for k in r["losses"]}
        probe = r["forms"]["stress"]["removed"]
        safe = probe if losses[tuple(probe)] <= LOSS else []
        assert safe == r["forms"]["protected"]["removed"]
        for kind, form in r["forms"].items():
            assert kind in STATIC and form["terms"] == original["terms"] - len(form["removed"])
            assert form["nodes"] >= 1
        for part in r["views"].values():
            baseline = part["measures"]["original"]
            for kind, row in part["measures"].items():
                assert 0 <= row["changed"] <= part["n"]
                assert 0 <= row["material"] <= row["severe"] <= part["n"]
                assert row["severe"] == baseline["severe"] + row["introduced"] - row["prevented"]
                if kind in ("switch", "backup", "cap"):
                    assert row["applied"] <= part["detectors"]["alarm"]["flagged"]
                if not row["applied"]:
                    assert row["digest"] == baseline["digest"]
            assert set(part["measures"]) == set(POLICIES)


def selective(r):
    drop = r["forms"]["structural"]["removed"]
    loss = next(item["loss"] for item in r["losses"] if item["drop"] == drop)
    return "structural" if loss <= LOSS else "original"


def frames(records):
    scores, detectors, traces = [], [], []
    for r in records:
        identity = {k: r[k] for k in ID}
        for flag in r.get("trace", []):
            traces.append(dict(identity, **flag))
        for view, part in r["views"].items():
            info = dict(identity, view=view, rows=part["n"], n=r["n"], p=r["p"], condition=r["condition"])
            base = part["measures"]["original"]
            for detector, counts in part["detectors"].items():
                detectors.append(dict(info, detector=detector, severe=base["severe"], **counts))
            for rule in RULES:
                policy = selective(r) if rule == "selective" else rule
                rec = part["measures"][policy]
                extra = r["extra"]["structural" if rule == "selective" else policy]
                form = r["forms"].get(policy, {})
                scores.append(
                    dict(
                        info,
                        rule=rule,
                        **rec,
                        delta=rec["r2"] - base["r2"],
                        nodes=form.get("nodes"),
                        terms=form.get("terms"),
                        exact=form.get("exact"),
                        fit=r["fit"],
                        extra=extra,
                        cost=r["fit"] + extra,
                        screened=r["screened"],
                        scope=r["scope"],
                        rss=r["peak_mib"],
                    )
                )
    return pd.DataFrame(scores), pd.DataFrame(detectors), pd.DataFrame(traces)


def interval(group):
    if group.panel.iloc[0] not in ("synthetic", "real", "mechanism"):
        return {}
    # All tasks in a panel have equal numbers of repeats and settings.
    means = group.groupby("dataset").delta.mean().to_numpy()
    sample = np.random.default_rng(919013).choice(means, (10000, len(means)))
    lo, hi = np.quantile(sample.mean(axis=1), (0.025, 0.975))
    return dict(low=lo, high=hi)


def summarize(g):
    worst = g.loc[g.delta.idxmin()]
    checks = g.exact.dropna()
    common = ["changed", "applied", "undefined", "severe", "material", "introduced", "prevented", "rows"]
    return dict(
        splits=len(g),
        tasks=g.dataset.nunique(),
        mean_r2=g.r2.mean(),
        median_r2=g.r2.median(),
        mean_delta=g.delta.mean(),
        median_delta=g.delta.median(),
        worst_delta=worst.delta,
        worst_dataset=worst.dataset,
        worst_seed=worst.seed,
        mean_nrmse=g.nrmse.mean(),
        median_nrmse=g.nrmse.median(),
        peak_sd=g.max_sd.max(),
        wins=(g.delta > 0.005).sum(),
        losses=(g.delta < -0.005).sum(),
        big_losses=(g.delta < -0.05).sum(),
        negative=(g.r2 < 0).sum(),
        below_minus_one=(g.r2 < -1).sum(),
        changed_fits=(g.changed > 0).sum(),
        nodes=g.nodes.dropna().median() if g.nodes.notna().any() else None,
        terms=g.terms.dropna().median() if g.terms.notna().any() else None,
        matches=checks.sum() if len(checks) else None,
        eligible=len(checks),
        train_cpu=g.cost.sum(),
        cpu_ratio=g.cost.sum() / g.fit.sum(),
        predict_ms=1000 * g.predict.median(),
        **{k: g[k].sum() for k in common},
    )


def groups(frame):
    for (panel, view), block in frame.groupby(["panel", "view"]):
        yield panel, view, "all", block
        if panel in ("real", "synthetic"):
            assert set(block.setting) == set(SETTINGS)
            for setting, g in block.groupby("setting"):
                yield panel, view, setting, g


def reports(records):
    check(records)
    scores, raw, trace = frames(records)
    summary, by_task, detectors = [], [], []
    for panel, view, setting, block in groups(scores):
        for rule, g in block.groupby("rule"):
            item = dict(panel=panel, view=view, setting=setting, rule=rule)
            summary.append(dict(**item, **summarize(g), **interval(g)))
            for name, task in g.groupby("dataset"):
                by_task.append(dict(**item, dataset=name, **summarize(task)))
    for panel, view, setting, block in groups(raw):
        for name, g in block.groupby("detector"):
            n, flags, cases, hits = map(int, (g.rows.sum(), g.flagged.sum(), g.severe.sum(), g.hits.sum()))
            detectors.append(
                dict(
                    panel=panel,
                    view=view,
                    setting=setting,
                    detector=name,
                    rows=n,
                    flagged=flags,
                    severe=cases,
                    hits=hits,
                    missed=cases - hits,
                    false_alarms=flags - hits,
                    recall=hits / cases if cases else None,
                    precision=hits / flags if flags else None,
                    rate=flags / n,
                )
            )
    return dict(
        scores=scores,
        summary=pd.DataFrame(summary),
        datasets=pd.DataFrame(by_task),
        detectors=pd.DataFrame(detectors),
        flags=raw,
        traces=trace,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    if args.collect:
        records = collect()
        data = json.dumps(records, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        records = json.loads(data)
    else:
        records = json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    output = reports(records)
    if args.collect:
        ARCHIVE.write_bytes(gzip.compress(data, mtime=0))
    for key, g in output.items():
        g.to_csv(HERE / f"{key}.csv", index=False, float_format="%.13g")
    print(len(records), "fits,", len(output["scores"]), "paired measurements")


if __name__ == "__main__":
    main()
