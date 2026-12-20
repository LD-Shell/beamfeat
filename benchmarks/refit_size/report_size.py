"""Audit each frozen refit decision and rebuild the paired tables offline."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from inputs import STUDIES
from size_rules import GRIDS, PRESETS, candidates, select, summarize_folds

import paper_report as paper  # isort: skip

shared = paper.shared
HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "results.json.gz"
PREVIOUS = {"shared_small": "shared_fold", "trig_small": "trig_fold", "small": "expanded_fold"}


def collect():
    records = []
    for study in STUDIES:
        directory = paper.ROOT / "091" / "refits" / study
        for path in sorted(directory.glob("*.choices.json")):
            dest = path.with_suffix("").with_suffix(".json")
            record = json.loads(dest.read_bytes())
            assert record["study"] == study
            assert record["decision"] == json.loads(path.read_bytes())
            records.append(record)
    return records


def verify_record(record, original):
    part = original["part"]
    summary = summarize_folds(part, original["cv"])
    decision = record["decision"]
    aliases = decision["aliases"]
    fits = {r["index"]: r for r in record["refits"]}
    assert len(fits) == len(record["refits"])
    assert sorted(fits) == candidates(summary, aliases)
    assert record["state"] == part.get("state", part["seed"])
    sizes = {i: info["nodes"] for i, info in fits.items()}
    assert decision["nodes"] == {str(i): n for i, n in sizes.items()}
    picks = select(summary, aliases, sizes)
    assert decision["picks"] == picks
    assert set(record["results"]) == {str(aliases[i]) for i in picks.values()}
    for method, choice in original["choices"].items():
        assert picks[PREVIOUS.get(method, method)] == choice["index"]
    for old in original["test"]:
        i = aliases[old["index"]]
        current = {**fits[i], **record["results"][str(i)]}
        for field in (
            "formula",
            "nodes",
            "terms",
            "prediction",
            "r2",
            "undefined",
            "selected",
            "exact",
            "recovered",
            "false_rate",
            "screened",
            "controlled",
            "scope",
        ):
            assert current.get(field) == old.get(field), (part["dataset"], part["seed"], old["index"], field)
    return summary, fits


def costs(method, i, summary, aliases, fits, part, cv):
    """Charge each method as if run alone. The selected model is reused."""
    full = {aliases[i]}
    used = []
    if method not in PRESETS:
        grid = method.removesuffix("_fold").removesuffix("_refit")
        for f, fold in enumerate(part["folds"]):
            used.extend(cv[f, j] for j in sorted({fold["alias"][k] for k in GRIDS[grid]}))
        if method.endswith("_refit"):
            full = {aliases[k] for k in summary["eligible"][grid]}
    fold_cpu = sum(r["fit"] + r["score"] + (r["export"] if method.endswith("_fold") else 0) for r in used)
    refit_cpu = sum(fits[j]["fit"] + (fits[j]["export"] if len(full) > 1 else 0) for j in sorted(full))
    assert aliases[i] in full
    return dict(
        fits=len(used),
        refits=len(full),
        fold_cpu=fold_cpu,
        refit_cpu=refit_cpu,
        tune=fold_cpu + (refit_cpu - fits[aliases[i]]["fit"]),
        total=fold_cpu + refit_cpu,
    )


def unpack(record, original):
    summary, fits = verify_record(record, original)
    part = original["part"]
    cv = {(r["fold"], r["index"]): r for r in original["cv"]}
    study = record["study"]
    name = part["dataset"].removeprefix(study + "_")
    decision = record["decision"]
    aliases = decision["aliases"]
    for method, i in decision["picks"].items():
        fit = fits[aliases[i]]
        result = record["results"][str(aliases[i])]
        nrmse = result["rmse"] / result["test_sd"]
        assert np.isclose(1 - nrmse**2, result["r2"], atol=1e-10)
        assert fit["nodes"] > 0 and len(result["selected"]) == fit["terms"]
        if study != "srbench":
            assert fit["terms"] <= result["screened"]
        cost = costs(method, i, summary, aliases, fits, part, cv)
        tuned = method not in PRESETS
        fields = (
            "r2",
            "rmse",
            "mae",
            "undefined",
            "prediction",
            "predict_ms",
            "scope",
            "controlled",
            "screened",
            "recovered",
            "false_rate",
            "exact",
        )
        yield dict(
            study=study,
            track=paper.track(study, name),
            dataset=name,
            seed=part["seed"],
            state=record["state"],
            method="091_" + method,
            n=part["n"],
            test_n=part["test_n"],
            p=part["p"],
            index=i,
            cv_r2=summary["scores"][i] if tuned else None,
            cv_nodes=summary["sizes"][i] if tuned else None,
            **cost,
            **{k: fit[k] for k in ("fit", "wall", "terms", "nodes")},
            **{k: result.get(k) for k in fields},
            nrmse=nrmse,
            trig_terms=sum("sin(" in t or "cos(" in t for t in result["selected"]),
        )


def audit(records):
    index = {(r["study"], r["dataset"], r["seed"]): r for r in records}
    assert len(records) == len(index) == 395
    frames, rows = [], []
    for study in STUDIES:
        payload = paper.read(study)
        previous = paper.unpack(study, payload)
        base = previous.loc[previous.method == shared.BASE].copy()
        base["refits"], base["fold_cpu"], base["refit_cpu"] = 1, base.tune, base.fit
        frames.append(base)
        for original in payload["records"]:
            if original["version"] == "091":
                part = original["part"]
                record = index.pop((study, part["dataset"], part["seed"]))
                rows.extend(unpack(record, original))
    assert not index
    frame = pd.concat([*frames, pd.DataFrame(rows)], ignore_index=True)
    frame = frame.sort_values([*shared.KEY, "method"]).reset_index(drop=True)
    assert not frame.duplicated([*shared.KEY, "method"]).any()
    assert (frame.groupby(shared.KEY).method.nunique() == 19).all()
    assert (frame.groupby(["track", "dataset", "method"]).size() == 5).all()
    assert np.allclose(frame.total, frame.tune + frame.fit)
    assert np.allclose(frame.total, frame.refit_cpu + frame.fold_cpu)
    return shared.paired(frame)


def compare(a, b, *, clustered):
    """Compare two methods on exactly the same outer splits."""
    assert a.index.equals(b.index)
    delta = b.r2 - a.r2
    if clustered:
        low, high = shared.interval(delta.rename("delta_r2").reset_index())
    else:
        low, high = None, None
    wins, ties, losses = shared.counts(delta)
    worst = delta.idxmin()
    da, db = a.exact.dropna().astype(bool), b.exact.dropna().astype(bool)
    assert da.index.equals(db.index)
    return dict(
        pairs=len(delta),
        changed=(a.prediction != b.prediction).sum(),
        changed_same_size=((a.prediction != b.prediction) & (a.nodes == b.nodes)).sum(),
        smaller=(b.nodes < a.nodes).sum(),
        larger=(b.nodes > a.nodes).sum(),
        removed_nodes=(a.nodes - b.nodes).sum(),
        node_ratio=b.nodes.sum() / a.nodes.sum(),
        mean_delta=delta.mean(),
        median_delta=delta.median(),
        p025=low,
        p975=high,
        wins=wins,
        ties=ties,
        losses=losses,
        losses_over_005=(delta < -0.05).sum(),
        worst_delta=delta.min(),
        worst_track=worst[0],
        worst_dataset=worst[1],
        worst_seed=worst[2],
        best_delta=delta.max(),
        gained_exact=(db & ~da).sum(),
        lost_exact=(da & ~db).sum(),
        refits=b.refits.sum(),
        mean_refits=b.refits.mean(),
        total_cpu_ratio=b.total.sum() / a.total.sum(),
    )


def panels(frame):
    for name, data in frame.groupby("track"):
        yield name, data, True
    yield "paper_all", frame[frame.study != "srbench"], False
    yield "srbench_all", frame[frame.study == "srbench"], False


def changes(frame):
    for panel, group, clustered in panels(frame):
        by_method = {k: v.set_index(shared.KEY) for k, v in group.groupby("method")}
        for grid in GRIDS:
            score = "091_" + grid
            fold, refit = score + "_fold", score + "_refit"
            for ref, target in ((score, fold), (score, refit), (fold, refit)):
                stats = compare(by_method[ref], by_method[target], clustered=clustered)
                if target == refit:
                    assert stats["larger"] == 0
                yield dict(track=panel, grid=grid, reference=ref, comparison=target, **stats)


def tables(frame):
    keys = ["track", "method", "dataset"]
    # The new worker holds several models. Its RSS belongs to the split as a whole.
    omit = ["native", "factored", "peak_mib"]
    datasets, summary = shared.summarize(frame)
    frame = frame.drop(columns=omit)
    datasets = datasets.drop(columns=omit).join(
        frame.groupby(keys).agg(
            mean_r2=("r2", "mean"),
            sd_r2=("r2", "std"),
            min_r2=("r2", "min"),
            mean_nodes=("nodes", "mean"),
            total_cpu=("total", "sum"),
            refits=("refits", "sum"),
            trig_models=("trig_terms", lambda x: (x > 0).sum()),
        ),
        on=keys,
    )
    summary = summary.drop(columns=[*omit, "max_peak_mib"]).join(
        frame.groupby(keys[:2]).agg(
            refits=("refits", "sum"),
            refit_seconds=("refit_cpu", "sum"),
            losses_over_01=("delta_r2", lambda x: (x < -0.1).sum()),
        ),
        on=keys[:2],
    )
    outcomes = pd.DataFrame(paper.paper_outcomes(frame[frame.study != "srbench"]))
    return dict(
        splits=frame,
        datasets=datasets,
        summary=summary,
        outcomes=outcomes,
        changes=pd.DataFrame(changes(frame)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    records = collect() if args.collect else json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    reports = tables(audit(records))
    if args.collect:
        raw = json.dumps(records, sort_keys=True, allow_nan=False).encode()
        ARCHIVE.write_bytes(gzip.compress(raw, mtime=0))
    for name, data in reports.items():
        data.to_csv(HERE / f"{name}.csv", index=False, float_format="%.12g")
    print(len(records), "splits,", sum(len(r["refits"]) for r in records), "distinct full fits")
    print(len(reports["splits"]), "scored method-split pairs")


if __name__ == "__main__":
    main()
