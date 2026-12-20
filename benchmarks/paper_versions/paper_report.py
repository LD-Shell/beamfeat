"""Reconstruct each choice and paired result, with no estimator import."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict

import numpy as np
import pandas as pd
from paper_choices import HERE, ROOT, STUDIES, VERSIONS, choose, classifier_choices, original, verify

import report as shared  # isort: skip

SUITE_REAL = {"diabetes", "mpg", "diamonds", "penguins", "tips", "california_housing"}
STRESS = {
    "distractors_noise05",
    "distractors_noise25",
    "distractors_noise50",
    "threshold_step",
    "small_n120",
    "small_n240",
}
CORE = {
    "product",
    "ratio",
    "three_way",
    "log_linear",
    "sqrt_ratio",
    "quadratic",
    "inverse_square",
    "physics_kinetic",
    "sparse_10col",
    "purely_linear",
}
ARCHIVES = HERE / "archives"


def collect(study):
    from paper_choices import records

    saved = json.loads((ROOT / f"choices_{study}.json").read_bytes())
    old = {}
    if study == "srbench":
        for record in original()["records"]:
            part = record["part"]
            old[record["version"], part["dataset"], part["seed"]] = {t["index"] for t in record["test"]}
        meta = {}
    else:
        meta = {v: json.loads((ROOT / v / f"{study}.json").read_bytes()) for v in VERSIONS}
        for plan in meta.values():
            del plan["partitions"]
    data = []
    for v, part, folds in records(study):
        key, rep = part["dataset"], part["seed"]
        picks = saved[v][key][str(rep)]
        assert choose(part, folds) == picks
        indices = {r["index"] for r in picks.values()} - old.get((v, key, rep), set())
        test = []
        for i in sorted(indices):
            path = ROOT / v / "test" / f"{key}_{rep}_-1_{i}.json"
            fit = json.loads(path.read_bytes())
            assert (fit["dataset"], fit["seed"], fit["index"], fit["fold"]) == (key, rep, i, -1)
            test.append(fit)
        if study == "srbench":
            data.extend(test)
        else:
            data.append(dict(version=v, part=part, cv=folds, choices=picks, test=test))
    return dict(versions=meta, records=data)


def augment(extra):
    base = original()
    pending = defaultdict(list)
    for fit in extra:
        pending[fit["dataset"], fit["seed"]].append(fit)
    for record in base["records"]:
        part = record["part"]
        picks = choose(part, record["cv"])
        assert all(picks[k] == c for k, c in record["choices"].items())
        record["choices"] = picks
        if record["version"] == "091":
            record["test"].extend(pending.pop((part["dataset"], part["seed"]), []))
    assert not pending
    return base


def read(study, *, collect_fits=False):
    path = ARCHIVES / f"{study}.json.gz"
    if collect_fits:
        payload = collect(study)
        ARCHIVES.mkdir(exist_ok=True)
        raw = json.dumps(payload, sort_keys=True, allow_nan=False).encode()
        path.write_bytes(gzip.compress(raw, mtime=0))
    payload = json.loads(gzip.decompress(path.read_bytes()))
    return augment(payload["records"]) if study == "srbench" else payload


def track(study, name):
    if study == "srbench":
        return "first_principles" if name.startswith("first_principles_") else "black_box"
    if study == "suite":
        if name in SUITE_REAL:
            return "real"
        if name in CORE:
            return "core"
        if name in STRESS:
            return "robustness"
        assert name in {"friedman1", "heavy_tail_t2"}
        return "boundary"
    return study


def unpack(study, payload):
    rows = []
    plans = {v: dict(data, partitions=[]) for v, data in payload["versions"].items()}
    for record in payload["records"]:
        v, part = record["version"], record["part"]
        plans[v]["partitions"].append(part)
        key, seed = part["dataset"], part["seed"]
        name = key.removeprefix(study + "_")
        picks = choose(part, record["cv"])
        assert record["choices"] == picks
        test = {f["index"]: f for f in record["test"]}
        assert set(test) == {c["index"] for c in picks.values()} and len(test) == len(record["test"])
        for rule, pick in picks.items():
            r = test[pick["index"]]
            assert (r["dataset"], r["seed"], r["fold"]) == (key, seed, -1)
            nrmse = r["rmse"] / r["test_sd"]
            assert np.isclose(1 - nrmse**2, r["r2"], atol=1e-10)
            assert r["nodes"] > 0 and len(r["selected"]) == r["terms"]
            if study != "srbench":
                assert r["terms"] <= r["screened"]
            if v == "091":
                assert r["factored"] <= r["native"]
            fields = {
                k: r.get(k)
                for k in (
                    "r2",
                    "terms",
                    "nodes",
                    "rmse",
                    "mae",
                    "undefined",
                    "fit",
                    "wall",
                    "peak_mib",
                    "prediction",
                    "native",
                    "factored",
                    "controlled",
                    "scope",
                    "screened",
                    "exact",
                    "recovered",
                    "false_rate",
                )
            }
            rows.append(
                dict(
                    study=study,
                    track=track(study, name),
                    dataset=name,
                    seed=seed,
                    state=part.get("state", seed),
                    method=v + "_" + rule,
                    n=part["n"],
                    test_n=part["test_n"],
                    p=part["p"],
                    **pick,
                    **fields,
                    nrmse=nrmse,
                    trig_terms=sum("sin(" in t or "cos(" in t for t in r["selected"]),
                    predict_ms=r["predict"] * 1000,
                    total=pick["tune"] + r["fit"],
                )
            )
    verify(plans["090"], plans["091"])
    return pd.DataFrame(rows)


def contrasts(frame):
    """Change one choice at a time, preserving each outer split."""
    comparisons = [
        ("090_shared", "091_shared"),
        ("091_shared", "091_shared_small"),
        ("091_shared", "091_trig"),
        ("091_shared_small", "091_trig_small"),
        ("091_trig", "091_trig_small"),
        ("091_trig", "091_expanded"),
        ("091_trig_small", "091_small"),
        ("091_expanded", "091_small"),
    ]
    keys = ["dataset", "seed"]
    for panel, g in frame.groupby("track"):
        for left, right in comparisons:
            a = g[g.method == left].set_index(keys).sort_index()
            b = g[g.method == right].set_index(keys).sort_index()
            assert a.index.equals(b.index)
            delta = b.r2 - a.r2
            low, high = shared.interval(delta.rename("delta_r2").reset_index())
            wins, ties, losses = shared.counts(delta)
            yield dict(
                track=panel,
                reference=left,
                comparison=right,
                pairs=len(a),
                mean_delta=delta.mean(),
                p025=low,
                p975=high,
                median_delta=delta.median(),
                wins=wins,
                ties=ties,
                losses=losses,
                worst_delta=delta.min(),
                same_predictions=(a.prediction == b.prediction).sum(),
                smaller=(b.nodes < a.nodes).sum(),
                larger=(b.nodes > a.nodes).sum(),
                mean_node_change=(b.nodes - a.nodes).mean(),
                total_cpu_ratio=b.total.sum() / a.total.sum(),
            )


def tables(frame):
    key = ["track", "method", "dataset"]
    assert not frame.duplicated([*key, "seed"]).any()
    assert (frame.groupby(key).size() == 5).all()
    assert (frame.groupby(shared.KEY).method.nunique() == 11).all()
    paired = shared.paired(frame.sort_values([*shared.KEY, "method"]).reset_index(drop=True))
    by_dataset, summary = shared.summarize(paired)
    stats = paired.groupby(key).agg(
        mean_r2=("r2", "mean"),
        sd_r2=("r2", "std"),
        min_r2=("r2", "min"),
        mean_terms=("terms", "mean"),
        mean_nodes=("nodes", "mean"),
        mean_fit=("fit", "mean"),
        total_cpu=("total", "sum"),
        trig_models=("trig_terms", lambda x: (x > 0).sum()),
        frequencies=("index", lambda x: x.isin([10, 11]).sum()),
    )
    by_dataset = by_dataset.join(stats, on=key)
    totals = paired.groupby(key[:2]).agg(
        losses_over_01=("delta_r2", lambda x: (x < -0.1).sum()),
        trig_models=("trig_terms", lambda x: (x > 0).sum()),
        frequencies=("index", lambda x: x.isin([10, 11]).sum()),
    )
    summary = summary.join(totals, on=key[:2])
    return dict(
        splits=paired, datasets=by_dataset, summary=summary, contrasts=pd.DataFrame(contrasts(paired))
    )


def paper_outcomes(frame):
    for method, group in frame.groupby("method"):
        for seed, g in (("original", group[group.seed == 0]), ("all", group)):
            physics = g[g.track == "feynman"]
            core = g[g.track == "core"]
            real = g[g.track == "real"]
            declared = g[g.track.isin(["core", "boundary"]) & g.recovered.notna()]
            stress = g[(g.track == "robustness") & g.recovered.notna()]
            assert len(declared) == len(core) == (10 if seed == "original" else 50)
            assert len(stress) == (5 if seed == "original" else 25)
            yield dict(
                method=method,
                draws=seed,
                core_r2=core.r2.mean(),
                core_fit=core.fit.mean(),
                core_nodes=core.groupby("dataset").nodes.median().median(),
                real_r2=real.r2.mean(),
                real_nodes=real.groupby("dataset").nodes.median().median(),
                recovered=int(declared.recovered.sum()),
                declared=len(declared),
                false_sets=int((stress.false_rate > 0).sum()),
                stress_count=len(stress),
                stress_recovered=int(stress.recovered.sum()),
                solved=int((physics.r2 > 0.999).sum()),
                physics_count=len(physics),
                exact=int(physics.exact.sum()),
                checkable=int(physics.exact.notna().sum()),
            )


def classification(*, collect_fits=False):
    path = ARCHIVES / "classifier.json.gz"
    if collect_fits:
        data = {v: json.loads((ROOT / v / "classification.json").read_bytes()) for v in VERSIONS}
        ARCHIVES.mkdir(exist_ok=True)
        path.write_bytes(gzip.compress(json.dumps(data, sort_keys=True, allow_nan=False).encode(), mtime=0))
    data = json.loads(gzip.decompress(path.read_bytes()))
    rows = []
    assert len(data["090"]) == len(data["091"]) == 5
    for seed, pair in enumerate(zip(data["090"], data["091"], strict=True)):
        old, new = pair
        assert (old["train"], old["test"]) == (new["train"], new["test"])
        for a, b in zip(old["cv"], new["cv"], strict=True):
            assert (a["train"], a["valid"], a["aliases"]) == (b["train"], b["valid"], b["aliases"][:6])
        for v, record in zip(VERSIONS, pair, strict=True):
            assert record["seed"] == seed
            assert classifier_choices(record["cv"], v) == record["choices"]
            test = {t["index"]: t for t in record["test_fits"]}
            for rule, pick in record["choices"].items():
                fit = test[pick["index"]]
                rows.append(
                    dict(
                        seed=seed,
                        method=v + "_" + rule,
                        **pick,
                        total=fit["fit"] + pick["tune"],
                        **{k: value for k, value in fit.items() if k != "index"},
                    )
                )
    return pd.DataFrame(rows)


def common_folds(study, payload):
    """Compare releases before the outer refit, using identical nominal settings once."""
    folds = {
        v: {
            (r["dataset"], r["seed"], r["fold"], r["index"]): r
            for record in payload["records"]
            if record["version"] == v
            for r in record["cv"]
        }
        for v in VERSIONS
    }
    assert set(folds["090"]) == {key for key in folds["091"] if key[-1] < 6}
    pairs = []
    for key, a in folds["090"].items():
        b = folds["091"][key]
        name = key[0].removeprefix(study + "_")
        pairs.append(
            dict(
                track=track(study, name),
                same_predictions=a["prediction"] == b["prediction"],
                same_size=a["nodes"] == b["nodes"],
                same_terms=a["terms"] == b["terms"],
                delta=abs(a["r2"] - b["r2"]),
                fit_ratio=b["fit"] / a["fit"],
            )
        )
    for panel, g in pd.DataFrame(pairs).groupby("track"):
        lower, middle, upper = g.fit_ratio.quantile([0.25, 0.5, 0.75])
        yield dict(
            track=panel,
            pairs=len(g),
            same_predictions=g.same_predictions.sum(),
            same_size=g.same_size.sum(),
            same_terms=g.same_terms.sum(),
            max_abs_delta=g.delta.max(),
            fit_ratio_q25=lower,
            fit_ratio_median=middle,
            fit_ratio_q75=upper,
        )


def write(studies, *, collect_fits=False, output=HERE):
    chunks, checks = [], []
    for s in studies:
        payload = read(s, collect_fits=collect_fits)
        chunks.append(unpack(s, payload))
        checks.extend(common_folds(s, payload))
    frame = pd.concat(chunks, ignore_index=True)
    data = tables(frame)
    data["common_folds"] = pd.DataFrame(checks).sort_values("track")
    if "suite" in studies and "feynman" in studies:
        data["outcomes"] = pd.DataFrame(paper_outcomes(frame))
    if "suite" in studies:
        data["classification"] = classification(collect_fits=collect_fits)
    output.mkdir(exist_ok=True)
    for name, table in data.items():
        table.to_csv(output / f"{name}.csv", index=False, float_format="%.12g")
    cols = ["track", "method", "mean_split_r2", "nodes", "mean_split_delta", "worst_delta", "total_seconds"]
    print(data["summary"][cols].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    write(STUDIES, collect_fits=args.collect)
