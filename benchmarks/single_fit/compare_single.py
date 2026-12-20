"""Replay split-level records without loading the fitted estimators."""

from __future__ import annotations

import argparse
from statistics import mean

import numpy as np
import pandas as pd
from nominate import nominate
from settings import HERE, OLD_IDS, SETTINGS
from study_io import (
    PREVIOUS,
    collect_fresh,
    collect_history,
    prior_meta,
    read_gz,
    root_dir,
    save_gz,
    verify_history,
)

from paper_report import track  # isort: skip
from paper_choices import TRIG  # isort: skip
from selection import SHARED  # isort: skip
from size_rules import TOLERANCE  # isort: skip

HISTORICAL = HERE / "historical.json.gz"
INDEPENDENT = HERE / "independent.json.gz"
KEY = ["stage", "track", "dataset", "seed"]
METRICS = ["r2", "nodes", "terms", "rmse", "mae", "nrmse", "fit", "total", "predict_ms"]
REFERENCE = "090_shared"
CONTRASTS = [
    ("balanced", "A"),
    ("balanced", "B"),
    ("B", "C"),
    ("A", "C"),
    ("B", "E"),
    ("balanced", "wide2"),
    ("wide2", "E"),
    ("A", "F"),
    ("balanced", "compact"),
    ("A", "compact3"),
    ("B", "compact2t"),
    ("C", "D"),
    ("compact", "compact3"),
    ("compact", "compact2t"),
    ("compact2t", "D"),
    ("compact3", "D"),
    ("balanced", "minimal"),
    ("A", "minimal3"),
    ("B", "minimal2t"),
    ("C", "minimal3t"),
    ("minimal", "minimal3"),
    ("minimal", "minimal2t"),
    ("minimal2t", "minimal3t"),
    ("minimal3", "minimal3t"),
    ("091_shared", "091_trig"),
    ("091_trig", "091_trig_fold"),
    ("091_trig", "091_trig_two"),
    ("091_trig_fold", "091_trig_two"),
]


def values(data):
    assert data["nodes"] >= 1 and data["terms"] == len(data["selected"]) <= data["screened"]
    nrmse = data["rmse"] / data["test_sd"]
    assert np.isclose(data["r2"], 1 - nrmse**2, atol=1e-10)
    return dict(
        nrmse=nrmse,
        trig_terms=sum("sin(" in f or "cos(" in f for f in data["selected"]),
        **{
            k: data.get(k)
            for k in (
                "r2",
                "nodes",
                "terms",
                "rmse",
                "mae",
                "fit",
                "wall",
                "predict_ms",
                "prediction",
                "screened",
                "scope",
                "controlled",
                "undefined",
                "exact",
                "recovered",
                "false_rate",
            )
        },
    )


def historical(rows):
    prior = pd.read_csv(PREVIOUS / "splits.csv")
    pairs = pd.read_csv(PREVIOUS / "two_splits.csv")
    keys = ["study", "track", "dataset", "seed"]
    old = prior.set_index([*keys, "method"])
    records = []
    for rule in [REFERENCE, "091_shared", "091_trig", "091_trig_fold"]:
        records.extend(prior[prior.method == rule].to_dict("records"))
    for pair in pairs.to_dict("records"):
        w = old.loc[tuple(pair[k] for k in keys) + (pair["winner"],)].to_dict()
        assert w["prediction"] == pair["prediction"] and w["nodes"] == pair["nodes"]
        records.append(
            dict(
                w,
                **{k: pair[k] for k in keys},
                method="091_" + pair["grid"] + "_two",
                total=pair["total"],
                refits=pair["refits"],
            )
        )
    keep = keys + [
        "n",
        "p",
        "test_n",
        "method",
        "state",
        "fit",
        "wall",
        "total",
        "refits",
        "predict_ms",
        "r2",
        "rmse",
        "mae",
        "nrmse",
        "nodes",
        "terms",
        "trig_terms",
        "prediction",
        "screened",
        "scope",
        "controlled",
        "undefined",
        "exact",
        "recovered",
        "false_rate",
    ]
    frame = pd.DataFrame(records)[keep].assign(stage="historical", condition="previous", peak_mib=np.nan)
    parts = {(study, part["dataset"], part["seed"]): part for study, part in prior_meta()}
    new = []
    for r in rows:
        study, key, seed = r["study"], r["dataset"], r["seed"]
        part = parts[study, key, seed]
        name = key.removeprefix(study + "_")
        assert r["state"] == part.get("state", seed)
        new.append(
            dict(
                study=study,
                stage="historical",
                condition="previous",
                track=track(study, name),
                dataset=name,
                seed=seed,
                state=r["state"],
                method=r["method"],
                n=part["n"],
                p=part["p"],
                test_n=part["test_n"],
                refits=1,
                total=r["fit"],
                peak_mib=r["peak_mib"],
                **values(r),
            )
        )
    return pd.concat([frame, pd.DataFrame(new)], ignore_index=True)


def validate_grid(r):
    """Independently reconstruct each score, tie break, alias and CPU charge."""
    dec = r["decision"]
    old = r["version"] == "090"
    folds = dec["folds"]
    rows = {(x["fold"], x["index"]): x for x in dec["cv"]}
    grid = SHARED if old else TRIG
    assert len(folds) == 3 and len(rows) == len(dec["cv"])
    assert set(rows) == {(f, w["alias"][i]) for f, w in enumerate(folds) for i in grid}
    labels = {}
    for rule in ["shared"] if old else ["shared", "trig", "fold"]:
        ids = SHARED if rule == "shared" else TRIG
        ids_by_fold = {i: [(j, d["alias"][i]) for j, d in enumerate(folds)] for i in ids}
        scores = {i: mean(rows[k]["r2"] for k in ids_by_fold[i]) for i in ids}
        sizes = {i: sum(rows[k]["nodes"] for k in ids_by_fold[i]) for i in ids}
        best = max(ids, key=scores.get)
        if rule == "fold":
            best = min(
                (i for i in ids if scores[i] >= scores[best] - TOLERANCE),
                key=lambda i: (sizes[i], -scores[i], i),
            )
        used = set().union(*map(set, ids_by_fold.values()))
        cost = sum(
            rows[k]["fit"] + rows[k]["score"] + (rows[k]["export"] if rule == "fold" else 0) for k in used
        )
        pick = dec["picks"][rule]
        assert best == pick["index"] and pick["cv_r2"] == scores[best]
        assert len(used) == pick["fits"] and np.isclose(pick["tune"], cost)
        i = dec["aliases"][best]
        labels[rule] = f"grid_{i}" if old else OLD_IDS.get(i, f"grid_{i}")
    if not old:
        labels["two"] = min((labels["trig"], labels["fold"]), key=dec["nodes"].get)
    assert labels == dec["labels"]
    return labels


def fresh_rows(r):
    new = r["version"] == "091"
    stage = r["stage"]
    entry = dict(
        stage=stage,
        study=stage,
        track=r["panel"],
        dataset=r["dataset"],
        seed=r["seed"],
        n=r["n"],
        p=r["p"],
        test_n=r["test_n"],
        state=r["state"],
        condition=r["condition"],
    )
    m = r["models"]
    decision = r["decision"]
    assert decision["nodes"] == {name: rec["nodes"] for name, rec in m.items()}
    if new:
        for key in SETTINGS:
            yield dict(**entry, method=key, refits=1, total=m[key]["fit"], **values(m[key]))
    if stage in ("development", "validation"):
        assert not decision["labels"]
        return
    labels = validate_grid(r)
    for kind, label in labels.items():
        cost = decision["picks"]["fold" if kind == "two" else kind]["tune"]
        used = {labels["trig"], labels["fold"]} if kind == "two" else {label}
        cost += sum(m[i]["fit"] + (m[i]["export"] if len(used) > 1 else 0) for i in sorted(used))
        suffix = {"shared": "shared", "trig": "trig", "fold": "trig_fold", "two": "trig_two"}[kind]
        yield dict(
            **entry, method=r["version"] + "_" + suffix, refits=len(used), total=cost, **values(m[label])
        )


def independent(data):
    assert data["nomination"] == nominate(data["development"], data["validation"])
    ref = {}
    for r in data["final"]:
        key = r["dataset"], r["seed"]
        k = (
            r["digests"],
            r["state"],
            [(f["train"], f["valid"], f["alias"][:6]) for f in r["decision"]["folds"]],
        )
        if r["version"] == "090":
            assert key not in ref
            ref[key] = k
        else:
            assert ref.pop(key) == k
    assert not ref
    return pd.DataFrame(
        [
            row
            for stage in ("development", "validation", "final", "controls")
            for r in data[stage]
            for row in fresh_rows(r)
        ]
    )


def counts(x):
    return int((x > 0.005).sum()), int((x.abs() <= 0.005).sum()), int((x < -0.005).sum())


def interval(delta):
    by_law = delta.groupby(level=["track", "dataset"]).mean().to_numpy()
    draws = np.random.default_rng(91129).choice(by_law, (10000, len(by_law)))
    return np.quantile(draws.mean(axis=1), [0.025, 0.975])


def contrast(a, b, cluster=True):
    assert a.index.equals(b.index)
    d = b.r2 - a.r2
    low, high = interval(d) if cluster else (None, None)
    win, tie, loss = counts(d)
    worst = d.idxmin()
    ds = d.groupby(level=["track", "dataset"]).mean()
    return dict(
        pairs=len(a),
        mean_delta=d.mean(),
        median_delta=d.median(),
        low=low,
        high=high,
        wins=win,
        ties=tie,
        losses=loss,
        large_losses=(d < -0.05).sum(),
        worst_delta=d.min(),
        worst_dataset=worst[2],
        worst_seed=worst[3],
        worst_mean=ds.min(),
        worst_mean_dataset=ds.idxmin()[1],
        same_predictions=(a.prediction == b.prediction).sum(),
        smaller=(b.nodes < a.nodes).sum(),
        larger=(b.nodes > a.nodes).sum(),
        node_ratio=b.nodes.sum() / a.nodes.sum(),
        cpu_ratio=b.total.sum() / a.total.sum(),
        median_cpu_ratio=(b.total / a.total).median(),
        fallback_change=b.undefined.sum() - a.undefined.sum(),
    )


def groups(frame):
    for (stage, panel), g in frame.groupby(["stage", "track"]):
        yield stage, panel, g, True
    old = frame[frame.stage == "historical"]
    yield "historical", "paper_all", old[old.study != "srbench"], False
    yield "historical", "srbench_all", old[old.study == "srbench"], False


def summaries(frame, choices):
    rows, changes = [], []
    contrasts = set(CONTRASTS) | set(choices.items())
    for stage, panel, part, cluster in groups(frame):
        m = {name: g.set_index(KEY).sort_index() for name, g in part.groupby("method")}
        ref = REFERENCE if REFERENCE in m else "balanced"
        for method, b in m.items():
            a = m[ref]
            default = m["balanced"]
            by = b.groupby(level=["track", "dataset"])[METRICS].median()
            outcome = b.exact.dropna()
            stats = contrast(a, b, cluster)
            rows.append(
                dict(
                    stage=stage,
                    track=panel,
                    method=method,
                    reference=ref,
                    datasets=len(by),
                    mean_r2=b.r2.mean(),
                    mean_dataset_r2=by.r2.mean(),
                    **by.median().to_dict(),
                    **stats,
                    total_seconds=b.total.sum(),
                    total_nodes=b.nodes.sum(),
                    test_rows=b.test_n.sum(),
                    undefined=b.undefined.sum(),
                    negative=(b.r2 < 0).sum(),
                    trig_fits=(b.trig_terms > 0).sum(),
                    solved=(b.r2 > 0.999).sum(),
                    exact=outcome.sum(),
                    checkable=len(outcome),
                    cpu_balanced=b.total.sum() / default.total.sum(),
                    nodes_balanced=b.nodes.sum() / default.nodes.sum(),
                    matches_target=bool(
                        stats["mean_delta"] >= -0.005
                        and stats["median_delta"] >= -0.005
                        and b.total.sum() <= 3 * default.total.sum()
                    )
                    if ref == REFERENCE
                    else None,
                )
            )
        for left, right in sorted(contrasts):
            if left in m and right in m:
                changes.append(
                    dict(
                        stage=stage,
                        track=panel,
                        reference=left,
                        method=right,
                        **contrast(m[left], m[right], cluster),
                    )
                )
    return pd.DataFrame(rows), pd.DataFrame(changes)


def controls(frame):
    for (track_name, method), g in frame[frame.stage == "controls"].groupby(["track", "method"]):
        assert g.screened.notna().all()
        n = len(g)
        count = int((g.screened > 0).sum())
        p = count / n
        z = 1.95996398454
        center = (p + z**2 / (2 * n)) / (1 + z**2 / n)
        radius = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n * n)) / (1 + z**2 / n)
        yield dict(
            track=track_name,
            method=method,
            trials=n,
            any_screened=count,
            rate=p,
            low=max(0, center - radius),
            high=min(1, center + radius),
            any_term=(g.terms > 0).sum(),
            mean_r2=g.r2.mean(),
            median_r2=g.r2.median(),
            worst_r2=g.r2.min(),
            fallback=g.undefined.sum(),
        )


def sensitivity(frame):
    synth = frame[(frame.stage == "final") & (frame.track == "synthetic")]
    for key in ("n", "p", "condition"):
        for value, g in synth.groupby(key):
            for name, b in g.groupby("method"):
                yield dict(
                    factor=key,
                    value=value,
                    method=name,
                    pairs=len(b),
                    mean_r2=b.r2.mean(),
                    median_r2=b.r2.median(),
                    mean_delta=b.delta_r2.mean(),
                    median_delta=b.delta_r2.median(),
                    worst_delta=b.delta_r2.min(),
                    nodes=b.nodes.median(),
                    terms=b.terms.median(),
                    total=b.total.median(),
                    undefined=b.undefined.sum(),
                )


def tables(frame, choices):
    assert not frame.duplicated([*KEY, "method"]).any()
    assert frame.r2.notna().all() and np.isfinite(frame.r2).all()
    assert (frame.nodes >= 1).all() and (frame.total >= frame.fit).all()
    frame = frame.sort_values([*KEY, "method"]).reset_index(drop=True)
    for stage, n, k in (
        ("historical", 395, 24),
        ("development", 30, 15),
        ("validation", 33, 15),
        ("final", 131, 20),
        ("controls", 132, 19),
    ):
        g = frame[frame.stage == stage]
        assert len(g) == n * k and (g.groupby(KEY).method.nunique() == k).all()
    ref = frame[frame.method == REFERENCE].set_index(KEY)
    frame = frame.join(ref[["r2", "nodes"]].add_prefix("reference_"), on=KEY)
    frame["delta_r2"] = frame.r2 - frame.reference_r2
    frame["delta_nodes"] = frame.nodes - frame.reference_nodes
    datasets = frame.groupby(["stage", "track", "dataset", "method"]).agg(
        splits=("seed", "size"),
        mean_r2=("r2", "mean"),
        r2=("r2", "median"),
        sd_r2=("r2", "std"),
        min_r2=("r2", "min"),
        mean_delta=("delta_r2", "mean"),
        worst_delta=("delta_r2", "min"),
        nodes=("nodes", "median"),
        terms=("terms", "median"),
        rmse=("rmse", "median"),
        mae=("mae", "median"),
        total=("total", "median"),
        undefined=("undefined", "sum"),
        negative=("r2", lambda d: (d < 0).sum()),
    )
    summary, changes = summaries(frame[frame.stage != "controls"], choices)
    return dict(
        splits=frame,
        datasets=datasets.reset_index(),
        summary=summary,
        contrasts=changes,
        controls=pd.DataFrame(controls(frame)),
        strata=pd.DataFrame(sensitivity(frame)),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", action="store_true")
    args = p.parse_args()
    if args.collect:
        rows = collect_history(root_dir())
        data = collect_fresh(root_dir())
    else:
        rows = read_gz(HISTORICAL)
        data = read_gz(INDEPENDENT)
    print("Repeated formulas, scored predictions", verify_history(rows))
    frame = pd.concat([historical(rows), independent(data)], ignore_index=True)
    reports = tables(frame, data["nomination"]["choices"])
    if args.collect:
        save_gz(HISTORICAL, rows)
        save_gz(INDEPENDENT, data)
    for name, table in reports.items():
        table.to_csv(HERE / f"{name}.csv", index=False, float_format="%.12g")
    print("Verified", len(frame), "method and split pairs")


if __name__ == "__main__":
    main()
