"""Check completed stages and summarize paired changes with pool-level uncertainty."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from design import FAMILIES, jobs, key
from experiment import profile_cell
from methods import ARMS, CONTROLS

HERE = Path(__file__).resolve().parent
# Positive weights minus negative weights, aligned by split before aggregation.
CONTRASTS = {
    "reserve": (("B",), ("A",)),
    "reassignment": (("R",), ("A",)),
    "reduced_both": (("B",), ("R",)),
    "search_only": (("S",), ("R",)),
    "screen_only": (("T",), ("R",)),
    "sample_interaction": (("B", "R"), ("S", "T")),
    "prefix": (("C",), ("B",)),
    "deletion": (("D",), ("C",)),
    "backward_total": (("D",), ("A",)),
    "node_light": (("E",), ("A",)),
    "node_strong": (("F",), ("A",)),
    "beam": (("G",), ("A",)),
    "node_beam": (("J", "A"), ("E", "G")),
    "node_backward": (("K", "A"), ("D", "E")),
    "beam_backward": (("L", "A"), ("D", "G")),
    "three_way": (("H", "D", "E", "G"), ("K", "L", "J", "A")),
    "joint_total": (("H",), ("A",)),
    "adaptive_vs_fixed": (("AD",), ("D",)),
    "one_se_vs_prefix": (("SE",), ("C",)),
    "frontier_vs_prefix": (("PF",), ("C",)),
    "adaptive_node_vs_light": (("NP",), ("E",)),
    "cross_fit_vs_prefix": (("XF",), ("C",)),
}


def write(path, records):
    def display(value):
        if not isinstance(value, (float, np.floating)):
            return value
        # Do not turn small errors into zero or a near-perfect score into 1.
        rounded = round(float(value), 9)
        return value if rounded in (-1, 0, 1) else rounded

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, records[0].keys(), lineterminator="\n")
        writer.writeheader()
        for row in records:
            writer.writerow({k: display(v) for k, v in row.items()})


def check(row, job):
    assert all(row[k] == v for k, v in job.items())
    for arm in ARMS:
        fit = row[arm]
        assert 0 < fit["simplified"] <= fit["nodes"]
        assert 0 <= fit["false"] <= fit["rejected"]
        assert fit["terms"] == len(fit["features"]) <= fit["rejected"]
        assert 0 <= fit["undefined"] <= job["n"]
        assert np.isfinite(fit["r2"]) and np.isclose(fit["r2"], 1 - fit["nrmse"] ** 2, atol=1e-12)
        assert fit["cpu"] > 0
        assert fit["search_rows"] + fit["screen_rows"] + fit["reserved"] == job["n"]
        if fit["terms"] < fit["rejected"]:
            assert fit["scope"] != "printed equation"
    for group in (("A", "E", "F", "NP", "XF"), ("B", "C", "D", "K", "SE", "PF"), ("G", "J"), ("H", "L")):
        for field in ("screen", "allocation", "rejected", "false"):
            assert len({row[m][field] for m in group}) == 1
    assert row["R"]["reserved"] == 0
    assert row["B"]["reserved"] == round(job["n"] * 0.2)
    assert row["S"]["search_rows"] == row["B"]["search_rows"]
    assert row["T"]["screen_rows"] == row["B"]["screen_rows"]
    if job["n"] < 200:
        assert row["AD"]["prediction"] == row["A"]["prediction"]


def load_stage(stage, pack):
    archive = HERE / f"{stage}.jsonl.gz"
    tasks = sorted(jobs(stage), key=key)
    if pack:
        rows = []
        for job in tasks:
            row = json.loads((HERE / "raw" / (key(job) + ".json")).read_text())
            if stage != "control" and profile_cell(job):
                row["profile"] = {}
                for arm in ARMS:
                    profile = json.loads((HERE / "profile" / (key(job) + arm + ".json")).read_text())[arm]
                    row["profile"][arm] = {k: profile[k] for k in ("peak_mib", "cpu", "seconds")}
                    for k, value in row[arm].items():
                        if k != "cpu":
                            assert value == profile[k], (job, arm, k, value, profile[k])
            rows.append(row)
    else:
        with gzip.open(archive, "rt") as f:
            rows = list(map(json.loads, f))
    assert len(tasks) == len(rows) == len({key(r) for r in rows})
    for row, job in zip(rows, tasks):
        check(row, job)
    if pack:
        raw = "".join(json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n" for r in rows)
        archive.write_bytes(gzip.compress(raw.encode(), mtime=0))
    return rows


def bootstrap(rows, repetitions=2000):
    """Sample whole independent pools within fixed family by size strata."""
    strata = defaultdict(lambda: defaultdict(list))
    for i, r in enumerate(rows):
        strata[r["family"], r["n"]][key(r).rsplit("_", 1)[0]].append(i)
    rng = np.random.default_rng(302885)
    blocks = []
    for pools in strata.values():
        indices = np.array(list(pools.values()))
        draws = rng.integers(len(indices), size=(repetitions, len(indices)))
        blocks.append(indices[draws].reshape(repetitions, -1))
    return np.concatenate(blocks, axis=1)


def paired(delta, samples):
    sampled = delta[samples]
    lo, hi = np.quantile(sampled.mean(axis=1), [0.025, 0.975])
    med_lo, med_hi = np.quantile(np.median(sampled, axis=1), [0.025, 0.975])
    return dict(
        mean_delta=np.mean(delta),
        mean_low=lo,
        mean_high=hi,
        median_delta=np.median(delta),
        median_low=med_lo,
        median_high=med_hi,
        worst=delta.min(),
        best=delta.max(),
        loss005=int(np.sum(delta < -0.005)),
        loss10=int(np.sum(delta < -0.1)),
        gain005=int(np.sum(delta > 0.005)),
    )


def contrast(rows, samples, pos, neg):
    def effect(k):
        return np.array([sum(r[m][k] for m in pos) - sum(r[m][k] for m in neg) for r in rows])

    delta = effect("r2")
    direct = len(pos) == 1

    def matches(field):
        return sum(r[pos[0]][field] == r[neg[0]][field] for r in rows) if direct else None

    return dict(
        **paired(delta, samples),
        mean_nodes=effect("nodes").mean(),
        mean_terms=effect("terms").mean(),
        same_features=matches("features"),
        same_prediction=matches("prediction"),
        same_screen=matches("screen"),
        worst_split=key(rows[delta.argmin()]),
    )


def timing(rows, arm):
    selected = [r["profile"] for r in rows if "profile" in r]
    result = {"timed": len(selected)}
    for k in ("cpu", "seconds", "peak_mib"):
        result[k] = np.median([x[arm][k] for x in selected]) if selected else None
        result[k + "_ratio"] = np.median([x[arm][k] / x["A"][k] for x in selected]) if selected else None
    return result


def interval(successes, n):
    """Wilson interval, used only for independent null pools."""
    z = 1.95996398454
    p = successes / n
    midway = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / (1 + z**2 / n)
    return max(0.0, midway - half), min(1.0, midway + half)


def summarize(rows, arm, samples):
    def series(field, method=arm):
        return np.asarray([r[method][field] for r in rows])

    scores = series("r2")
    delta = scores - series("r2", "A")
    complete = (series("undefined") == 0) & (series("undefined", "A") == 0)
    signal = rows[0]["stage"] != "control"
    pool_width = 2 if signal else 1
    pools = delta.reshape(-1, pool_width).mean(axis=1)
    stability, volatility = [], []
    if signal:
        for r, s in zip(rows[::2], rows[1::2]):
            assert key(r).rsplit("_", 1)[0] == key(s).rsplit("_", 1)[0]
            a, b = set(r[arm]["features"]), set(s[arm]["features"])
            stability.append(len(a & b) / len(a | b) if a or b else 1)
            volatility.append(abs(r[arm]["r2"] - s[arm]["r2"]))
    nodes, base = series("nodes"), series("nodes", "A")
    ratio = nodes[samples].sum(axis=1) / base[samples].sum(axis=1)
    size_lo, size_hi = np.quantile(ratio, [0.025, 0.975])
    rec = {}
    if rows[0]["family"] != "null":
        change = series("structure").astype(float) - series("structure", "A")
        rec["recovery"] = np.mean(series("structure"))
        rec["literal"] = np.mean(series("literal"))
        rec["recovery_delta"] = np.mean(change)
        rec["rec_low"], rec["rec_high"] = np.quantile(change[samples].mean(axis=1), [0.025, 0.975])
    else:
        rec = dict.fromkeys(("recovery", "literal", "recovery_delta", "rec_low", "rec_high"))
    undefined = series("undefined")
    rejected = series("rejected") > 0
    low, high = interval(rejected.sum(), len(rows)) if rows[0]["family"] == "null" else (None, None)
    return dict(
        arm=arm,
        splits=len(rows),
        pools=len(pools),
        r2=scores.mean(),
        median_r2=np.median(scores),
        **paired(delta, samples),
        pool_loss05=np.mean(pools < -0.05),
        worst_pool=pools.min(),
        worst_split=key(rows[delta.argmin()]),
        complete_pairs=complete.sum(),
        complete_delta=delta[complete].mean() if complete.any() else None,
        rmse=series("rmse").mean(),
        nrmse=series("nrmse").mean(),
        mae=series("mae").mean(),
        mean_nodes=nodes.mean(),
        median_nodes=np.median(nodes),
        size_ratio=nodes.sum() / base.sum(),
        size_low=size_lo,
        size_high=size_hi,
        med_ratio=np.median(nodes) / np.median(base),
        shorter=np.mean(nodes < base),
        factored=series("simplified").mean(),
        median_factored=np.median(series("simplified")),
        terms=series("terms").mean(),
        median_terms=np.median(series("terms")),
        **rec,
        undefined=undefined.sum(),
        undefined_rate=undefined.sum() / sum(r["n"] for r in rows),
        incomplete=(undefined > 0).sum(),
        any_rejection=rejected.mean(),
        null_low=low,
        null_high=high,
        known_false=series("false").mean(),
        known_fdp=series("fdp").mean(),
        extra=series("extra").mean(),
        mean_jaccard=np.mean(stability) if stability else None,
        median_abs_r2_gap=np.median(volatility) if volatility else None,
        cpu_estimate=np.median(series("cpu")),
        estimated_cpu_ratio=np.median(series("cpu") / series("cpu", "A")),
        **timing(rows, arm),
    )


def subgroups(rows):
    if rows[0]["stage"] != "control":
        yield "overall", "all", rows
    fields = ["family", "family_n"]
    if rows[0]["stage"] != "control":
        fields += ["n", "p", "noise", "correlated", "strength", "disturbance", "true_size"]
    for field in fields:
        groups = defaultdict(list)
        for r in rows:
            if field == "family_n":
                value = f"{r['family']}_{r['n']}"
            elif field == "true_size":
                value = "1-5" if r["true_nodes"] <= 5 else "6-12" if r["true_nodes"] <= 12 else "13+"
            else:
                value = str(r[field])
            groups[value].append(r)
        for value, subset in sorted(groups.items()):
            yield field, value, subset


def results(stage, rows):
    details, effects = [], []
    for field, value, subset in subgroups(rows):
        samples = bootstrap(subset, 2000 if field in {"overall", "family"} else 500)
        for arm in ARMS:
            details.append(dict(group=field, level=value, **summarize(subset, arm, samples)))
        for name, (pos, neg) in CONTRASTS.items():
            effects.append(
                dict(
                    group=field,
                    level=value,
                    contrast=name,
                    splits=len(subset),
                    **contrast(subset, samples, pos, neg),
                )
            )
    write(HERE / f"{stage}_groups.csv", details)
    write(HERE / f"{stage}_contrasts.csv", effects)
    return details


def gates(details, control, development):
    for r in details:
        if r["group"] != "overall":
            continue
        arm = r["arm"]
        part = [v for v in details if v["arm"] == arm]
        null = next(v for v in control if v["arm"] == arm and v["group"] == "family" and v["level"] == "null")
        test = dict(
            eligible=arm not in CONTROLS | {"A"},
            mean=r["mean_delta"] >= -0.002,
            lower_bound=development or r["mean_low"] >= -0.005,
            median=r["median_delta"] >= -0.005,
            family=min(v["mean_delta"] for v in part if v["group"] == "family") >= -0.010,
            family_n=min(v["mean_delta"] for v in part if v["group"] == "family_n") >= -0.025,
            tails=r["pool_loss05"] <= 0.05,
            size=r["med_ratio"] <= 0.8 or (r["size_ratio"] <= 0.8 and r["med_ratio"] <= 1),
            recovery=r["recovery_delta"] >= -0.01,
            coverage=r["undefined"]
            <= next(v["undefined"] for v in details if v["group"] == "overall" and v["arm"] == "A"),
            calibration=null["null_low"] <= 0.10,
            cpu=r["cpu_ratio"] <= 1.25,
            memory=r["peak_mib_ratio"] <= 1.25,
        )
        yield dict(arm=arm, accepted=all(test.values()), **test)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="+", choices=FAMILIES)
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    control = None
    for stage in dict.fromkeys(["control", *args.stage]):
        rows = load_stage(stage, args.pack and stage in args.stage)
        details = results(stage, rows)
        if stage == "control":
            control = details
            continue
        decisions = list(gates(details, control, stage == "development"))
        write(HERE / f"{stage}_gates.csv", decisions)
        print(stage, len(rows), "splits, eligible", [r["arm"] for r in decisions if r["accepted"]])
