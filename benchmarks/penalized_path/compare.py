"""Rebuild pooled estimates, direct contrasts and decision checks from the archives."""

from __future__ import annotations

import csv
from collections import defaultdict
from itertools import combinations
from statistics import mean, stdev

import numpy as np
from run_path import ARMS, HERE, archive, key

from report import bootstrap, contrast, gates, subgroups, summarize, write  # isort: skip

PAIRS = ("PH", "PA", "PJ", "PC", "PD", "PQ", "QJ", "HJ", "HA", "JA", "CA", "DA", "BA", "CB", "CD")
INTERACTIONS = {
    "reserve_change": ("QA", "JB"),
    "prefix_change": ("PB", "QC"),
    "removing_deletion_change": ("PD", "HC"),
}


def comparison(rows, samples, pair):
    a, b = pair
    stats = contrast(rows, samples, a, b)

    def values(m, field):
        return np.asarray([r[m][field] for r in rows])

    left, right = values(a, "nodes"), values(b, "nodes")
    ratio = left[samples].sum(axis=1) / right[samples].sum(axis=1)
    lo, hi = np.quantile(ratio, (0.025, 0.975))
    matches = dict.fromkeys(("gained", "lost", "recovery_delta", "rec_low", "rec_high"))
    if rows[0]["family"] != "null":
        change = values(a, "structure").astype(int) - values(b, "structure")
        rec_lo, rec_hi = np.quantile(change[samples].mean(axis=1), (0.025, 0.975))
        matches.update(
            gained=sum(change > 0),
            lost=sum(change < 0),
            recovery_delta=change.mean(),
            rec_low=rec_lo,
            rec_high=rec_hi,
        )
    twice = None
    if rows[0]["stage"] != "control":
        loss = values(a, "r2") - values(b, "r2") < -0.005
        twice = np.sum(loss.reshape(-1, 2).all(axis=1))
    return dict(
        contrast=f"{a}-{b}",
        splits=len(rows),
        **stats,
        lost_twice=twice,
        shorter=np.sum(left < right),
        longer=np.sum(left > right),
        median_node_change=np.median(left - right),
        size_ratio=left.sum() / right.sum(),
        size_low=lo,
        size_high=hi,
        **matches,
    )


def estimates(rows):
    details, pairs, interactions = [], [], []
    for group, level, subset in subgroups(rows):
        samples = bootstrap(subset, 2000 if group in {"overall", "family"} else 500)
        for arm in ARMS:
            details.append(dict(group=group, level=level, **summarize(subset, arm, samples)))
        for pair in PAIRS:
            pairs.append(dict(group=group, level=level, **comparison(subset, samples, pair)))
        for effect, (plus, minus) in INTERACTIONS.items():
            interactions.append(
                dict(group=group, level=level, effect=effect, **contrast(subset, samples, plus, minus))
            )
    return details, pairs, interactions


def decide(details, null, pairs):
    checks = next(row for row in gates(details, null, False) if row["arm"] == "P")
    effects = {r["contrast"]: r for r in pairs if r["group"] == "overall"}
    medians = {r["arm"]: r["median_nodes"] for r in details if r["group"] == "overall"}
    checks.update(
        higher_than_H=effects["P-H"]["mean_low"] > 0,
        retains_H_recovery=effects["P-H"]["recovery_delta"] >= -0.01,
        smaller_than_J=effects["P-J"]["size_ratio"] <= 0.8,
        median_no_larger_than_J=medians["P"] <= medians["J"],
    )
    checks["passes_against_A"] = checks.pop("accepted")
    checks["supported"] = all(v for k, v in checks.items() if k != "arm")
    return checks


def changes(rows):
    """Compare gains on the same validation observations to gains after the full refit."""
    for left, right in ("PQ", "HP", "CB", "DC"):
        changed = [r for r in rows if r[left]["features"] != r[right]["features"]]
        groups = defaultdict(list)
        for row in changed:
            a, b = row[left], row[right]
            score = a["inner"]
            old = b["inner"]["chosen"] if b["inner"] else score["last"]
            if old is None:
                continue
            inner = score["chosen"] - old
            for group in ("all", "higher" if inner > 0 else "lower_or_equal"):
                groups[group].append((inner, a["r2"] - b["r2"], score["trials"]))
        for group, values in sorted(groups.items()):
            inner, test, trials = np.asarray(values).T
            yield dict(
                contrast=f"{left}-{right}",
                selected_score=group,
                splits=len(values),
                median_trials=np.median(trials),
                inner_gain=inner.mean(),
                outer_gain=test.mean(),
                losses=np.sum(test < -0.005),
                gains=np.sum(test > 0.005),
            )


def by_split(rows):
    for i, row in enumerate(rows):
        other = rows[i ^ 1]
        assert key(row).rsplit("_", 1)[0] == key(other).rsplit("_", 1)[0]
        result = {"case": key(row)}
        for pair in PAIRS:
            a, b = pair
            result[f"{a}-{b}"] = row[a]["r2"] - row[b]["r2"]
        result["companion_P-H"] = other["P"]["r2"] - other["H"]["r2"]
        result["companion_P-A"] = other["P"]["r2"] - other["A"]["r2"]
        for m in "AJQCPH":
            for field in ("r2", "terms", "nodes", "rejected", "structure", "undefined"):
                result[f"{m}_{field}"] = row[m][field]
        yield result


def stability(rows):
    for m in ARMS:
        gaps, sizes, match, identical = [], [], [], []
        for row in rows:
            if "repeat" not in row:
                continue
            fits = [r[m] for r in (row, *row["repeat"])]
            gaps.append(stdev(r["r2"] for r in fits))
            sizes.append(stdev(r["nodes"] for r in fits))
            identical.append(len({tuple(r["features"]) for r in fits}) == 1)
            for a, b in combinations([set(f["features"]) for f in fits], 2):
                match.append(len(a & b) / len(a | b) if a or b else 1)
        yield dict(
            arm=m,
            pools=len(gaps),
            mean_r2_sd=mean(gaps),
            median_r2_sd=np.median(gaps),
            maximum_r2_sd=max(gaps),
            mean_node_sd=mean(sizes),
            mean_jaccard=mean(match),
            identical_features=sum(identical),
        )


def previous(rows):
    """Sample entire datasets in the study intervals. Each dataset supplies five splits."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["study"], ""].append(row)
        groups[row["study"], row["dataset"]].append(row)
    for (study, dataset), subset in sorted(groups.items()):
        subset.sort(key=lambda r: (r["dataset"], int(r["split"])))
        names = {r["dataset"] for r in subset}
        assert all(sum(r["dataset"] == d for r in subset) == 5 for d in names)
        samples = np.random.default_rng(1281).integers(len(names), size=(4000, len(names)))
        for a, b in PAIRS:
            delta = np.array([float(r[a]) - float(r[b]) for r in subset])
            means = delta.reshape(-1, 5).mean(axis=1)
            low, high = np.quantile(means[samples].mean(axis=1), [0.025, 0.975])
            worst = subset[int(delta.argmin())]
            left, right = (np.array([int(r[m + "_nodes"]) for r in subset]) for m in (a, b))
            yield dict(
                study=study,
                dataset=dataset,
                contrast=f"{a}-{b}",
                splits=len(subset),
                score=mean(float(r[a]) for r in subset),
                mean_delta=delta.mean(),
                median_delta=np.median(delta),
                low=low if not dataset else None,
                high=high if not dataset else None,
                losses=sum(delta < -0.005),
                gains=sum(delta > 0.005),
                worst=delta.min(),
                worst_case=worst["dataset"],
                split=worst["split"],
                median_nodes=np.median(np.median(left.reshape(-1, 5), axis=1)),
                reference_nodes=np.median(np.median(right.reshape(-1, 5), axis=1)),
                smaller=sum(left < right),
            )


if __name__ == "__main__":
    control, _, _ = estimates(archive("control"))
    rows = archive("fresh")
    details, pairs, interactions = estimates(rows)
    write(HERE / "control.csv", control)
    write(HERE / "groups.csv", details)
    write(HERE / "pairs.csv", pairs)
    write(HERE / "interactions.csv", interactions)
    write(HERE / "decision.csv", [decide(details, control, pairs)])
    write(HERE / "validation.csv", list(changes(rows)))
    write(HERE / "seeds.csv", list(stability(rows)))
    write(HERE / "splits.csv", list(by_split(rows)))
    with (HERE / "earlier.csv").open() as f:
        write(HERE / "previous.csv", list(previous(csv.DictReader(f))))
