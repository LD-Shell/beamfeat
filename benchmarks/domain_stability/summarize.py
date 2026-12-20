"""Replay the comparisons with paired intervals over independent units."""

import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def bootstrap(rows):
    rng = np.random.default_rng(499158)
    strata = defaultdict(list)
    for i, row in enumerate(rows):
        strata[row["family"]].append(i)
    if rows[0]["panel"] == "laws":
        return np.column_stack([rng.choice(ids, size=(2000, len(ids))) for ids in strata.values()])
    if len(strata) == 1:
        return None
    ids = np.array(list(strata.values()))
    return ids[rng.integers(len(ids), size=(2000, len(ids)))].reshape(2000, -1)


def summary(rows, arm, partition):
    results = [r["fits"][arm] for r in rows]
    reference = [r["fits"]["A"] for r in rows]

    def field(k):
        return np.asarray([r[k] for r in results])

    def metric(k):
        return np.asarray([r[partition][k] for r in results])

    r2 = metric("r2")
    delta = r2 - [r[partition]["r2"] for r in reference]
    resampled = bootstrap(rows)
    low, high = (
        (None, None) if resampled is None else np.quantile(delta[resampled].mean(axis=1), [0.025, 0.975])
    )

    def recovery(k):
        return sum(r[k] is True for r in results) if rows[0]["panel"] == "laws" else None

    return dict(
        splits=len(rows),
        mean_r2=r2.mean(),
        median_r2=np.median(r2),
        mean_delta=delta.mean(),
        low=low,
        high=high,
        median_delta=np.median(delta),
        worst=delta.min(),
        best=delta.max(),
        identical=sum(
            a[partition]["prediction"] == b[partition]["prediction"] for a, b in zip(results, reference)
        ),
        negative=int((r2 < 0).sum()),
        below_minus_one=int((r2 < -1).sum()),
        nrmse=metric("nrmse").mean(),
        extreme=metric("extreme").sum(),
        undefined=metric("undefined").sum(),
        test=metric("n").sum(),
        nodes=np.median(field("nodes")),
        terms=np.median(field("terms")),
        cpu=np.median(field("cpu")),
        cpu_ratio=np.median(field("cpu") / [r["cpu"] for r in reference]),
        removed=field("removed").sum(),
        possible=field("possible").sum(),
        charged=field("charged").sum(),
        chosen_charged=field("chosen_charged").sum(),
        empty=int((field("rejected") == 0).sum()),
        shared=int((~field("held_out")).sum()),
        basis=recovery("basis"),
        identity=recovery("identity"),
    )


def report(rows):
    groups = defaultdict(list)
    for row in rows:
        for name in ("all", row["family"]):
            groups[row["panel"], name].append(row)
    for (panel, family), group in groups.items():
        for part in ("inside", "outside"):
            for arm in "ABCD":
                yield dict(panel=panel, family=family, partition=part, arm=arm, **summary(group, arm, part))


if __name__ == "__main__":
    with gzip.open(ROOT / "paired.jsonl.gz", "rt") as source:
        rows = list(map(json.loads, source))
    assert len(rows) == len({(r["family"], r["seed"]) for r in rows}) == 116
    assert all(set(r["fits"]) == set("ABCD") for r in rows)
    records = list(report(rows))
    with (ROOT / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=records[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(records)
