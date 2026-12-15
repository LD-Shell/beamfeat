"""Exploratory split comparisons on earlier real-data and SRBench protocols."""

from __future__ import annotations

import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PANEL = {"base": "A", "path": "C", "backward": "D", "light": "E", "node": "F", "beam": "G", "joint": "H"}


def load():
    with gzip.open(HERE.parent / "equation_complexity/panel.jsonl.gz", "rt") as f:
        prior = {(r["dataset"], str(r["seed"]), PANEL[r["option"]]): r for r in map(json.loads, f)}
    for name, count in (("real", 120), ("panel", 125)):
        with (HERE / f"{name}.csv").open() as f:
            table = list(csv.DictReader(f))
        assert len(table) == len({(r["study"], r["dataset"], r["split"]) for r in table}) == count
        for row in table:
            dataset, split = row["dataset"], row["split"]
            group = row["study"]
            values = {a: (float(row[a]), int(row[a + "_nodes"])) for a in "ABCD"}
            if "J" in row:
                values["J"] = float(row["J"]), int(row["J_nodes"])
            if group == "panel":
                group = "first_principles" if dataset.startswith("first_principles_") else "black_box"
                for a in PANEL.values():
                    ref = prior[dataset, split, a]
                    if a in values:
                        assert np.isclose(ref["r2"], values[a][0], rtol=1e-9, atol=1e-9)
                    values[a] = ref["r2"], ref["full_nodes"]
            yield group, dataset, split, values


def summarize(rows, *, by_dataset=False):
    groups = defaultdict(list)
    for study, dataset, split, values in rows:
        groups[study, dataset if by_dataset else None].append((dataset, split, values))
    for (study, dataset), pairs in groups.items():
        pairs.sort()
        names = sorted({dataset for dataset, _, _ in pairs})
        assert all(sum(d == name for d, _, _ in pairs) == 5 for name in names)
        indices = np.random.default_rng(137).integers(len(names), size=(4000, len(names)))
        compared = [(a, "A") for a in pairs[0][2] if a != "A"] + [("C", "B"), ("D", "C")]
        for arm, reference in compared:
            left = np.array([r[arm] for _, _, r in pairs])
            right = np.array([r[reference] for _, _, r in pairs])
            delta = left[:, 0] - right[:, 0]
            means = delta.reshape(len(names), -1).mean(axis=1)
            lo, hi = np.quantile(means[indices].mean(axis=1), [0.025, 0.975])
            worst = pairs[delta.argmin()]
            result = dict(
                study=study,
                contrast=f"{arm}-{reference}",
                datasets=len(names),
                splits=len(pairs),
                reference_r2=right[:, 0].mean(),
                r2=left[:, 0].mean(),
                mean_delta=delta.mean(),
                low=lo,
                high=hi,
                median_delta=np.median(delta),
                gains=np.sum(delta > 0.005),
                losses=np.sum(delta < -0.005),
                unchanged=np.sum(abs(delta) <= 1e-12),
                node_changes=np.sum(left[:, 1] != right[:, 1]),
                reference_nodes=np.median(np.median(right[:, 1].reshape(-1, 5), axis=1)),
                nodes=np.median(np.median(left[:, 1].reshape(-1, 5), axis=1)),
                worst=delta.min(),
                case=worst[0],
                split=worst[1],
            )
            if by_dataset:
                result["dataset"] = dataset
                for k in ("low", "high", "case", "datasets"):
                    del result[k]
            yield result


if __name__ == "__main__":
    rows = list(load())
    for name in ("previous", "datasets"):
        results = list(summarize(rows, by_dataset=name == "datasets"))
        with (HERE / f"{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, results[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(results)
