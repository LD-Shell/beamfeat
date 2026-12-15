"""Descriptive checks for large reductions, term swaps and seed variation."""

from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np
from design import key
from methods import ARMS
from report import HERE, load_stage, write

PAIRS = [("A", m) for m in ARMS if m != "A"] + [
    ("B", "C"),
    ("C", "D"),
    ("R", "B"),
    ("R", "S"),
    ("R", "T"),
    ("E", "J"),
    ("G", "J"),
]


def transition(before, after):
    if before["features"] == after["features"]:
        return "same"
    old, new = before["terms"], after["terms"]
    if old == new:
        return "swap"
    if new > old:
        return "more"
    return "half_or_less" if 2 * new <= old else "fewer"


def summaries(rows):
    for before, after in PAIRS:
        groups = defaultdict(list)
        for r in rows:
            groups[transition(r[before], r[after])].append(r)
        for kind, subset in sorted(groups.items()):
            delta = np.array([r[after]["r2"] - r[before]["r2"] for r in subset])
            a = [r[before] for r in subset]
            b = [r[after] for r in subset]
            yield dict(
                contrast=f"{after}-{before}",
                change=kind,
                splits=len(subset),
                same_prediction=sum(x["prediction"] == y["prediction"] for x, y in zip(a, b)),
                same_screen=sum(x["screen"] == y["screen"] for x, y in zip(a, b)),
                mean_delta=delta.mean(),
                median_delta=np.median(delta),
                worst=delta.min(),
                losses=np.sum(delta < -0.005),
                gains=np.sum(delta > 0.005),
                median_terms_before=np.median([x["terms"] for x in a]),
                median_terms_after=np.median([x["terms"] for x in b]),
                median_nodes_before=np.median([x["nodes"] for x in a]),
                median_nodes_after=np.median([x["nodes"] for x in b]),
                lost_form=sum(x["structure"] and not y["structure"] for x, y in zip(a, b)),
                gained_form=sum(y["structure"] and not x["structure"] for x, y in zip(a, b)),
            )


def replicate_changes(rows):
    """Distinguish a large loss on both splits of a pool from a loss on one."""
    for before, after in PAIRS:
        for family in ["all", *sorted({r["family"] for r in rows})]:
            subset = [r for r in rows if family in ("all", r["family"])]
            delta = np.array([r[after]["r2"] - r[before]["r2"] for r in subset]).reshape(-1, 2)
            for threshold in (0.005, 0.05):
                losses = (delta < -threshold).sum(axis=1)
                gains = (delta > threshold).sum(axis=1)
                yield dict(
                    contrast=f"{after}-{before}",
                    family=family,
                    threshold=threshold,
                    pools=len(delta),
                    losses_one=np.sum(losses == 1),
                    losses_both=np.sum(losses == 2),
                    gains_one=np.sum(gains == 1),
                    gains_both=np.sum(gains == 2),
                    opposite=np.sum((gains == 1) & (losses == 1)),
                )


def large_losses(rows):
    """Show the other split and the complete path to D for every flagged regression."""
    for i, row in enumerate(rows):
        other = rows[i ^ 1]
        assert key(other).rsplit("_", 1)[0] == key(row).rsplit("_", 1)[0]
        for before, after in PAIRS:
            left, right = row[before], row[after]
            delta = right["r2"] - left["r2"]
            if delta >= -0.1:
                continue
            yield dict(
                case=key(row),
                contrast=f"{after}-{before}",
                change=transition(left, right),
                delta=delta,
                other_split=other[after]["r2"] - other[before]["r2"],
                reassign=row["R"]["r2"] - row["A"]["r2"],
                reduced=row["B"]["r2"] - row["R"]["r2"],
                prefix=row["C"]["r2"] - row["B"]["r2"],
                deletion=row["D"]["r2"] - row["C"]["r2"],
                strength=row["strength"],
                disturbance=row["disturbance"],
                correlated=row["correlated"],
                terms_before=left["terms"],
                terms_after=right["terms"],
                nodes_before=left["nodes"],
                nodes_after=right["nodes"],
                undefined_before=left["undefined"],
                undefined_after=right["undefined"],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", nargs="+", choices=("development", "validation", "final"))
    args = parser.parse_args()
    for stage in args.stages:
        records = load_stage(stage, False)
        write(HERE / f"{stage}_transitions.csv", list(summaries(records)))
        write(HERE / f"{stage}_repeat.csv", list(replicate_changes(records)))
        losses = sorted(large_losses(records), key=lambda row: row["delta"])
        if losses:
            write(HERE / f"{stage}_losses.csv", losses)
