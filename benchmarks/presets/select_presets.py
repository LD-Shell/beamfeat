"""Choose the shortlist and freeze the settings. Final data are never read here."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict

import numpy as np
from evaluate import HERE, options, read

TARGETS = {"default": (None, 0, 0.010), "compact": (0.60, 0.005, 0.025), "minimal": (0.375, 0.015, 0.050)}
WEIGHTS = {"synthetic": 0.8, "real": 0.2}


def paired(records, base):
    group = defaultdict(dict)
    for r in records:
        key = (r["pool"], r["split"], r["trial"])
        assert r["id"] not in group[key]
        group[key][r["id"]] = r
    ids = set(next(iter(group.values())))
    for g in group.values():
        assert set(g) == ids and base in g
        assert len({(r["seed"], r["test"], r["n"], r["p"]) for r in g.values()}) == 1
        for r in g.values():
            yield r, g[base]


def stats(matches):
    a, b = zip(*matches)

    def vec(rows, k):
        return np.array([r[k] for r in rows], dtype=float)

    change = vec(a, "r2") - vec(b, "r2")
    family = np.array([r["family"] for r in a])
    worst = min(np.mean(change[family == f]) for f in sorted(set(family)))

    def rate(rows):
        return vec(rows, "undefined").sum() / vec(rows, "test").sum()

    recovery = np.mean(vec(a, "structure") - vec(b, "structure")) if a[0]["structure"] is not None else 0.0
    return dict(
        n=len(a),
        r2=vec(a, "r2").mean(),
        mean=change.mean(),
        median=np.median(change),
        worst=worst,
        tail=np.quantile(change, 0.05),
        variation=np.std(change),
        recovery=recovery,
        undefined=rate(a) - rate(b),
        nodes=np.median(vec(a, "nodes")),
        ratio=vec(a, "nodes").sum() / vec(b, "nodes").sum(),
        cpu=np.median(vec(a, "cpu") / vec(b, "cpu")),
    )


def penalty(row, goal):
    """Smaller is better. All penalties are in units of test R²."""
    target, loss, limit = TARGETS[goal]

    def pos(x):
        return max(0, x)

    risk = (
        0.65 * (-row["mean"])
        + 0.35 * (-row["median"])
        + 0.06 * pos(-row["tail"])
        + 0.03 * row["variation"]
        + 0.10 * pos(-row["worst"] - limit)
        + 0.10 * pos(-row["recovery"])
        + 2 * pos(row["undefined"])
        + 0.004 * pos(round(row["cpu"], 1) - 1.25)
    )
    if target is None:
        return risk
    excess = pos(-row["mean"] - loss) + pos(-row["median"] - loss)
    return risk + 0.5 * excess + 0.065 * abs(row["ratio"] - target)


def admissible_default(stats_by_panel):
    return all(
        r["mean"] > 0
        and r["median"] >= 0
        and r["worst"] >= -0.01
        and r["recovery"] >= 0
        and r["undefined"] <= 0
        and r["cpu"] <= 1.25
        for r in stats_by_panel.values()
    )


def rank(stage):
    matches = defaultdict(list)
    for r, a in paired(read(stage), "s00"):
        matches[r["id"], r["panel"]].append((r, a))
    candidates = options(stage)
    assert set(matches) == {(k, p) for k in candidates for p in WEIGHTS}
    summaries = {k: {p: stats(matches[k, p]) for p in WEIGHTS} for k in candidates}
    scores = {m: {} for m in TARGETS}
    size = {}
    rows = []
    for k, panel in summaries.items():
        size[k] = sum(w * panel[p]["ratio"] for p, w in WEIGHTS.items())
        for m in TARGETS:
            scores[m][k] = sum(w * penalty(panel[p], m) for p, w in WEIGHTS.items())
        for p, summary in panel.items():
            rows.append(dict(id=k, panel=p, **summary, **{m: s[k] for m, s in scores.items()}))
    with (HERE / f"{stage}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    order = {m: sorted(candidates, key=lambda k: (s[k], len(candidates[k]), k)) for m, s in scores.items()}
    if stage == "development":
        ids = {"s00", *(k for ranking in order.values() for k in ranking[:4])}
        return "shortlist", {k: candidates[k] for k in sorted(ids)}
    default = next((k for k in order["default"] if k == "s00" or admissible_default(summaries[k])), "s00")
    smaller = [k for k in order["compact"] if size[k] < size[default]]
    compact = next(k for k in smaller if any(size[j] < size[k] for j in smaller))
    minimal = next(k for k in order["minimal"] if size[k] < size[compact])
    chosen = {"default": default, "compact": compact, "minimal": minimal}
    print(chosen)
    return "frozen", {m: candidates[k] for m, k in chosen.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["development", "validation"])
    args = parser.parse_args()
    name, params = rank(args.stage)
    path = HERE / f"{name}.json"
    encoded = json.dumps(params, indent=2, sort_keys=True) + "\n"
    if path.exists() and path.read_text() != encoded:
        raise ValueError(f"Existing {path.name} differs from replay. Keep the original freeze.")
    path.write_text(encoded)
    print(encoded)
