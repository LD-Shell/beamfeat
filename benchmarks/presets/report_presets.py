"""Recreate paired tables from saved runs. This module never chooses a setting."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from itertools import combinations

import numpy as np
from evaluate import HERE, read
from select_presets import TARGETS, paired


def save(name, rows):
    rows = list(rows)
    with (HERE / f"{name}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def field(rows, name):
    return np.asarray([r[name] for r in rows])


def bounds(draws):
    return np.quantile(draws, [0.025, 0.975])


def bootstrap(rows, draws=2000):
    """Resample intact pools within laws, or whole real datasets.

    All units have equal numbers of splits within each reported group.
    A single real dataset has no independent replicates for an interval.
    """
    parts = defaultdict(lambda: defaultdict(list))
    for i, r in enumerate(rows):
        label = r["family"] if r.get("panel") == "synthetic" else "all"
        parts[label][r["pool"]].append(i)
    if sum(map(len, parts.values())) < 2:
        return None
    rng = np.random.default_rng(587213)
    blocks = []
    for units in parts.values():
        matrix = np.array(list(units.values()))
        chosen = rng.integers(len(matrix), size=(draws, len(matrix)))
        blocks.append(matrix[chosen].reshape(draws, -1))
    return np.column_stack(blocks)


def contrast(matches):
    left, right = zip(*matches)
    delta = field(left, "r2") - field(right, "r2")
    nodes, base = field(left, "nodes"), field(right, "nodes")
    ids = bootstrap(left)

    if ids is None:
        mean = median = size = (None, None)
    else:
        mean = bounds(delta[ids].mean(axis=1))
        median = bounds(np.median(delta[ids], axis=1))
        size = bounds(nodes[ids].sum(axis=1) / base[ids].sum(axis=1))
    worst = left[np.argmin(delta)]
    families = field(left, "family")
    scenario = min(np.mean(delta[families == name]) for name in set(families))
    return dict(
        splits=len(delta),
        pools=len(set(field(left, "pool"))),
        r2=field(left, "r2").mean(),
        mean_delta=delta.mean(),
        low=mean[0],
        high=mean[1],
        median_delta=np.median(delta),
        median_low=median[0],
        median_high=median[1],
        worst_group=scenario,
        worst=delta.min(),
        worst_family=worst["family"],
        worst_pool=worst["pool"],
        worst_split=worst["split"],
        best=delta.max(),
        losses005=int((delta < -0.005).sum()),
        losses05=int((delta < -0.05).sum()),
        gains005=int((delta > 0.005).sum()),
        identical=int((field(left, "prediction") == field(right, "prediction")).sum()),
        same_screen=int((field(left, "screen") == field(right, "screen")).sum()),
        rmse=field(left, "rmse").mean(),
        nodes=np.median(nodes),
        mean_nodes=nodes.mean(),
        ratio=nodes.sum() / base.sum(),
        ratio_low=size[0],
        ratio_high=size[1],
        terms=np.median(field(left, "terms")),
        undefined=field(left, "undefined").sum(),
        undefined_rate=field(left, "undefined").sum() / field(left, "test").sum(),
        cpu=np.median(field(left, "cpu")),
        cpu_ratio=np.median(field(left, "cpu") / field(right, "cpu")),
        seconds=np.median(field(left, "seconds")),
    )


def primary(matches):
    left, right = zip(*matches)
    truth = left[0]["structure"] is not None

    def count(key):
        return sum(bool(r.get(key)) for r in left) if truth else None

    change = None
    low = high = None
    if truth:
        d = field(left, "structure").astype(int) - field(right, "structure").astype(int)
        change = d.mean()
        index = bootstrap(left)
        if index is not None:
            low, high = bounds(d[index].mean(axis=1))
    return dict(
        **contrast(matches),
        mae=field(left, "mae").mean(),
        nrmse=field(left, "nrmse").mean(),
        median_rmse=np.median(field(left, "rmse")),
        factored=np.median(field(left, "simplified")),
        structure=count("structure"),
        literal=count("literal"),
        recovery_change=change,
        recovery_low=low,
        recovery_high=high,
        audited=sum(r.get("basis") is not None for r in left) if truth else None,
        basis=count("basis"),
        identity=count("identity"),
        known_fdp=field(left, "fdp").mean() if truth else None,
        extra=field(left, "extra").mean() if truth else None,
        any_rejection=(field(left, "rejected") > 0).mean(),
        mib=np.median(field(left, "peak_mib")),
        mib_ratio=np.median(field(left, "peak_mib") / field(right, "peak_mib")),
    )


def groups(rows):
    index = defaultdict(list)
    for r, b in paired(rows, "baseline"):
        panel, name = r["panel"], r["id"]
        index[panel, "all", "all", name].append((r, b))
        index[panel, "family", r["family"], name].append((r, b))
        if panel == "synthetic":
            for key in ("n", "p", "noise", "strength", "disturbance"):
                index[panel, key, r[key], name].append((r, b))
            if r["p"] > 6:
                index[panel, "proxies", r["proxies"], name].append((r, b))
            index[panel, "family_n", f"{r['family']}_{r['n']}", name].append((r, b))
    for (panel, group, level, name), matches in index.items():
        yield dict(panel=panel, group=group, level=level, preset=name, **primary(matches))


def splits(rows):
    for r, b in paired(rows, "baseline"):
        yield dict(
            preset=r["id"],
            pool=r["pool"],
            panel=r["panel"],
            family=r["family"],
            n=r["n"],
            p=r["p"],
            split=r["split"],
            seed=r["seed"],
            r2=r["r2"],
            delta=r["r2"] - b["r2"],
            baseline=b["r2"],
            nodes=r["nodes"],
            base_nodes=b["nodes"],
            terms=r["terms"],
            identical=r["prediction"] == b["prediction"],
            same_screen=r["screen"] == b["screen"],
            structure=r["structure"],
            basis=r["basis"],
            identity=r["identity"],
            undefined=r["undefined"],
        )


def wilson(p, n):
    z = 1.95996398454
    middle = p + z**2 / (2 * n)
    width = z * math.sqrt((p * (1 - p) + z**2 / (4 * n)) / n)
    return [(middle + x) / (1 + z**2 / n) for x in (-width, width)]


def decision(report, controls):
    base = {r["panel"]: r for r in report if r["group"] == "all" and r["preset"] == "baseline"}
    null = {r["preset"]: r for r in controls if r["level"] == "null"}
    for r in report:
        name = r["preset"]
        if r["group"] != "all" or name == "baseline":
            continue
        ref = base[r["panel"]]
        _, limit, worst = TARGETS[name]
        minimum = {"default": 0, "compact": 0.3, "minimal": 0.5}[name]
        check = null[name]
        lo, hi = wilson(check["any_rejection"], check["pools"])
        gates = dict(
            size=r["ratio"] <= 1 - minimum,
            median=r["median_delta"] >= -limit,
            mean=r["mean_delta"] >= -limit,
            individual=r["worst_group"] >= -worst,
            undefined=r["undefined"] <= ref["undefined"],
            recovery=r["recovery_change"] is None or r["recovery_change"] >= -0.01,
            calibration=lo <= 0.10,
            cpu=r["cpu_ratio"] <= 1.25,
            memory=r["mib_ratio"] <= 1.25,
        )
        yield dict(
            panel=r["panel"],
            preset=name,
            **gates,
            null_rate=check["any_rejection"],
            null_low=lo,
            null_high=hi,
            all_met=all(gates.values()),
        )


def stability(rows, additional):
    sets = defaultdict(list)
    for r in additional:
        sets[r["id"], r["pool"]].append(r)
    for r in rows:
        key = (r["id"], r["pool"])
        if key in sets and r["split"] == 0:
            sets[key].append(r)
    assert len(sets) == 48 * 4
    for (name, pool), values in sorted(sets.items()):
        assert len(values) == len(set(field(values, "seed"))) == 3 and all(r["split"] == 0 for r in values)
        overlap = []
        for a, b in combinations((set(r["features"]) for r in values), 2):
            overlap.append(len(a & b) / len(a | b) if a | b else 1.0)
        yield dict(
            preset=name,
            pool=pool,
            r2_sd=field(values, "r2").std(ddof=1),
            node_sd=field(values, "nodes").std(ddof=1),
            jaccard=np.mean(overlap),
        )


def history():
    groups = defaultdict(list)
    for r, b in paired(read("panel") + read("release"), "default"):
        for level in ("all", r["family"]):
            groups[r["study"], level, r["id"]].append((r, b))
    for (group, level, name), matches in groups.items():
        exact = [r["exact"] for r, b in matches if r["exact"] is not None]
        yield dict(
            study=group,
            dataset=level,
            preset=name,
            **contrast(matches),
            tested=len(exact),
            exact=sum(exact) if exact else None,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["final", "history"])
    if parser.parse_args().stage == "final":
        rows = read("final")
        assert len(rows) == 4 * (576 + 40)
        report = list(groups(rows))
        control = [r for r in groups(read("control")) if r["group"] == "family"]
        save("groups", report)
        save("controls", control)
        save("decision", decision(report, control))
        save("splits", splits(rows))
        save("stability", stability(rows, read("repeat")))
    else:
        save("history", history())
