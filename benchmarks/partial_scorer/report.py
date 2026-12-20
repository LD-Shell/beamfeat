"""Tables of the partial scorer against the default, from the records in results/.

Also checks the default fits against the stored runs: the release
comparison's 0.10.0 records, ../rerun_0.9.0/results/highdim.json and the
untuned default of ../paper_versions/datasets.csv.

Usage: python -I report.py > results/report.txt
"""

import collections
import csv
import glob
import gzip
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
RESULTS = HERE / "results"
REAL = ["california_housing", "diabetes", "diamonds", "mpg", "penguins", "tips"]
ALIAS = {"three_way:a*b/c": "three_way", "kinetic:m*v^2/2": "kinetic", "sparse10:a*b": "sparse10"}


def records(name):
    with gzip.open(RESULTS / f"{name}.jsonl.gz", "rt") as handle:
        return [json.loads(line) for line in handle]


def finite(value):
    return isinstance(value, float) and not math.isnan(value)


def release():
    rec = {(r["study"], r["item"], r["config"]): r for r in records("release")}
    stored = {}
    for path in glob.glob(str(BENCH / "release_comparison" / "results" / "*_0.10.0_*.jsonl")):
        for line in open(path):
            r = json.loads(line)
            if r.get("config") == "default":
                stored[(r["study"], r["item"])] = r.get("formulas")
    same = sum(stored.get((s, i)) == r["formulas"] for (s, i, c), r in rec.items() if c == "default" and "formulas" in r)
    print(f"Release comparison: default fits equal to the stored 0.10.0 records: {same} of {len(stored)}\n")
    for study in ("designs", "stress", "feynman", "suite", "highdim", "junk"):
        items = sorted({k[1] for k in rec if k[0] == study})
        pairs = [(rec.get((study, i, "default")), rec.get((study, i, "partial"))) for i in items]
        pairs = [(d, p) for d, p in pairs if d and p and "formulas" in d and "formulas" in p]
        changed = sum(d["formulas"] != p["formulas"] for d, p in pairs)
        time_d = sum(d["seconds_memo"] for d, _ in pairs)
        time_p = sum(p["seconds_memo"] for _, p in pairs)
        print(f"== {study}: {len(pairs)} items, {changed} fits changed, time {time_p / time_d:.2f}x the default's")
        groups = collections.defaultdict(list)
        for d, p in pairs:
            name = d["item"].rsplit(":", 1)[0]
            if study == "designs":
                name = "null" if name.startswith("null") else "_".join(name.split("_")[:2])
            groups[name].append((d, p))
        measures = [k for k in pairs[0][0] if k not in ("version", "study", "item", "config", "formulas", "seconds_memo")]
        for name, group in sorted(groups.items()):
            cells = []
            for key in measures:
                dv = [float(d[key]) for d, _ in group if d.get(key) is not None and not (isinstance(d[key], float) and math.isnan(d[key]))]
                pv = [float(p[key]) for _, p in group if p.get(key) is not None and not (isinstance(p[key], float) and math.isnan(p[key]))]
                if dv and pv:
                    cells.append(f"{key} {np.mean(dv):.3f}->{np.mean(pv):.3f}")
            diffs = [p["score"] - d["score"] for d, p in group if finite(d.get("score")) and finite(p.get("score"))]
            better, worse = sum(x > 1e-9 for x in diffs), sum(x < -1e-9 for x in diffs)
            print(f"  {name:24s} n={len(group):3d} | " + " | ".join(cells) + f" | score better {better}, worse {worse}")
        if study == "designs":
            for config in ("default", "partial"):
                null = [r for (s, i, c), r in rec.items() if s == study and c == config and i.startswith("null")]
                print(f"  pure-noise fits with any term, {config}: {sum(r['printed'] > 0 for r in null)} of {len(null)}")
        print()
    return rec


def panels(release_records):
    rec = {(r["panel"], r["dataset"], r["split"], r["arm"]): r for r in records("panels")}
    for (study, item, config), r in release_records.items():
        name, split = item.rsplit(":", 1)
        if study == "suite" and name in REAL and "score" in r:
            rec[("real", name, int(split), config)] = {"r2": r["score"], "n_new": r["printed"],
                                                       "formulas": r["formulas"], "cpu": r["seconds_memo"]}
    stored = {(r["dataset"], r["split"]): r["r2"]
              for r in json.load(open(BENCH / "rerun_0.9.0" / "results" / "highdim.json")) if r["method"] == "beamfeat"}
    equal = sum(abs(rec[("wide", d, s, "default")]["r2"] - v) < 1e-12 for (d, s), v in stored.items())
    print(f"Wide panel: default R2 equal to rerun_0.9.0/results/highdim.json on {equal} of {len(stored)} splits")
    paper = {(r["track"], r["dataset"]): float(r["mean_r2"])
             for r in csv.DictReader(open(BENCH / "paper_versions" / "datasets.csv")) if r["method"] == "091_default"}
    for panel, track in (("comparison", "independent"), ("real", "real")):
        for name in sorted({k[1] for k in rec if k[0] == panel}):
            mean = np.mean([rec[(panel, name, s, "default")]["r2"] for s in range(5)])
            reference = paper[(track, ALIAS.get(name, name))]
            if abs(mean - reference) > 1e-4:
                print(f"{panel} {name}: default mean R2 {mean:.5f}, paper_versions untuned default {reference:.5f}")
    print("Other comparison and real datasets: default mean R2 within 1e-4 of paper_versions' untuned default\n")

    for panel in ("comparison", "real", "wide"):
        print(f"== {panel}")
        print(f"  {'dataset':20s} {'default':>8s} {'partial':>8s} {'diff':>8s}  better/worse by >0.005"
              f"  fits unchanged  terms  cpu seconds")
        means, total = collections.defaultdict(list), collections.Counter()
        for name in sorted({k[1] for k in rec if k[0] == panel}, key=str.lower):
            pairs = [(rec[(panel, name, s, "default")], rec[(panel, name, s, "partial")]) for s in range(5)]
            r2 = {arm: np.mean([pair[i]["r2"] for pair in pairs]) for i, arm in enumerate(("default", "partial"))}
            for arm, value in r2.items():
                means[arm].append(value)
            better = sum(p["r2"] - d["r2"] > 0.005 for d, p in pairs)
            worse = sum(d["r2"] - p["r2"] > 0.005 for d, p in pairs)
            same = sum(d["formulas"] == p["formulas"] for d, p in pairs)
            terms = [np.mean([pair[i]["n_new"] for pair in pairs]) for i in (0, 1)]
            cpu = [sum(pair[i]["cpu"] for pair in pairs) for i in (0, 1)]
            total.update(better=better, worse=worse, same=same, splits=5, cpu_d=cpu[0], cpu_p=cpu[1])
            note = ""
            if pairs[0][0].get("recovered") is not None:
                note = f"  recovered {sum(bool(d['recovered']) for d, _ in pairs)} -> {sum(bool(p['recovered']) for _, p in pairs)}"
            print(f"  {name:20s} {r2['default']:8.4f} {r2['partial']:8.4f} {r2['partial'] - r2['default']:+8.4f}"
                  f"  {better} / {worse}{'':16s}{same} of 5        {terms[0]:4.1f} -> {terms[1]:4.1f}"
                  f"  {cpu[0]:5.0f} -> {cpu[1]:5.0f}{note}")
        print(f"  mean of dataset means {np.mean(means['default']):.4f} -> {np.mean(means['partial']):.4f};"
              f" {total['better']} splits better, {total['worse']} worse by more than 0.005, of {total['splits']};"
              f" fits unchanged in {total['same']}; cpu {total['cpu_p'] / total['cpu_d']:.2f}x\n")


def friedman():
    rec = {(r["seed"], r["scorer"]): r for r in records("friedman")}
    print("== Friedman #1, 20 seeds")
    for scorer in ("default", "partial"):
        r2 = [rec[(s, scorer)]["r2"] for s in range(20)]
        terms = [rec[(s, scorer)]["terms"] for s in range(20)]
        print(f"  {scorer:8s} median R2 {np.median(r2):.3f}, mean {np.mean(r2):.3f}, median terms {np.median(terms):.0f}")
    diffs = np.array([rec[(s, "partial")]["r2"] - rec[(s, "default")]["r2"] for s in range(20)])
    print(f"  partial better on {(diffs > 1e-9).sum()} seeds, worse on {(diffs < -1e-9).sum()},"
          f" equal on {(np.abs(diffs) <= 1e-9).sum()}")


if __name__ == "__main__":
    panels(release())
    friedman()
