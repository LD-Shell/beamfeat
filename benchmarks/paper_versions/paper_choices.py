"""Replay training records and lock the rules for each study."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHARED_CODE = HERE.parent / "srbench_versions"
sys.path.insert(0, str(SHARED_CODE))
from selection import ROOT, RULES, SHARED, choices, cv_data, select  # noqa: E402

TRIG = (*SHARED, 10, 11)
EXTRA = {"trig": (TRIG, False), "trig_small": (TRIG, True)}
ALL = {**RULES, **EXTRA}
VERSIONS = ("090", "091")
STUDIES = ("suite", "independent", "wide", "feynman", "srbench")


def locked(path, data):
    if path.exists():
        if json.loads(path.read_bytes()) != data:
            raise ValueError(f"Different choices already saved in {path}")
    else:
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(data, allow_nan=False, sort_keys=True))
        temp.replace(path)


def verify(old, new):
    assert old["hashes"] == new["hashes"] and old["grid"] == new["grid"][:6]
    assert len(old["partitions"]) == 5 * len(old["hashes"])
    for a, b in zip(old["partitions"], new["partitions"], strict=True):
        folds = [dict(f, alias=f["alias"][:6]) for f in b["folds"]]
        assert a == dict(b, folds=folds)


def original():
    return json.loads(gzip.decompress((SHARED_CODE / "results.json.gz").read_bytes()))


def records(study):
    if study == "srbench":
        for rec in original()["records"]:
            yield rec["version"], rec["part"], rec["cv"]
        return
    plans = {v: json.loads((ROOT / v / f"{study}.json").read_bytes()) for v in VERSIONS}
    verify(*plans.values())
    for v, meta in plans.items():
        for part in meta["partitions"]:
            yield v, part, list(cv_data(ROOT / v, part).values())


def choose(part, rows):
    cv = {(f["fold"], f["index"]): f for f in rows}
    expected = {(i, j) for i, f in enumerate(part["folds"]) for j in set(f["alias"])}
    assert len(cv) == len(rows) and set(cv) == expected
    assert all((f["dataset"], f["seed"]) == (part["dataset"], part["seed"]) for f in rows)
    return choices(part, cv, rules=ALL)


def classifier_choices(folds, version):
    supported = TRIG if version == "091" else SHARED
    cv = [{i: row["fits"][str(row["aliases"][i])] for i in supported} for row in folds]
    results = {}
    for rule in ("shared", "shared_small", "trig", "trig_small"):
        indices, small = ALL[rule]
        if not set(indices) <= set(supported):
            continue
        index, score = select(cv, indices, small, metric="accuracy")
        used = [row["fits"][str(j)] for row in folds for j in sorted({row["aliases"][i] for i in indices})]
        results[rule] = dict(
            index=index,
            cv_accuracy=score,
            fits=len(used),
            tune=sum(r["fit"] + r["score"] + (r["export"] if small else 0) for r in used),
        )
    return results


def freeze(study):
    results = {v: {} for v in VERSIONS}
    for v, part, folds in records(study):
        by_name = results[v].setdefault(part["dataset"], {})
        by_name[str(part["seed"])] = choose(part, folds)
    assert results["090"].keys() == results["091"].keys()
    assert all(len(reps) == 5 for groups in results.values() for reps in groups.values())
    locked(ROOT / f"choices_{study}.json", results)
    print(study, len(results["091"]), "datasets locked")


def complete_srbench(workers):
    import sweep

    assert sweep.VERSION == "091"
    sweep.plan()
    new = json.loads((sweep.ROOT / "plan.json").read_bytes())
    previous = original()
    assert previous["versions"]["091"] == {k: new[k] for k in ("version", "hashes", "grid")}
    old = [r for r in previous["records"] if r["version"] == "091"]
    assert [r["part"] for r in old] == new["partitions"]
    frozen = json.loads((ROOT / "choices_srbench.json").read_bytes())["091"]
    tasks = []
    for r in old:
        key, seed = r["part"]["dataset"], r["part"]["seed"]
        picks = frozen[key][str(seed)]
        assert all(picks[k] == c for k, c in r["choices"].items())
        missing = {c["index"] for c in picks.values()} - {f["index"] for f in r["test"]}
        tasks.extend((key, seed, -1, i) for i in sorted(missing))
    (sweep.ROOT / "test").mkdir(exist_ok=True)
    sweep.run(tasks, workers, per_child=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", nargs="+", choices=STUDIES)
    parser.add_argument("--srbench-workers", type=int)
    args = parser.parse_args()
    for panel in args.study:
        freeze(panel)
    if args.srbench_workers:
        complete_srbench(args.srbench_workers)
