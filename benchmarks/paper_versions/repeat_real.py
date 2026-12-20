"""Repeat the shared-grid finalists from the six real regression datasets."""

from __future__ import annotations

import argparse
import csv
import json
from multiprocessing import get_context

from paper_choices import HERE, ROOT, VERSIONS
from paper_report import SUITE_REAL, read


def reference(version):
    data = read("suite")
    rows = {}
    for record in data["records"]:
        part = record["part"]
        key, rep = part["dataset"], part["seed"]
        if record["version"] != version or key.removeprefix("suite_") not in SUITE_REAL:
            continue
        index = record["choices"]["shared"]["index"]
        fit = next(r for r in record["test"] if r["index"] == index)
        rows[key, rep, -1, index] = part, fit
    assert len(rows) == 30
    return rows


def repeat(workers):
    import paper_fits as pf

    sweep = pf.sweep
    if (pf.ROOT / "suite.json").exists():
        raise FileExistsError("Set RUNS to a fresh directory for the timing repeat")
    (pf.ROOT / "test").mkdir(parents=True, exist_ok=True)
    pf.plan("suite")
    refs = reference(sweep.VERSION)
    plan = json.loads((pf.ROOT / "suite.json").read_bytes())
    assert plan["hashes"] == read("suite")["versions"][sweep.VERSION]["hashes"]
    for part, _ in refs.values():
        assert part in plan["partitions"]
    jobs = sorted(refs, key=lambda t: (-sweep.DATA[t[0]][0].size, t))
    with get_context("fork").Pool(workers, maxtasksperchild=1) as pool:
        for task, cpu in pool.imap_unordered(pf.fit, jobs):
            print(task, round(cpu, 3), flush=True)


def collect():
    rows = []
    for version in VERSIONS:
        for (key, seed, _, index), (_, fit) in reference(version).items():
            path = ROOT / version / "test" / f"{key}_{seed}_-1_{index}.json"
            rerun = json.loads(path.read_bytes())
            for metric in ("dataset", "seed", "index", "prediction", "nodes", "terms", "formula", "r2"):
                assert fit[metric] == rerun[metric]
            rows.append(
                dict(
                    dataset=key.removeprefix("suite_"),
                    seed=seed,
                    method=version + "_shared",
                    index=index,
                    prediction=fit["prediction"],
                    nodes=fit["nodes"],
                    original_cpu=fit["fit"],
                    repeat_cpu=rerun["fit"],
                )
            )
    with (HERE / "repeat.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    if args.collect:
        collect()
    else:
        repeat(args.workers)
