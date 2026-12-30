"""Fit time of the releases, taking turns on the same cores: python timing.py 0.9.0=SRC 0.10.0=SRC 0.11.0=SRC

SRC is the folder that holds a release's `beamfeat` package. Every fourth ground-truth law at noise 0
and 0.1, at the default settings and at max_depth=3, and the 122 black-box datasets, one split each.
Writes times.csv, CPU seconds of the fit alone. Data folders as in run.py.
"""
import argparse
import json
import os
import queue
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHILD = f"import sys, json; sys.path.insert(0, {str(HERE)!r}); import run\nfor line in sys.stdin: print(json.dumps(run.job(json.loads(line))), flush=True)"

if __name__ == "__main__":
    import pandas as pd
    import run

    parser = argparse.ArgumentParser()
    parser.add_argument("releases", nargs="+")
    parser.add_argument("--cores", default="0,8,10")
    args = parser.parse_args()
    sources = dict(r.split("=") for r in args.releases)
    laws = sorted(run.TRUE)[::4]
    tasks = [("gt", d, 860, z, k) for d in laws for z in (0.0, 0.1) for k in ("default", "d3")]
    tasks += [("bb", d, 860, 0.0, "default") for d in run.names("bb")]
    todo, rows = queue.Queue(), []
    for i, task in enumerate(tasks):
        todo.put((i, task))

    def core(number):
        children = {v: subprocess.Popen(["taskset", "-c", number, sys.executable, "-W", "ignore", "-c", CHILD], text=True,
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, env={**os.environ, "PYTHONPATH": src})
                    for v, src in sources.items()}
        order = list(children)
        while True:
            try:
                i, task = todo.get_nowait()
            except queue.Empty:
                break
            for version in order[i % len(order):] + order[:i % len(order)]:
                child = children[version]
                child.stdin.write(json.dumps(task) + "\n")
                child.stdin.flush()
                record = json.loads(child.stdout.readline())
                assert record["version"].startswith(version), record["version"]
                rows.append({**{k: record[k] for k in run.KEY}, "version": version, "seconds": round(record["fit_cpu"], 4)})
            print(len(rows), "of", len(tasks) * len(order), flush=True)
        for child in children.values():
            child.stdin.close()
            child.wait()

    with ThreadPoolExecutor() as pool:
        list(pool.map(core, args.cores.split(",")))
    pd.DataFrame(rows).sort_values([*run.KEY, "version"]).to_csv(HERE / "times.csv", index=False)
