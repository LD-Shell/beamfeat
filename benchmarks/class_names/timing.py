"""Fit time of two releases in turn on the same cores: python timing.py 0.10.0=SRC 0.11.0=SRC

SRC is the folder that holds a release's `beamfeat` package. The 37 tables not looked at before, first
split and first naming, each fitted three times by both. Writes results/times.csv, CPU seconds of a fit.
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
CHILD = f"import sys, json; sys.path.insert(0, {str(HERE)!r}); import run\nfor line in sys.stdin: print(json.dumps(run.fit(json.loads(line))['cpu']), flush=True)"

if __name__ == "__main__":
    import pandas as pd

    parser = argparse.ArgumentParser()
    parser.add_argument("releases", nargs=2)
    parser.add_argument("--cores", default="0,4,8")
    args = parser.parse_args()
    sources = dict(r.split("=") for r in args.releases)
    tables = [line.split()[0] for line in (HERE / "tables.txt").read_text().splitlines() if line.split()[1:] == ["new"]]
    todo, rows = queue.Queue(), []
    for i, task in enumerate((name, repeat) for name in tables for repeat in range(3)):
        todo.put((i, task))

    def core(number):
        children = {v: subprocess.Popen(["taskset", "-c", number, sys.executable, "-W", "ignore", "-c", CHILD], text=True,
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, env={**os.environ, "PYTHONPATH": src})
                    for v, src in sources.items()}
        while True:
            try:
                i, (name, repeat) = todo.get_nowait()
            except queue.Empty:
                break
            for version in list(children)[:: 1 if i % 2 else -1]:
                children[version].stdin.write(json.dumps([name, 0, 0]) + "\n")
                children[version].stdin.flush()
                rows.append({"table": name, "repeat": repeat, "version": version, "cpu": round(json.loads(children[version].stdout.readline()), 4)})
        for child in children.values():
            child.stdin.close()
            child.wait()

    with ThreadPoolExecutor() as pool:
        list(pool.map(core, args.cores.split(",")))
    frame = pd.DataFrame(rows).sort_values(["table", "repeat", "version"])
    frame.to_csv(HERE / "results/times.csv", index=False)
    fastest = frame.groupby(["table", "version"])["cpu"].min().unstack()[list(sources)]
    print(fastest.assign(ratio=fastest.iloc[:, 1] / fastest.iloc[:, 0]).describe().round(3))
