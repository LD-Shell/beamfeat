"""Time every release on every dataset: python run.py FOLDER --repeats 6 --cores 2,4,6

--releases 0.10.0,0.11.0 --out pair.csv.gz times those two only.

Each fit is a fresh process on one core, in ../release_comparison/venvs/<release>. The releases take
turns on a dataset, and the turn starts one release later each time.
"""
import argparse
import json
import queue
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RELEASES = ["0.4.2", "0.5.0", "0.6.1", "0.7.0", "0.8.3", "0.9.0", "0.10.0", "0.11.0"]
TOO_LARGE = ("blogfeedback", "ct_slices", "ujiindoorloc")  # 0.4.2 needs over 7 GB

parser = argparse.ArgumentParser()
parser.add_argument("folder")
parser.add_argument("--repeats", type=int, default=6)
parser.add_argument("--cores", default="2,4,6")
parser.add_argument("--releases", default=",".join(RELEASES))
parser.add_argument("--out", default="results.csv.gz")
args = parser.parse_args()
RELEASES = args.releases.split(",")
meta = json.loads((Path(args.folder) / "meta.json").read_text())
free = queue.Queue()
for core in args.cores.split(","):
    free.put(core)
records = []


def dataset(name):
    core = free.get()
    releases = RELEASES[-2:] if name.startswith("grid") else [r for r in RELEASES if r != "0.4.2" or not any(t in name for t in TOO_LARGE)]
    try:
        for repeat in range(args.repeats):
            turn = repeat % len(releases)
            for release in releases[turn:] + releases[:turn]:
                done = subprocess.run(
                    ["taskset", "-c", core, str(HERE.parent / "release_comparison/venvs" / release / "bin/python"), "-I",
                     str(HERE / "fit.py"), args.folder, name],
                    capture_output=True, text=True, check=True,
                    env={"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "PATH": "/usr/bin:/bin"})
                records.append({"dataset": name, "rows": meta[name]["rows"], "inputs": meta[name]["cols"], "release": release,
                                "repeat": repeat, **json.loads(done.stdout.splitlines()[-1])})
    finally:
        free.put(core)


with ThreadPoolExecutor(free.qsize()) as pool:
    list(pool.map(dataset, sorted(meta, key=lambda n: -meta[n]["rows"] * meta[n]["cols"])))
pd.DataFrame(records).sort_values(["dataset", "release", "repeat"]).to_csv(HERE / args.out, index=False)
