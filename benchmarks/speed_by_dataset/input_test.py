"""Fit time with input_test="equation", without exact_form: python input_test.py

0.10.0 and 0.11.0 in turn on the same core, each fit in a fresh process, three per release and dataset.
Checks that both print the same terms. Writes input_test.csv, CPU seconds of the fit. Needs
../release_comparison/venvs/<release>.
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATASETS, CORES = ("california_housing", "friedman1_3000", "friedman1_10000"), ("2", "6", "10")


def fit(name):
    import logging
    import time
    import warnings

    from sklearn.datasets import fetch_california_housing, make_friedman1
    from sklearn.model_selection import train_test_split

    import beamfeat

    warnings.simplefilter("ignore")
    logging.disable(logging.WARNING)
    if name == "california_housing":
        X, _, y, _ = train_test_split(*fetch_california_housing(return_X_y=True), test_size=0.3, random_state=0)
    else:
        X, y = make_friedman1(int(name.split("_")[1]), 10, noise=1.0, random_state=0)
    options = {"input_test": "equation", "random_state": 0}
    if beamfeat.__version__ != "0.10.0":
        options["exact_form"] = False
    start = time.process_time()
    model = beamfeat.BeamFeatRegressor(**options).fit(X, y)
    return {"dataset": name, "version": beamfeat.__version__, "rows": len(y),
            "cpu": round(time.process_time() - start, 3), "terms": model.feature_formulas_}


def run(name, core):
    rows = []
    environment = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    for repeat in range(3):
        for version in ("0.10.0", "0.11.0")[:: 1 if repeat % 2 else -1]:
            python = HERE.parent / "release_comparison/venvs" / version / "bin/python"
            done = subprocess.run(["taskset", "-c", core, python, __file__, name], capture_output=True, text=True, check=True, env=environment)
            rows.append({**json.loads(done.stdout.splitlines()[-1]), "repeat": repeat})
    return rows


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(json.dumps(fit(sys.argv[1])))
        sys.exit()
    import pandas as pd

    with ThreadPoolExecutor() as pool:
        frame = pd.DataFrame([row for rows in pool.map(run, DATASETS, CORES) for row in rows])
    frame["terms"] = frame["terms"].map("|".join)
    print("same terms:", bool((frame.groupby("dataset")["terms"].nunique() == 1).all()))
    frame.drop(columns="terms").sort_values(["dataset", "repeat", "version"]).to_csv(HERE / "input_test.csv", index=False)
    print(frame.groupby(["dataset", "version"])["cpu"].min().unstack())
