"""categorical_columns against the default (codes as numbers), on real and simulated data.

Real: the PMLB datasets with at least one feature PMLB's metadata types as categorical; regression
with at most 41,000 rows, classification with 100 to 5,000 rows, at most 40 features and 6 classes.
Columns missing in more than a tenth of the rows, then rows with a missing value, are dropped; each is then split 75/25 by 10 seeds; categorical_columns names exactly the features the metadata types
as categorical (a column with more than 100 values on the training rows is left as a number).
Scored: held-out R^2 (regression) or accuracy (classification), terms printed, fit time.

Simulated (regression unless named): inputs g1 (5 levels), g2 (3), g3 (8) and x1, x2, x3 ~ N(0, 1).
  null_n500, null_n2000, null_clf: the target is noise; any printed term is a false discovery.
  law_snr1, law_snr3: y = 3*[g1 = 2]*x1 + 2*[g1 = 4] + noise at that signal-to-noise variance
  ratio, n = 1,000; a term using g2, g3, x2 or x3 is a false input.

    python run.py            # records in results.jsonl; reruns skip records already there
"""
import json
import os
import sys
import time
import urllib.request
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "results.jsonl"
CACHE = HERE / "pmlb_cache"
META = HERE / "pmlb_meta"
SEEDS = list(range(10))
# "categorical_keep" is categorical_columns as built: indicators beside the column. A first
# version put them in place of the column; its records are kept as "categorical" in results.jsonl
# (run from commit 113f979 of feature/categorical-columns) and it is not rerun.
CONFIGS = ("default", "categorical_keep")
# Run on the simulated laws only: does input_test remove the false inputs?
LAW_ONLY = ("categorical_keep_input_test",)
LIMIT = 100

REGRESSION = [
    "485_analcatdata_vehicle", "first_principles_rydberg", "706_sleuth_case1202", "523_analcatdata_neavote",
    "210_cloud", "663_rabe_266", "auto_insurance_losses", "229_pwLinear", "auto_insurance_price",
    "519_vinnie", "556_analcatdata_apnea2", "557_analcatdata_apnea1", "1027_ESL", "1028_SWD", "1029_LEV",
    "solar_flare", "201_pol", "1193_BNG_lowbwt", "215_2dplanes", "344_mv",
]
SYNTHETIC = {"null_n500": 100, "null_n2000": 100, "null_clf": 100, "law_snr1": 50, "law_snr3": 50}


def classification_names():
    import csv

    rows = csv.DictReader(open(META / "all_summary_stats.tsv"), delimiter="\t")
    return sorted(
        r["dataset"] for r in rows
        if r["task"] == "classification" and not r["dataset"].startswith("_")
        and int(float(r["n_categorical_features"])) > 0 and 100 <= int(r["n_instances"]) <= 5000
        and int(r["n_features"]) <= 40 and float(r["n_classes"]) <= 6
    )


def categorical_features(name):
    path = META / f"{name}.yaml"
    if not path.exists():
        url = f"https://github.com/EpistasisLab/pmlb/raw/master/datasets/{name}/metadata.yaml"
        path.write_bytes(urllib.request.urlopen(url, timeout=60).read())
    import yaml

    meta = yaml.safe_load(path.read_text())
    return [f["name"] for f in meta.get("features") or [] if f.get("type") == "categorical"]


def simulate(design, seed):
    rng = np.random.default_rng([seed, sum(map(ord, design))])
    n = 2000 if design == "null_n2000" else 500 if design == "null_n500" else 1000
    X = {"g1": rng.integers(0, 5, n), "g2": rng.integers(0, 3, n), "g3": rng.integers(0, 8, n),
         "x1": rng.normal(size=n), "x2": rng.normal(size=n), "x3": rng.normal(size=n)}
    if design == "null_clf":
        y = rng.integers(0, 2, n)
    elif design.startswith("null"):
        y = rng.normal(size=n)
    else:
        signal = 3 * (X["g1"] == 2) * X["x1"] + 2 * (X["g1"] == 4)
        snr = float(design.removeprefix("law_snr"))
        y = signal + rng.normal(scale=np.sqrt(np.var(signal) / snr), size=n)
    import pandas as pd

    return pd.DataFrame(X), y, ["g1", "g2", "g3"], "classification" if design == "null_clf" else "regression"


def load(item):
    """The dataset as PMLB's repository has it, downloaded once into pmlb_cache/."""
    kind, name = item
    if kind == "synthetic":
        return None
    path = CACHE / f"{name}.tsv.gz"
    if not path.exists():
        url = f"https://github.com/EpistasisLab/pmlb/raw/master/datasets/{name}/{name}.tsv.gz"
        path.write_bytes(urllib.request.urlopen(url, timeout=120).read())
    import pandas as pd

    return pd.read_csv(path, sep="\t")


def run(task):
    try:
        return _run(task)
    except Exception as error:
        kind, name, seed, config = task
        return {"kind": kind, "name": name, "seed": seed, "config": config, "error": repr(error)[:300]}


def _run(task):
    kind, name, seed, config = task
    warnings.simplefilter("ignore")
    from sklearn.model_selection import train_test_split

    from beamfeat import BeamFeatClassifier, BeamFeatRegressor

    if kind == "synthetic":
        X, y, categorical, problem = simulate(name, seed)
        split = None
    else:
        frame = load((kind, name))
        # beamfeat takes no missing values: the rows with one are dropped, not imputed, since a
        # median put into a code column would be a category of its own.
        # A column missing in more than a tenth of the rows is dropped first, so few rows go.
        missing = frame.drop(columns="target").isna().mean()
        frame = frame.drop(columns=missing[missing > 0.1].index).dropna()
        X, y = frame.drop(columns="target"), frame["target"].to_numpy()
        categorical = [c for c in categorical_features(name) if c in X.columns]
        problem = kind
        split = train_test_split(X, y, train_size=0.75, test_size=0.25, random_state=seed,
                                 stratify=y if problem == "classification" else None)
    if split is None:
        Xt, yt = X, y
    else:
        Xt, Xs, yt, ys = split
    declared = [c for c in categorical if Xt[c].nunique() <= LIMIT]
    kwargs = {"random_state": seed}
    if config.startswith("categorical"):
        kwargs["categorical_columns"] = declared
    if config.endswith("input_test"):
        kwargs["input_test"] = True
    Model = BeamFeatRegressor if problem == "regression" else BeamFeatClassifier
    record = {"kind": kind, "name": name, "seed": seed, "config": config, "n_categorical": len(declared)}
    start = time.time()
    try:
        model = Model(**kwargs).fit(Xt, yt)
    except Exception as error:
        return record | {"error": repr(error)[:300], "seconds": time.time() - start}
    record["seconds"] = time.time() - start
    features = list(model.features_) if model.model_ is not None else []
    record["terms"] = len(features)
    record["columns"] = sorted(set().union(*(f.columns() for f in features))) if features else []
    record["formulas"] = list(model.feature_formulas_)[:20]
    if kind == "synthetic":
        if name.startswith("law"):
            false = {"g2", "g3", "x2", "x3"}
            record["false_input"] = bool(false & set(record["columns"]))
            record["law_inputs"] = {"g1", "x1"} <= set(record["columns"])
            Xn, yn, _, _ = simulate(name, seed + 10_000)
            p = model.predict(Xn)
            p = np.where(np.isfinite(p), p, np.mean(yt))
            record["r2"] = float(1 - np.mean((p - yn) ** 2) / np.var(yn))
        return record
    if problem == "regression":
        p = model.predict(Xs)
        p = np.where(np.isfinite(p), p, np.mean(yt))
        record["r2"] = float(1 - np.mean((p - ys) ** 2) / np.var(ys))
    else:
        record["accuracy"] = float(np.mean(model.predict(Xs) == ys))
    return record


if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    CACHE.mkdir(exist_ok=True)
    processes = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    done = set()
    if OUT.exists():
        for line in OUT.read_text().splitlines():
            r = json.loads(line)
            done.add((r["kind"], r["name"], r["seed"], r["config"]))
    items = [("regression", n) for n in REGRESSION] + [("classification", n) for n in classification_names()]
    for kind, name in items:  # fetch data and metadata once, before the workers
        load((kind, name))
        categorical_features(name)
    tasks = [(k, n, s, c) for k, n in items for s in SEEDS for c in CONFIGS]
    tasks += [("synthetic", d, s, c) for d, count in SYNTHETIC.items() for s in range(count) for c in CONFIGS]
    tasks += [("synthetic", d, s, c) for d, count in SYNTHETIC.items() if d.startswith("law")
              for s in range(count) for c in LAW_ONLY]
    tasks = [t for t in tasks if t not in done]
    # The largest first, so they do not finish last.
    tasks.sort(key=lambda t: t[1] not in ("1193_BNG_lowbwt", "215_2dplanes", "344_mv", "201_pol"))
    print(len(tasks), "fits", flush=True)
    with Pool(processes) as pool, OUT.open("a") as out:
        for record in pool.imap_unordered(run, tasks):
            out.write(json.dumps(record) + "\n")
            out.flush()
    print("ALLDONE", flush=True)
