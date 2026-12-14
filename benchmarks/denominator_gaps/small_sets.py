"""Part 2 of README.md: the default fit on 25 small PMLB datasets, 5 splits each.

The 13 first-principles datasets (first_principles_*) and 12 black-box datasets named in
results/small_<rule>.jsonl, each as <name>/<name>.tsv.gz from PMLB's repository (DATA=<folder>).
Each split is scikit-learn's 75/25 train_test_split with random_state = seed, and beamfeat's
random_state is the same seed; a test row where the equation is undefined is predicted as the
training-target mean. One JSON line per fit, for the beamfeat installed in <venv>.

    OPENBLAS_NUM_THREADS=1 DATA=<folder> <venv>/bin/python -I small_sets.py > results/small_<rule>.jsonl
"""
import json
import os
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

SEEDS = [23654, 15795, 860, 5390, 16850]
NAMES = [
    "1028_SWD", "1089_USCrime", "1193_BNG_lowbwt", "1199_BNG_echoMonths", "192_vineyard", "210_cloud",
    "522_pm10", "557_analcatdata_apnea1", "579_fri_c0_250_5", "606_fri_c2_1000_10", "650_fri_c0_500_50",
    "678_visualizing_environmental", "first_principles_absorption", "first_principles_bode",
    "first_principles_hubble", "first_principles_ideal_gas", "first_principles_kepler",
    "first_principles_leavitt", "first_principles_newton", "first_principles_planck",
    "first_principles_rydberg", "first_principles_schechter", "first_principles_supernovae_zg",
    "first_principles_supernovae_zr", "first_principles_tully_fisher",
]


def fit(task):
    name, seed = task
    warnings.simplefilter("ignore")
    import pandas as pd
    from sklearn.model_selection import train_test_split

    from beamfeat import BeamFeatRegressor

    frame = pd.read_csv(Path(os.environ["DATA"]) / name / f"{name}.tsv.gz", sep="\t")
    X, y = frame.drop(columns="target").to_numpy(float), frame["target"].to_numpy(float)
    Xt, Xs, yt, ys = train_test_split(X, y, train_size=0.75, test_size=0.25, random_state=seed)
    model = BeamFeatRegressor(random_state=seed).fit(Xt, yt)
    p = model.predict(Xs)
    p = np.where(np.isfinite(p), p, np.mean(yt))
    return {"dataset": name, "random_state": seed, "r2_test": float(1 - np.mean((p - ys) ** 2) / np.var(ys)),
            "formulas": list(model.feature_formulas_)}


if __name__ == "__main__":
    with Pool(int(os.environ.get("PROCESSES", 8))) as pool:
        for record in pool.imap(fit, [(n, s) for n in NAMES for s in SEEDS]):
            print(json.dumps(record), flush=True)
