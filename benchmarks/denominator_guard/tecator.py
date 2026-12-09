"""tecator under the three denominator rules of guard.py: the case 0.7.0's guard was added for.

beamfeat at its defaults, on the raw channels and on second-derivative spectra (window 15), on
the two protocols of ../tecator_chemometrics/run.py: the documented split, five seeds, with the
extrapolation sets E1 (more fat than any training sample) and E2; and the five random 75/25
splits. The split definitions, savgol, derivative and outside are that script's, unchanged; size
keeps only its beamfeat branch. Writes results/tecator.jsonl.

    python tecator.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import guard  # noqa: E402

import beamfeat  # noqa: E402
from beamfeat import BeamFeatRegressor  # noqa: E402

DATA = HERE.parent / "additional_experiments" / "data" / "tecator.csv"
warnings.filterwarnings("ignore")


def savgol(spectra, window_length=15, deriv=2):
    return savgol_filter(spectra, window_length, 2, deriv=deriv, axis=1)


def derivative(**kw):
    return FunctionTransformer(savgol, kw_args=kw)


def size(model):
    est = model[-1] if hasattr(model, "steps") else model
    return len(est.features_), list(est.feature_formulas_)


DOCUMENTED = {"train": slice(0, 172), "T": slice(172, 215), "E1": slice(215, 223), "E2": slice(223, 240)}
METHODS = {
    "beamfeat": lambda seed: BeamFeatRegressor(random_state=seed),
    "beamfeat, derivative": lambda seed: make_pipeline(derivative(), BeamFeatRegressor(random_state=seed)),
}


def outside(model, X_train, X_new):
    """The largest distance of a term's values on X_new beyond its range on X_train, in widths of that range."""
    est = model[-1] if hasattr(model, "steps") else model
    if hasattr(model, "steps"):
        X_train, X_new = model[:-1].transform(X_train), model[:-1].transform(X_new)
    if not est.features_:
        return 0.0
    train, new = est._apply(X_train), est._apply(X_new)
    low, high = train.min(axis=0), train.max(axis=0)
    width = np.where(high > low, high - low, 1.0)
    return float(np.max(np.maximum(new - high, low - new) / width))


def main():
    table = pd.read_csv(DATA)
    channels = [c for c in table.columns if c.startswith("_") or c.startswith("absorbance")]
    X, y = table[channels].to_numpy(float), table["fat"].to_numpy(float)
    parts = {name: (X[rows], y[rows]) for name, rows in DOCUMENTED.items()}
    X_train, y_train = parts["train"]
    with (HERE / "results" / "tecator.jsonl").open("w") as out:
        for arm in guard.ARMS:
            for name, make in METHODS.items():
                for seed in range(5):
                    with guard.arm(arm):
                        model = make(seed).fit(X_train, y_train)
                    record = {"protocol": "documented", "arm": arm, "method": name, "seed": seed,
                              "beamfeat": beamfeat.__version__}
                    for part in ("T", "E1", "E2"):
                        X_part, y_part = parts[part]
                        prediction = np.ravel(model.predict(X_part))
                        record[f"rmse_{part}"] = float(mean_squared_error(y_part, prediction) ** 0.5)
                        record[f"range_{part}"] = [float(prediction.min()), float(prediction.max())]
                        record[f"outside_{part}"] = outside(model, X_train, X_part)
                    record["r2_T"] = float(r2_score(parts["T"][1], np.ravel(model.predict(parts["T"][0]))))
                    record["size"], record["formulas"] = size(model)
                    out.write(json.dumps(record) + "\n")
                    out.flush()
                    print(arm, name, seed, f"T {record['rmse_T']:.3f}", f"E1 {record['rmse_E1']:.3f}",
                          f"E2 {record['rmse_E2']:.3f}", flush=True)
                for split in range(5):
                    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.25, random_state=split)
                    with guard.arm(arm):
                        model = make(0).fit(Xa, ya)
                    prediction = np.ravel(model.predict(Xb))
                    n, formulas = size(model)
                    record = {"protocol": "random", "arm": arm, "method": name, "split": split,
                              "r2": float(r2_score(yb, prediction)),
                              "rmse": float(mean_squared_error(yb, prediction) ** 0.5),
                              "size": n, "formulas": formulas, "beamfeat": beamfeat.__version__}
                    out.write(json.dumps(record) + "\n")
                    out.flush()
                    print(arm, name, "split", split, f"R2 {record['r2']:.4f}", flush=True)


if __name__ == "__main__":
    main()
