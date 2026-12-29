"""One timed fit, in the environment of one release: python -I fit.py FOLDER DATASET"""
import json
import logging
import sys
import time
import warnings

import numpy as np

from beamfeat import BeamFeatClassifier, BeamFeatRegressor

warnings.filterwarnings("ignore")
logging.getLogger("beamfeat").setLevel(logging.ERROR)
folder, name = sys.argv[1:3]
with open(f"{folder}/meta.json") as file:
    meta = json.load(file)[name]
data = np.load(f"{folder}/{name}.npz")
kind = BeamFeatClassifier if meta["problem"] == "classification" else BeamFeatRegressor
start = time.perf_counter()
model = kind(**meta["base"]).fit(data["X"], data["y"])
record = {"seconds": time.perf_counter() - start, "terms": len(model.features_)}
if meta["test"]:
    guess, truth = np.asarray(model.predict(data["Xp"]), float), data["yp"].astype(float)
    ok = np.isfinite(guess)
    record["r2"] = float(1 - np.sum((truth - guess)[ok] ** 2) / np.sum((truth[ok] - truth[ok].mean()) ** 2))
print(json.dumps(record))
