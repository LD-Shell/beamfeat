"""Does a classifier's fit depend on what the classes are called, and how accurate is it?

    python run.py --out before    # with the release to compare against installed
    python run.py --out after

Each table is split 70/30, stratified, once per seed, and each split fitted once per naming of the
classes. Tables are PMLB's, <name>.tsv.gz in $PMLB_CACHE, and scikit-learn's iris, wine and digits.
"""
import argparse
import hashlib
import logging
import os
import time
import warnings
from multiprocessing import get_context
from pathlib import Path

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn import datasets  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, log_loss  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from beamfeat import BeamFeatClassifier  # noqa: E402

HERE = Path(__file__).resolve().parent
ROWS, SMALLEST_CLASS = 4000, 10


def load(name):
    """The table's inputs and classes 0, 1, ...; at most ROWS rows, without the smallest classes."""
    if name in ("iris", "wine", "digits"):
        X, y = getattr(datasets, f"load_{name}")(return_X_y=True)
    else:
        table = pd.read_csv(Path(os.environ["PMLB_CACHE"]) / f"{name}.tsv.gz", sep="\t")
        y = table.pop("target").to_numpy()
        X = table.to_numpy(float)
    for step in ("classes", "rows", "classes"):
        if step == "rows" and len(y) > ROWS:
            keep = np.sort(np.random.default_rng(0).choice(len(y), ROWS, replace=False))
        else:
            classes, counts = np.unique(y, return_counts=True)
            keep = np.isin(y, classes[counts >= SMALLEST_CLASS])
        X, y = X[keep], y[keep]
    return X, np.unique(y, return_inverse=True)[1]


def naming(classes, which):
    return np.arange(classes) if which == 0 else np.random.default_rng([which, classes]).permutation(classes)


def fit(task):
    name, seed, which = task
    warnings.simplefilter("ignore")
    logging.disable(logging.WARNING)
    X, y = load(name)
    classes = int(y.max()) + 1
    a, b, ya, yb = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
    names = naming(classes, which)
    start = time.process_time()
    model = BeamFeatClassifier(random_state=seed).fit(a, names[ya])
    seconds = time.process_time() - start
    guess = np.argsort(names)[model.predict(b)]
    chance = model.predict_proba(b)
    chance = np.where(np.isfinite(chance), chance, 1 / classes)[:, names]
    terms = "|".join(model.feature_formulas_)
    return {"table": name, "seed": seed, "naming": which, "rows": len(ya), "columns": X.shape[1], "classes": classes,
            "accuracy": np.mean(guess == yb), "balanced": balanced_accuracy_score(yb, guess),
            "log_loss": log_loss(yb, np.clip(chance, 1e-6, 1), labels=np.arange(classes)),
            "terms": len(model.features_), "cpu": seconds, "formulas": hashlib.md5(terms.encode()).hexdigest()[:12]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tables", default=(HERE / "tables.txt").read_text())
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--namings", type=int, default=3)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    names = [n.split()[0] for n in args.tables.replace(",", "\n").splitlines() if n.strip()]
    tasks = [(n, s, k) for n in names for s in range(args.seeds) for k in range(args.namings)]
    with get_context("fork").Pool(args.workers, maxtasksperchild=20) as pool:
        rows = list(pool.imap_unordered(fit, tasks))
    pd.DataFrame(rows).sort_values(["table", "seed", "naming"]).to_csv(HERE / "results" / f"{args.out}.csv.gz", index=False)
