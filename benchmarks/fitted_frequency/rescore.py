"""Rescore every configuration on the same held-out rows when any score is undefined."""

import json
import math
from pathlib import Path

import numpy as np
from compare import OPTIONS, harness
from sklearn.metrics import r2_score

here = Path(__file__).resolve().parent
missing = set()
original = {}
for path in (here / "comparison").glob("*.jsonl"):
    for row in map(json.loads, path.read_text().splitlines()):
        key = (row["study"], row["item"])
        original[key, row["config"]] = row["formulas"]
        if not math.isfinite(row["score"]):
            missing.add(key)
records = []
for key in sorted(missing):
    X, y, Xt, yt, task, defaults, measure = harness.load_item(*key)
    predictions = {}
    with harness.SearchMemo():
        for name, options in OPTIONS.items():
            model = harness.estimator(task)(**defaults, **options).fit(X, y)
            assert model.formulas() == original[key, name]
            predictions[name] = model.predict(Xt)
    common = np.isfinite(list(predictions.values())).all(axis=0)
    for name, pred in predictions.items():
        records.append(
            dict(
                study=key[0],
                item=key[1],
                config=name,
                total=len(yt),
                shared=int(common.sum()),
                undefined=int((~np.isfinite(pred)).sum()),
                score=float(r2_score(yt[common], pred[common])),
            )
        )
(here / "common.json").write_text(json.dumps(records, indent=2) + "\n")
