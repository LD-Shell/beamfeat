"""Replay the bounded laws and compare feature warnings with actual clipping."""

import gzip
import json
import warnings
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd
from design import CLIP
from fit_bounds import prepare, signature
from report_bounds import ARCHIVE

from beamfeat import BeamFeatRegressor, ExtrapolationPolicy, ExtrapolationWarning


def replay(record):
    _, name, seed, setting = task = record["task"]
    kwargs, train, views, _, _ = prepare(task)
    assert list(map(signature, train)) == record["train"]
    model = BeamFeatRegressor(**kwargs).fit(*train)
    results = []
    for view, (X, y) in views.items():
        assert [signature(X), signature(y)] == record["tests"][view]
        saved = record["models"]["original"]["tests"][view]
        model.set_params(extrapolation="warn")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ExtrapolationWarning)
            raw = model.predict(X)
        assert signature(raw) == saved["prediction"]
        model.set_params(extrapolation=ExtrapolationPolicy("clip", output_bounds=CLIP[name]))
        report = model.extrapolation_report(X)
        np.testing.assert_array_equal(report.raw, raw)
        pred = model.predict(X)
        assert signature(pred) == saved["policy"]["clip"]["prediction"]
        np.testing.assert_array_equal(report.clipped, np.isfinite(raw) & (raw != pred))
        flagged = report.feature_warning
        assert sum(issubclass(w.category, ExtrapolationWarning) for w in caught) == int(flagged.any())
        results.append(dict(
            dataset=name, seed=seed, setting=setting, view=view, rows=len(X),
            warned=flagged.sum(), clipped=report.n_clipped, both=(flagged & report.clipped).sum(),
        ))
    return results


if __name__ == "__main__":
    records = json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    bounded = [r for r in records if r["task"][0] == "synthetic" and r["task"][1] in CLIP]
    assert len(bounded) == 192
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
        frame = pd.DataFrame(row for results in pool.map(replay, bounded) for row in results)
    print(frame.groupby(["view", "dataset"])[["rows", "warned", "clipped", "both"]].sum())
    print(frame.groupby("view")[["rows", "warned", "clipped", "both"]].sum())
