"""Paired refits using the base grid's recorded training-only decisions."""

from __future__ import annotations

import gzip
import json
import os
import sys
import warnings
from collections import Counter
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import pandas as pd
from settings import OPTIONS
from sklearn.base import clone
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(os.environ["SRBENCH"]) / "experiment"))
from methods.beamfeat import regressor as wrapper
from read_file import read_file
from symbolic_utils import complexity, get_sympy_model

HERE = Path(__file__).resolve().parent
OUT = HERE / "raw"
BASE = [{k: v[0] for k, v in entry.items()} for entry in wrapper.hyper_params] + [{}]


def choices():
    with gzip.open(HERE.parent / "fitted_frequency/validation.jsonl.gz", "rt") as f:
        return {(r["dataset"], r["seed"]): r["choices"]["base"] for r in map(json.loads, f)}


def fit_one(task):
    path, seed, grid_index, option = task
    out = OUT / f"{path.parent.name}_{seed}_{option}.json"
    if out.exists():
        return "cached " + out.name
    X, y, columns = read_file(str(path), use_dataframe=False)
    X, Xt, y, yt = train_test_split(X, y, test_size=0.25, random_state=seed)
    params = BASE[grid_index] | OPTIONS[option]
    est = clone(wrapper.est).set_params(**params, random_state=seed)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        start, cpu = perf_counter(), process_time()
        if est.equation_selection and est.categorical_columns == "auto":
            # Exclude validation rows from the wrapper's category detection too.
            split = est._split_rows(len(X))
            rows = np.sort(np.concatenate((split.search, split.selection)))
            est.categorical_columns = wrapper.category_columns(X[rows]) or None
        est.fit(X, y)
        elapsed, cpu = perf_counter() - start, process_time() - cpu
        prediction = est.predict(Xt)
    formula = wrapper.model(est, pd.DataFrame(X[:1], columns=columns))
    validation = est.equation_validation_
    record = dict(
        dataset=path.parent.name,
        seed=seed,
        option=option,
        grid=grid_index,
        r2=float(r2_score(yt, prediction)),
        mse=float(np.mean((yt - prediction) ** 2)),
        variance=float(np.var(yt)),
        terms=len(est.features_),
        formula=formula,
        nodes=int(complexity(get_sympy_model(formula, str(path)))),
        fit_s=elapsed,
        cpu_s=cpu,
        warnings=dict(Counter(w.category.__name__ for w in caught)),
        screened=int(est.selection_result_.n_selected) if est.selection_result_ is not None else 0,
        scope=est.fdr_scope_,
        validation_n=len(est.validation_indices_),
        choice=None if validation is None else validation["choice"],
        stop=est._forward_stop_,
    )
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, allow_nan=False))
    tmp.replace(out)
    return "ok " + out.name


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    paths = {p.parent.name: p for p in Path(os.environ["PANEL"]).glob("*/*.tsv.gz")}
    selected = choices()
    assert len(paths) == 25 and len(selected) == 125
    tasks = [
        (paths[name], seed, index, option) for (name, seed), index in selected.items() for option in OPTIONS
    ]
    tasks.sort(key=lambda t: (-t[0].stat().st_size, t[3], t[1]))
    with get_context("spawn").Pool(int(os.environ.get("PROCESSES", 8))) as pool:
        for status in pool.imap_unordered(fit_one, tasks):
            print(status, flush=True)
