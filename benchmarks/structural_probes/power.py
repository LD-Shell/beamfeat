"""An experimental search-only shortcut for nearly noiseless products of powers.

The fit uses positional features. Dataset identifiers only select files.
"""

from __future__ import annotations

import json
import os
import warnings
from fractions import Fraction
from functools import reduce
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from beamfeat import BeamFeatRegressor
from beamfeat.expression import Evaluator, NodeError, combine, leaf, transform
from beamfeat.search import SearchResult

HERE = Path(__file__).resolve().parent
META = HERE.parent / "equation_default/wider/pmlb_meta/all_summary_stats.tsv"


def propose(X, y):
    """Fit exponents on half the search rows and verify on the other half."""
    n, width = X.shape
    if n < 40 * (width + 1) or np.any(X <= 0) or np.any(y == 0):
        return None
    if not (np.all(y < 0) or np.all(y > 0)):
        return None
    fit = slice(0, n, 2)
    check = slice(1, n, 2)
    log_x = np.log(X[fit])
    log_y = np.log(np.abs(y[fit]))
    powers, _, rank, _ = np.linalg.lstsq(log_x - log_x.mean(axis=0), log_y - log_y.mean(), rcond=None)
    if rank != width:
        return None
    snapped = np.array([float(Fraction(float(a)).limit_denominator(4)) for a in powers])
    if np.any(abs(snapped - powers) > 0.001) or np.any(abs(snapped) > 6) or not snapped.any():
        return None
    try:
        factors = [transform("pow", leaf(f"x{i}"), const=float(a)) for i, a in enumerate(snapped) if a]
        node = reduce(lambda a, b: combine("mul", a, b), factors)
    except NodeError:
        return None
    z = Evaluator(X).transform_values(node)
    if z is None or not np.all(np.isfinite(z)):
        return None
    with np.errstate(all="ignore"):
        coefficient = (z[fit] @ y[fit]) / (z[fit] @ z[fit])
        error = np.linalg.norm(y[check] - coefficient * z[check])
        scale = np.linalg.norm(y[check] - y[check].mean())
    if not (np.isfinite(error) and np.isfinite(scale) and scale > 0 and error <= 1e-4 * scale):
        return None
    return node


class ProductFirst(BeamFeatRegressor):
    """For this panel only. A passing law still goes through the usual screen."""

    def _search(self, X, y, rows, feature_names, units):
        node = propose(X[rows.search], y[rows.search])
        if node is None:
            return super()._search(X, y, rows, feature_names, units)
        values = Evaluator(X[rows.search]).transform_values(node)
        score = abs(np.corrcoef(values, y[rows.search])[0, 1])
        self.search_result_ = SearchResult(nodes=[node], scores=np.array([score]))
        return [node]


def evaluate(model, X, y, Xt, yt):
    model.fit(X, y)
    pred = model.predict(Xt)
    bad = ~np.isfinite(pred)
    pred[bad] = np.mean(y)
    return dict(
        r2=float(1 - np.mean((yt - pred) ** 2) / np.var(yt)),
        terms=len(model.formulas()),
        undefined=int(bad.sum()),
        formulas=model.formulas(),
    )


def measure(name):
    frame = pd.read_csv(Path(os.environ["CACHE"]) / (name + ".tsv.gz"), sep="\t").dropna()
    target = frame.pop("target").to_numpy(float)
    data = frame.to_numpy(float)
    records = []
    for seed in range(3):
        rng = np.random.default_rng(seed)
        sample = (
            rng.choice(len(target), 10000, replace=False) if len(target) > 10000 else np.arange(len(target))
        )
        X, Xt, y, yt = train_test_split(data[sample], target[sample], random_state=seed, test_size=0.25)
        model = ProductFirst(random_state=seed)
        search = model._split_rows(len(y)).search
        hit = propose(X[search], y[search]) is not None
        noise = rng.standard_normal(len(search)) * np.sqrt(np.mean(y[search] ** 2))
        controls = {
            str(level): propose(X[search], y[search] + level * noise) is not None for level in (0.01, 0.1)
        }
        controls["permuted"] = propose(X[search], rng.permutation(y[search])) is not None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            base = evaluate(BeamFeatRegressor(random_state=seed), X, y, Xt, yt)
            # With no proposal the two pipelines are identical by construction.
            probe = evaluate(model, X, y, Xt, yt) if hit else base
        records.append(dict(dataset=name, seed=seed, hit=hit, controls=controls, base=base, probe=probe))
    return records


if __name__ == "__main__":
    meta = pd.read_csv(META, sep="\t")
    laws = meta.loc[meta.dataset.str.startswith("feynman_") & (meta.task == "regression"), "dataset"]
    assert len(laws) == 119
    dest = HERE / "power.jsonl"
    done = set()
    if dest.exists():
        done = {(r["dataset"], r["seed"]) for r in map(json.loads, dest.read_text().splitlines())}
    pending = [d for d in laws if not all((d, s) in done for s in range(3))]
    with get_context("spawn").Pool(int(os.getenv("PROCESSES", "4"))) as pool, dest.open("a") as out:
        for group in pool.imap_unordered(measure, pending):
            for rec in group:
                if (rec["dataset"], rec["seed"]) not in done:
                    print(json.dumps(rec, allow_nan=False), file=out, flush=True)
            print(group[0]["dataset"], flush=True)
