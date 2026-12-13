"""The conditional re-test with and without HC3 studentisation, cell by cell.

The test behind ``certify_test="conditional"`` (``_ConditionalPermutationSelector``)
on m fixed terms, s of them true, with the cells and seeds of the Holm study of
2026-12-09 (its ``conditional`` part): m from 2 to 12 equicorrelated Gaussian terms
(rho = 0, 0.6, 0.9) on 45 or 150 rows, the rows the re-test gets at n = 300 and
1,000 in the release comparison, and each true term's coefficient 3/sqrt(n). The
126 Gaussian cells have Gaussian errors of constant variance. The 12 stress cells
(m = 3 and 6, rho = 0.6) have Student-t errors with 3 degrees of freedom whose scale
grows with |x0|: the first term, null when no term is true. 2,000 data sets a cell.

Each data set is tested once, at the permutation budget the correction sets (2,000
draws in every cell, for BY and BH alike), and both corrections are applied to the
same p-values at q = 0.1. Run it under each release:

    python -I -B study.py --out results/cells_0.8.3.json --workers 6

Under 0.8.4, ``--weights hc2`` swaps the HC3 weights for HC2's, d**2 / (1 - h)
in place of d**2 / (1 - h)**2 (MacKinnon & White, 1985), leaving the rest of
the test as it is:

    python -I -B study.py --out results/cells_0.8.4_hc2.json --weights hc2
"""

from __future__ import annotations

import os

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_variable] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import beamfeat  # noqa: E402
from beamfeat.selection import PermutationSelector, _ConditionalPermutationSelector  # noqa: E402

Q = 0.1
REPS = 2000
ARMS = ("BY", "BH")


def quiet():
    warnings.filterwarnings("ignore")
    logging.getLogger("beamfeat").setLevel(logging.ERROR)


def bh_select(p, q):
    m = p.size
    order = np.argsort(p, kind="stable")
    below = np.flatnonzero(p[order] <= q * np.arange(1, m + 1) / m)
    return np.sort(order[: below[-1] + 1]) if below.size else np.empty(0, dtype=int)


def by_select(p, q):
    return bh_select(p, q / float(np.sum(1.0 / np.arange(1, p.size + 1))))


def budget(correction, m):
    return PermutationSelector(target_fdr=Q, correction=correction)._permutation_budget(m)[0]


def tally(selected, truth):
    selected = {int(i) for i in selected}
    return (len(selected), len(selected - truth), len(selected & truth))


def summarise(outcomes, s):
    """outcomes[arm] = (rejections, false, true) per data set."""
    row = {}
    for arm, values in outcomes.items():
        a = np.asarray(values, dtype=float)
        rejected, false, true = a[:, 0], a[:, 1], a[:, 2]
        fdp = np.divide(false, rejected, out=np.zeros_like(false), where=rejected > 0)
        any_false = (false > 0).astype(float)
        n = len(a)
        row[arm] = {
            "rejections": float(rejected.mean()),
            "FDR": float(fdp.mean()), "FDR_se": float(fdp.std(ddof=1) / np.sqrt(n)),
            "FWER": float(any_false.mean()), "FWER_se": float(any_false.std(ddof=1) / np.sqrt(n)),
            "power": float((true / s).mean()) if s else None,
            "power_se": float((true / s).std(ddof=1) / np.sqrt(n)) if s else None,
            "exact": float(np.mean((true == s) & (false == 0))),
        }
    return row


def cells():
    out = []
    for m in (2, 3, 4, 6, 8, 12):
        for s in sorted({0, 1, m // 2, m - 1}):
            for n in (45, 150):
                for rho in (0.0, 0.6, 0.9):
                    out.append((m, s, n, rho, "gaussian"))
    for m in (3, 6):
        for s in sorted({0, 1, m - 1}):
            for n in (45, 150):
                out.append((m, s, n, 0.6, "t3_hetero"))
    return [cell + (index,) for index, cell in enumerate(out)]


def hc2_weights(basis, direction):
    """HC2 weights: the squared direction over 1 - h, where 0.8.4 has (1 - h) squared."""
    leverage = np.einsum("ij,ij->i", basis, basis) + direction**2
    return direction**2 / np.maximum(1.0 - leverage, 1e-12)


def use_weights(name):
    """Point the conditional selector at the named weights (in this process)."""
    import beamfeat.selection as selection

    if name == "hc2":
        assert hasattr(selection, "_hc3_weights"), "this release has no HC3 weights to swap"
        selection._hc3_weights = hc2_weights


def run_cell(cell):
    quiet()
    m, s, n, rho, noise, index = cell
    started = time.perf_counter()
    assert budget("by", m) == budget("bh", m), "the budgets differ: one run cannot serve both corrections"
    truth = set(range(s))
    beta = 3.0 / np.sqrt(n)
    outcomes = {arm: [] for arm in ARMS}
    raw_first = 0
    untestable = 0
    # The Holm study's seeds: its conditional part was part 2.
    for child in np.random.SeedSequence([20261209, 2, index]).spawn(REPS):
        rng = np.random.default_rng(child)
        X = np.sqrt(rho) * rng.standard_normal((n, 1)) + np.sqrt(1.0 - rho) * rng.standard_normal((n, m))
        if noise == "gaussian":
            e = rng.standard_normal(n)
        else:  # t3 scaled to unit variance, times a scale that grows with |x0|, mean square 1
            e = rng.standard_t(3, n) / np.sqrt(3.0) * (0.5 + np.abs(X[:, 0])) / np.sqrt(1.25 + np.sqrt(2 / np.pi))
        y = beta * X[:, :s].sum(axis=1) + e
        seed = int(rng.integers(0, 2**31 - 1))
        result = _ConditionalPermutationSelector(target_fdr=Q, correction="by", random_state=seed).select(X, y)
        untestable += bool(result.warnings_raised)
        p = result.p_values
        raw_first += int(p[0] <= Q)
        outcomes["BY"].append(tally(by_select(p, Q), truth))
        outcomes["BH"].append(tally(bh_select(p, Q), truth))
    return {"m": m, "s": s, "n": n, "rho": rho, "noise": noise, "reps": REPS, "B": budget("by", m),
            "version": beamfeat.__version__, "replicates_with_untestable_terms": untestable,
            "first_term_raw_rejection": raw_first / REPS, **summarise(outcomes, s),
            "seconds": time.perf_counter() - started}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--weights", choices=("release", "hc2"), default="release",
                        help="the release's own statistic, or 0.8.4's with HC2 weights")
    args = parser.parse_args()
    use_weights(args.weights)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pending = cells()
    # The longest cells first, so the pool ends together.
    pending.sort(key=lambda c: -(c[0] ** 2 * c[2]))
    with ProcessPoolExecutor(max_workers=args.workers, initializer=use_weights,
                             initargs=(args.weights,)) as pool:
        rows = []
        for row in pool.map(run_cell, pending):
            rows.append(row)
            print(f"m={row['m']} s={row['s']} n={row['n']} rho={row['rho']} {row['noise']} done "
                  f"({row['seconds']:.0f} s)", flush=True)
    rows.sort(key=lambda r: (r["noise"], r["m"], r["s"], r["n"], r["rho"]))
    args.out.write_text(json.dumps({"version": beamfeat.__version__, "weights": args.weights, "cells": rows},
                                   indent=1))


if __name__ == "__main__":
    main()
