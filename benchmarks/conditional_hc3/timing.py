"""Time of the conditional re-test alone, ``_ConditionalPermutationSelector.select``.

m terms on n rows, Gaussian errors, one BLAS thread, the median of five runs after
one warm-up. Run it under each release on an otherwise idle machine:

    python -I -B timing.py --out results/timing_0.8.3.json
"""

from __future__ import annotations

import os

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_variable] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import beamfeat  # noqa: E402
from beamfeat.selection import _ConditionalPermutationSelector  # noqa: E402

SIZES = [(3, 45), (3, 150), (6, 150), (12, 150), (12, 1000), (24, 1000)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for m, n in SIZES:
        rng = np.random.default_rng([m, n])
        X = rng.standard_normal((n, m))
        y = X[:, : m // 2].sum(axis=1) * 3 / np.sqrt(n) + rng.standard_normal(n)
        selector = _ConditionalPermutationSelector(target_fdr=0.1, correction="by", random_state=0)
        selector.select(X, y)
        times = []
        for _ in range(5):
            started = time.perf_counter()
            result = selector.select(X, y)
            times.append(time.perf_counter() - started)
        rows.append({"m": m, "n": n, "permutations": int(selector._permutation_budget(m)[0]),
                     "seconds": float(np.median(times)), "selected": int(result.n_selected)})
        print(rows[-1], flush=True)
    args.out.write_text(json.dumps({"version": beamfeat.__version__, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
