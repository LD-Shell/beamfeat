"""Compare the two exact-arithmetic implementations on identical inputs."""

import argparse
import os
import subprocess
import sys
import warnings
from hashlib import sha256
from pathlib import Path
from time import process_time_ns

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def measure(label):
    sys.path.insert(0, str(HERE.parent / "composite_growth"))
    from time_prediction import Example

    rng = np.random.default_rng(33591)
    X = rng.uniform(0.5, 1.5, (4096, 3))
    X[:, 0] *= 0.001
    x, y, z = X.T
    model = Example(selector=None, alpha=0, random_state=119).fit(X, np.exp(x / y) + z + y**2)
    for count, distinct in [(0, 0), (1, 0), (32, 0), (4096, 0), (4096, 1), (4096, 2)]:
        batch = X.copy()
        batch[:count, :2] = [0.709, 0.001]
        if distinct == 2:
            batch[:, 2] = 1.0
        if distinct == 1:
            batch[:, 0] = np.linspace(0.706, 0.709, len(X))
        repeats = 1 if count > 32 else 25
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pred = model.predict(batch)
            assert np.all(np.isfinite(pred))
            with np.errstate(all="ignore"):
                scaled = model.scaler_.transform(model._apply(batch))
                assert np.count_nonzero(~np.isfinite(scaled).all(axis=1)) == count
            block = []
            for _ in range(7):
                start = process_time_ns()
                for _ in range(repeats):
                    model.predict(batch)
                block.append((process_time_ns() - start) / repeats / 1e6)
        print(label, count, int(distinct), sha256(pred.tobytes()).hexdigest()[:24], np.median(block))


def compare(before, after):
    rows = []
    # Alternate order, keeping imports and the fit outside timed blocks.
    for run in range(4):
        entries = [("before", before), ("after", after)]
        if run % 2:
            entries.reverse()
        for name, src in entries:
            env = {**os.environ, "PYTHONPATH": str(Path(src).resolve())}
            results = subprocess.check_output(
                [sys.executable, __file__, "--measure", name], text=True, env=env
            )
            for line in results.splitlines():
                label, count, distinct, digest, ms = line.split()
                rows.append(
                    dict(
                        run=run,
                        version=label,
                        retries=int(count),
                        distinct=int(distinct),
                        digest=digest,
                        cpu_ms=float(ms),
                    )
                )
    frame = pd.DataFrame(rows)
    assert (frame.groupby(["retries", "distinct"]).digest.nunique() == 1).all()
    frame.to_csv(HERE / "arithmetic.csv", index=False, float_format="%.10g")
    print(frame.groupby(["retries", "distinct", "version"]).cpu_ms.median().unstack())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measure")
    parser.add_argument("--before")
    parser.add_argument("--after")
    args = parser.parse_args()
    if args.measure:
        measure(args.measure)
    else:
        compare(args.before, args.after)
