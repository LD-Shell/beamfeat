"""Probe the frequency grid on a known operand, isolated from beam ranking."""

import csv
import sys
from dataclasses import replace

import numpy as np

from beamfeat.expression import OPERATORS
from beamfeat.parametric import fit_constants
from beamfeat.scoring import CorrelationScorer


def span_grid(x):
    # Four cycles across the central 98% of search values.
    lo, hi = np.quantile(x, [0.01, 0.99])
    return [np.arange(1, 65) * (np.pi / 8 / (hi - lo))] if hi > lo else []


def main():
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["case", "seed", "grid", "frequency", "estimated", "test_r2"])
    for seed in range(20):
        rng = np.random.default_rng(seed)
        product = rng.uniform(size=(1500, 2)).prod(axis=1)
        for case, freq in [("control", 4.7), ("fast", 18), ("offset", 4.7), ("extreme", 4.7)]:
            x = product.copy()
            if case == "offset":
                x += 10
            if case == "extreme":
                x[0] = 20
            y = np.cos(freq * x)
            train = CorrelationScorer().prepare(y[:1000])
            spec = OPERATORS["cos_scaled"]
            for label, op in [("original", spec), ("span", replace(spec, constant_grid=span_grid))]:
                found = fit_constants(op, x[:1000], train)
                a = found[0].value if found else None
                matrix = np.ones((len(x), 1))
                if a is not None:
                    matrix = np.column_stack([matrix, np.cos(a * x)])
                coef = np.linalg.lstsq(matrix[:1000], y[:1000], rcond=None)[0]
                score = 1 - np.mean((y[1000:] - matrix[1000:] @ coef) ** 2) / np.var(y[1000:])
                out.writerow([case, seed, label, freq, a, score])


if __name__ == "__main__":
    main()
