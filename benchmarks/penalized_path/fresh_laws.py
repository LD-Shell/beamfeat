"""New equation families and independent random streams for the prefix comparison."""

from __future__ import annotations

from functools import cache
from itertools import product

import numpy as np
import sympy as sp

FAMILIES = (
    "imbalance",
    "entropy",
    "discriminant",
    "log_cusp",
    "exposure",
    "damped_wave",
    "resonance",
    "reciprocal_roots",
)
CONTROLS = ("null", "near_constant")
SIZES = (96, 384, 1536)
WIDTHS = (6, 96)
NOISE = (0.0, 0.15, 0.50)
STRENGTHS = ("sparse", "weak", "strong")
DISTURBANCES = ("ordinary", "measurement", "outliers", "heteroscedastic")
INPUTS = sp.symbols("x0:6", real=True)


def jobs(stage):
    """Both outer splits in one cell share a pool, including measurement errors."""
    controls = stage == "control"
    for i, name in enumerate(CONTROLS if controls else FAMILIES):
        for (j, n), (k, p) in product(enumerate(SIZES), enumerate(WIDTHS)):
            if controls:
                cells = product([0], range(20 if name == "null" else 4), [0])
            else:
                cells = product(range(3), range(3), range(2))
            for level, rep, split in cells:
                yield dict(
                    stage=stage,
                    family=name,
                    n=n,
                    p=p,
                    noise=NOISE[level],
                    rep=rep,
                    split=split,
                    strength="sparse" if controls else STRENGTHS[rep],
                    correlated=not controls and bool((i + j + k + level + rep) % 2),
                    disturbance=DISTURBANCES[(i // 2 + j + 2 * k + level + rep) % 4] if level else "ordinary",
                )


def profile_cell(job):
    if job["stage"] == "control":
        return job["rep"] == 0
    i = FAMILIES.index(job["family"])
    j, k = SIZES.index(job["n"]), WIDTHS.index(job["p"])
    return job["split"] == 0 and job["noise"] == NOISE[(i + j) % 3] and job["rep"] == (i // 2 + j + k) % 3


@cache
def law(family, strength):
    a, b, c, d, e, f = INPUTS
    terms = {
        "imbalance": [(a - b) / (a + b)],
        "entropy": [-a * sp.log(a), -b * sp.log(b)],
        "discriminant": [b**2, -4 * a * c],
        "log_cusp": [abs(sp.log(a * b))],
        "exposure": [a * (1 - sp.exp(-b * c))],
        "damped_wave": [sp.exp(-a) * sp.cos(4 * b)],
        "resonance": [1 / (1 + 4 * (a * b - 1) ** 2)],
        "reciprocal_roots": [sp.sqrt(a) / b, sp.sqrt(b) / a],
        "near_constant": [1 + a * b / 10**10],
        "null": [],
    }[family]
    ref = np.random.default_rng(814021).uniform(0.5, 2, (6, 16384))

    def scale(expr):
        return float(np.std(sp.lambdify(INPUTS, expr, "numpy")(*ref)))

    if strength != "sparse":
        target_sd = scale(sum(terms)) * (0.1 if strength == "weak" else 1.0)
        for extra in (e * sp.sqrt(d), -sp.log(f)):
            terms.append((target_sd / scale(extra)) * extra)
    return terms, sp.lambdify(INPUTS, sum(terms), "numpy"), scale(sum(terms))


def data(job):
    family, n, p = job["family"], job["n"], job["p"]
    stream = np.random.SeedSequence(
        [927615, (FAMILIES + CONTROLS).index(family), n, p, NOISE.index(job["noise"]), job["rep"]]
    )
    inputs, noise, splits, model = stream.spawn(4)
    X = np.random.default_rng(inputs).uniform(0.5, 2, (2 * n, p))
    proxies = set()
    if job["correlated"]:
        proxies.update(range(5, min(16, p)))
        X[:, 5:16] = 0.75 * X[:, :1] + 0.25 * X[:, 5:16]
    terms, function, scale = law(family, job["strength"])
    rng = np.random.default_rng(noise)
    error = rng.standard_normal(2 * n)
    if job["disturbance"] == "outliers":
        error[rng.random(2 * n) < 0.03] *= 8
    elif job["disturbance"] == "heteroscedastic":
        error *= X[:, 0] / np.sqrt(2)
    y = error if family == "null" else function(*X[:, :6].T) + error * scale * job["noise"]
    if job["disturbance"] == "measurement":
        X += rng.normal(0, 0.055, X.shape)
    order = np.random.default_rng(splits.spawn(2)[job["split"]]).permutation(2 * n)
    train, test = order[:n], order[n:]
    seed = int(model.generate_state(2)[job["split"]])
    return X[train], y[train], X[test], y[test], seed, terms, proxies
