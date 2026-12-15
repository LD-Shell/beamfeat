"""Independent data pools and known laws, kept outside the estimator code."""

from __future__ import annotations

import itertools
from functools import cache

import numpy as np
import sympy as sp

FAMILIES = {
    "development": ("product", "ratio", "log", "exp", "periodic", "mixed"),
    "validation": ("inverse_sum", "log_product", "cubic"),
    "final": ("absolute_gap", "geometric", "variable_power", "soft_max", "gate", "nested_root"),
    "control": ("null", "near_constant"),
}
SIZES = (96, 384, 1536)
WIDTHS = (6, 96)
NOISE = (0.0, 0.15, 0.50)
STRENGTH = ("sparse", "weak", "strong")
DISTURBANCE = ("ordinary", "outliers", "heteroscedastic", "measurement")


def terms(family, strength):
    """Individual additive components, before any measurement error."""
    a, b, c, d, e = sp.symbols("x0:5", real=True)
    main = {
        "product": [a * b],
        "ratio": [a / b],
        "log": [sp.log(a + b)],
        "exp": [sp.exp(a * b)],
        "periodic": [sp.sin(3 * a * b)],
        "mixed": [a**2, -sp.log(b)],
        "inverse_sum": [1 / (a + b)],
        "log_product": [sp.log(a) * sp.log(b)],
        "cubic": [(a - b) ** 3],
        "absolute_gap": [abs(a - b)],
        "geometric": [sp.sqrt(a * b)],
        "variable_power": [a**b],
        "soft_max": [sp.log(sp.exp(a) + sp.exp(b))],
        "gate": [a / (1 + sp.exp(-b))],
        "nested_root": [sp.sqrt(a + sp.sqrt(b))],
        "near_constant": [1 + a * b / 10**10],
        "null": [],
    }[family]
    if strength != "sparse":
        w = sp.Rational(1, 10) if strength == "weak" else sp.Integer(1)
        main.extend([w * c * d, -w * e**2 / 2])
    return main


def jobs(stage):
    for i, family in enumerate(FAMILIES[stage]):
        for j, n in enumerate(SIZES):
            for k, p in enumerate(WIDTHS):
                if stage == "control":
                    for r in range(20 if family == "null" else 4):
                        yield dict(
                            stage=stage,
                            family=family,
                            n=n,
                            p=p,
                            noise=0.0,
                            rep=r,
                            split=0,
                            strength="sparse",
                            correlated=False,
                            disturbance="ordinary",
                        )
                    continue
                for level, rep, split in itertools.product(range(3), range(2), range(2)):
                    strength = STRENGTH[(i + j + k + level + rep) % 3]
                    disturbance = DISTURBANCE[(2 * i + j + 2 * k + level + rep) % 4] if level else "ordinary"
                    yield dict(
                        stage=stage,
                        family=family,
                        n=n,
                        p=p,
                        noise=NOISE[level],
                        rep=rep,
                        split=split,
                        strength=strength,
                        correlated=bool((i + j + k + level + rep) % 2),
                        disturbance=disturbance,
                    )


def key(job):
    return "_".join(str(job[k]) for k in ("stage", "family", "n", "p", "noise", "rep", "split"))


@cache
def _law(family, strength):
    # Calibrate noise on an independent reference draw, never the outer pool.
    truth = terms(family, strength)
    fn = sp.lambdify(sp.symbols("x0:5", real=True), sum(truth), "numpy")
    reference = np.random.default_rng(732009).uniform(0.5, 2.0, (5, 16384))
    return truth, fn, float(np.std(fn(*reference)))


def data(job):
    """Use separate random streams for inputs, target noise, splitting and estimation."""
    stage, family, n, p = (job[k] for k in ("stage", "family", "n", "p"))
    pool = np.random.SeedSequence(
        [
            58733,
            list(FAMILIES).index(stage),
            FAMILIES[stage].index(family),
            n,
            p,
            NOISE.index(job["noise"]),
            job["rep"],
        ]
    )
    inputs, noise, folds, estimator = pool.spawn(4)
    rng = np.random.default_rng(inputs)
    X = rng.uniform(0.5, 2.0, (2 * n, p))
    proxies = set()
    if job["correlated"]:
        proxies = {5, *range(6, min(16, p))}
        for col in sorted(proxies):
            X[:, col] = 0.75 * X[:, 0] + 0.25 * X[:, col]
    truth, fn, scale = _law(family, job["strength"])
    signal = fn(*X[:, :5].T)
    rng = np.random.default_rng(noise)
    if family == "null":
        y = rng.standard_normal(2 * n)
    else:
        errors = rng.standard_normal(2 * n)
        if job["disturbance"] == "heteroscedastic":
            errors *= np.sqrt(2) * X[:, 0] / 2
        if job["disturbance"] == "outliers":
            errors[rng.random(2 * n) < 0.03] *= 8
        if job["disturbance"] == "measurement":
            X += rng.normal(0, 0.055, X.shape)
        y = signal + job["noise"] * scale * errors
    split = job["split"]
    order = np.random.default_rng(folds.spawn(2)[split]).permutation(2 * n)
    seed = int(estimator.generate_state(2)[split])
    train, test = order[:n], order[n:]
    return X[train], y[train], X[test], y[test], seed, truth, proxies
