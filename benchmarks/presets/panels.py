"""Disjoint tuning, validation and evaluation pools for regression presets."""

from __future__ import annotations

import subprocess
from functools import cache
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import sympy as sp

HERE = Path(__file__).resolve().parent
a, b, c, d, e, f = VARIABLES = sp.symbols("x0:6", real=True)
LAWS = {
    "development": {
        "product": [a * b],
        "ratio": [a / b],
        "log_sum": [sp.log(a + b)],
        "exp_product": [sp.exp(a * b)],
        "sine_product": [sp.sin(3 * a * b)],
        "mixed": [a**2, -sp.log(b)],
    },
    "validation": {
        "shifted_product": [(a - 1) * (b + 1)],
        "inverse_quadratic": [1 / (1 + a**2)],
        "harmonics": [sp.sin(a), sp.cos(b)],
        "norm": [sp.sqrt(a**2 + b**2)],
        "times_log": [a * sp.log(b)],
    },
    "final": {
        "cubes": [a**3, b**3],
        "parallel": [a * b / (a + b)],
        "exp_gap": [sp.exp(-a), -sp.exp(-b)],
        "phase": [sp.sin(a + sp.sin(b))],
        "log_offsets": [sp.log((1 + a) / (1 + b))],
        "contrast": [a * b, -c * d],
        "root_gap": [sp.sqrt(abs(a - b))],
        "saturation": [a**b / (1 + a**b)],
    },
    "control": {"null": [], "near_constant": [1 + a * b / 10**10]},
}


def real_data(stage):
    """Read only this stage, converting no held-out measurements into features."""
    with TemporaryDirectory() as folder:
        subprocess.run(["Rscript", "--vanilla", str(HERE / "datasets.R"), stage, folder], check=True)
        return {p.stem: np.loadtxt(p, delimiter=",", skiprows=1) for p in sorted(Path(folder).glob("*.csv"))}


def jobs(stage, frames):
    small = stage == "development"
    sizes, widths = ((96, 384), (6, 48)) if small else ((96, 384, 1536), (6, 96))
    for i, family in enumerate(LAWS[stage]):
        for j, k in product(range(len(sizes)), range(2)):
            repeats = 2 if stage == "final" else 1
            levels, splits = 3, (1 if small else 2)
            if stage == "control":
                repeats, levels, splits = (20 if i == 0 else 4), 1, 1
            for rep, level, s in product(range(repeats), range(levels), range(splits)):
                strength = (i + j + k + level + rep) % 3 if stage != "control" else 0
                kind = (
                    ("ordinary", "outliers", "heteroscedastic", "measurement")[
                        (i + 2 * j + k + level + rep) % 4
                    ]
                    if level
                    else "ordinary"
                )
                yield dict(
                    stage=stage,
                    panel="control" if stage == "control" else "synthetic",
                    family=family,
                    n=sizes[j],
                    p=widths[k],
                    noise=(0.0, 0.15, 0.50)[level],
                    strength=strength,
                    disturbance=kind,
                    rep=rep,
                    split=s,
                    proxies=stage != "control" and bool((i + j + level + rep) % 2),
                )
    for name, frame in frames.items():
        for split in range(3 if small else 5):
            yield dict(
                stage=stage,
                panel="real",
                family=name,
                n=3 * len(frame) // 4,
                p=frame.shape[1] - 1,
                noise=None,
                strength=None,
                disturbance=None,
                rep=0,
                split=split,
                proxies=False,
            )


def pool_id(job):
    return "_".join(str(job[k]) for k in ("stage", "family", "n", "p", "noise", "rep"))


@cache
def law(stage, family, strength):
    terms = LAWS[stage][family].copy()
    ref = np.random.default_rng(731458).uniform(0.5, 2, (6, 16384))

    def scale(expr):
        return np.std(sp.lambdify(VARIABLES, expr, "numpy")(*ref))

    sd = scale(sum(terms))
    if strength:
        for term in (e**2, -sp.log(f)):
            terms.append(sp.Float(float((0.1 if strength == 1 else 1.0) * sd / scale(term)), 17) * term)
    return terms, sp.lambdify(VARIABLES, sum(terms), "numpy"), scale(sum(terms))


def data(job, frames):
    stage, family, n, p = (job[k] for k in ("stage", "family", "n", "p"))
    noise = job["noise"]
    streams = np.random.SeedSequence(
        [905619, list(LAWS).index(stage), *family.encode(), n, p, int(100 * (noise or 0)), job["rep"]]
    ).spawn(4)
    rng, errors = map(np.random.default_rng, streams[:2])
    split = job["split"]
    seed = int(streams[3].generate_state(5)[split])
    proxies = set()
    if job["panel"] == "real":
        frame = frames[family]
        X, y, terms = frame[:, :-1], frame[:, -1], []
    else:
        X = rng.uniform(0.5, 2.0, size=(2 * n, p))
        if job["proxies"]:
            proxies = set(range(6, min(p, 16)))
            X[:, 6:16] = 0.75 * X[:, [0]] + 0.25 * X[:, 6:16]
        terms, fn, sd = law(stage, family, job["strength"])
        z = errors.standard_normal(len(X))
        kind = job["disturbance"]
        if kind == "outliers":
            z[errors.random(len(X)) < 0.03] *= 8
        if kind == "heteroscedastic":
            z *= X[:, 0] / np.sqrt(1.75)
        y = fn(*X[:, :6].T) + noise * sd * z if terms else z
        if kind == "measurement":
            X += errors.normal(0, 0.055, X.shape)
    order = np.random.default_rng(streams[2].spawn(5)[split]).permutation(len(X))
    tr, te = order[:n], order[n:]
    return X[tr], y[tr], X[te], y[te], seed, terms, proxies
