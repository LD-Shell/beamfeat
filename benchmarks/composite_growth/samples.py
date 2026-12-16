"""Independent panels and fixed-expression controls for the growth study."""

import subprocess
import tempfile
from pathlib import Path

import numpy as np

from beamfeat import combine, leaf, transform

HERE = Path(__file__).resolve().parent
LAWS = ("thermal", "decay", "attenuation", "offset", "bounded", "pressure", "smooth", "interaction")
REAL = ("city", "frets", "nuclear", "road", "cabbages", "urine")
MECHANISMS = ("strong", "weak", "decaying", "ratio", "difference", "power", "positive", "oscillation")
SETTINGS = ("balanced", "compact", "minimal", "C", "compact3")


def law(name, cols, lib=np):
    a, b, c, d = cols[:4]
    return {
        "thermal": lambda: a * lib.exp(0.5 / b),
        "decay": lambda: lib.exp(-a / (b + c)),
        "attenuation": lambda: lib.exp(a / (3 * lib.sqrt(b))),
        "offset": lambda: a / (b + c**2),
        "bounded": lambda: d * lib.sin(a / b),
        "pressure": lambda: d * (a / b) ** 2,
        "smooth": lambda: lib.log(1 + a * c) * b,
        "interaction": lambda: (a + b) * (d - c),
    }[name]()


def generate(name, rep):
    family = LAWS.index(name)
    rng = np.random.default_rng([147591, family, rep])
    n = (96, 384)[rep % 2]
    p = (6, 12)[rep // 2 % 2]
    condition = ("clean", "noise", "measurement")[rep // 4]

    def draw(count):
        X = rng.uniform(0.35, 1.65, size=(count, p))
        X[:, 4] = np.maximum(0.14, X[:, 1] + rng.normal(0, 0.13, count))
        if p > 6:
            X[:, 6:10] = X[:, :4] + rng.normal(0, 0.08, (count, 4))
        return X

    sd = np.std(law(name, draw(2048).T))

    def sample(shift):
        X = draw(n)
        if shift:
            if name in ("smooth", "interaction"):
                # Change a proxy alone. The underlying signal remains in range.
                X[:, 4] = rng.uniform(0.015, 0.14, n)
            else:
                X[:, 1] = rng.uniform(0.055, 0.28, n)
                X[:, 4] = np.maximum(0.015, X[:, 1] + rng.normal(0, 0.035, n))
                if p > 6:
                    X[:, 7] = np.maximum(0.025, X[:, 1] + rng.normal(0, 0.03, n))
        y = law(name, X.T)
        if condition == "measurement":
            X[:, :4] *= np.exp(rng.normal(0, 0.04, size=(n, 4)))
        if condition != "clean":
            y += rng.normal(0, 0.12 * sd, n)
        return X, y

    return sample(False), {"inside": sample(False), "tail": sample(True)}, condition


def load_real():
    with tempfile.TemporaryDirectory() as path:
        subprocess.run(["Rscript", "--vanilla", str(HERE / "real.R"), path], check=True)
        return {k: np.loadtxt(Path(path) / f"{k}.csv", delimiter=",", skiprows=1) for k in REAL}


def real_split(data, name, rep):
    M = data[name]
    rng = np.random.default_rng([654331, REAL.index(name), rep])
    count = round(0.2 * len(M))
    # Break tied values independently of the response.
    order = np.lexsort((rng.random(len(M)), M[:, 0]))
    if rep % 2:
        order = order[::-1]
    tail = order[:count]
    inside, train = np.split(rng.permutation(order[count:]), [count])
    assert len(np.unique(np.r_[train, inside, tail])) == len(M)

    def rows(indices):
        return M[indices, :-1], M[indices, -1]

    return rows(train), {"inside": rows(inside), "tail": rows(tail)}, "high" if rep % 2 else "low"


def null(rep):
    rng = np.random.default_rng([3547398, rep])
    x, y = rng.normal(size=(320, 5)), rng.normal(size=320)
    return (x[:160], y[:160]), {"inside": (x[160:], y[160:])}, "null"


def fixed_terms(name):
    a, b, c, d = [leaf("x" + str(i)) for i in range(4)]
    quotient = combine("div", a, b)
    term = {
        "strong": lambda: transform("exp_scaled", quotient, 0.5),
        "weak": lambda: transform("exp_scaled", quotient, 0.5),
        "decaying": lambda: transform("exp_scaled", quotient, -0.5),
        "ratio": lambda: quotient,
        "difference": lambda: combine("div", a, combine("sub", c, b)),
        "power": lambda: transform("pow", b, -2.0),
        "positive": lambda: combine("div", a, combine("add", c, transform("square", b))),
        "oscillation": lambda: transform("sin_scaled", quotient, 2.0),
    }[name]()
    return [d, term]


def mechanism(name, rep):
    """Identical training rows can arise under two different tail responses."""
    from beamfeat import Evaluator

    rng = np.random.default_rng([829731, MECHANISMS.index(name), rep])
    term = fixed_terms(name)[1]

    def draw(tail):
        X = rng.uniform(0.5, 1.5, size=(200, 4))
        X[:, 3] = rng.normal(size=len(X))
        if tail:
            X[:, 1] = rng.uniform(0.014, 0.13, len(X))
        if name == "difference":
            X[:, 2] = X[:, 1] + rng.uniform(0.002 if tail else 0.3, 0.04 if tail else 1.2, len(X))
        values = Evaluator({f"x{j}": x for j, x in enumerate(X.T)}).transform_values(term)
        return X, values

    X, u = draw(False)
    weight = (0.65 if name == "strong" else 0.035) / u.std()
    target = X[:, 3] + weight * u
    B, v = draw(True)
    lawful = B[:, 3] + weight * v
    # A saturated continuation matches every training target exactly too.
    plateau = B[:, 3] + weight * np.clip(v, u.min(), u.max())
    return (X, target), {"lawful": (B, lawful), "plateau": (B, plateau)}, "paired"
