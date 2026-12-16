"""Prespecified operating domains and independent data for the growth comparison."""

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LAWS = ("saturation", "damped", "activation", "cooling", "dependent", "resonance", "power", "coupled")
REAL = ("city", "frets", "nuclear", "road", "cabbages", "urine")
SETTINGS = ("trig3", "balanced", "compact", "minimal")
RULES = ("original", "composition", "interval", "combined")
CLIP = {"saturation": (0, 1), "damped": (-1, 1), "cooling": (0, 1), "coupled": (-1, 1)}


def law(name, cols, lib=np):
    a, b, c, d = cols[:4]
    return {
        "saturation": lambda: a / (a + b),
        "damped": lambda: lib.exp(-0.7 * b) * lib.cos(2.4 * a),
        "activation": lambda: c * lib.exp(a / (b + d / 10)),
        "cooling": lambda: lib.exp(-(a * c) / b),
        "dependent": lambda: a / (1 + b * b - b),
        "resonance": lambda: d / lib.cos(0.92 * b),
        "power": lambda: ((a + c) / b) ** 1.5,
        "coupled": lambda: lib.cos(2.3 * a / b) * lib.sin(c * d),
    }[name]()


def synthetic(name, seed):
    rng = np.random.default_rng([730903, LAWS.index(name), seed])
    n = (96, 384)[seed % 2]
    noisy = seed >= 6
    upper = name in ("resonance", "damped", "dependent")
    # Known operating limits. No empirical maxima or responses enter them.
    limits = [(0.25, 1.4), (0.055, 1.66), (0.6, 1.6), (0.4, 1.4), (0.02, 1.9), (0.2, 2.0)]
    bounds = {f"x{j}": pair for j, pair in enumerate(limits)}

    def draw(shift):
        X = rng.uniform(*np.array(limits).T, size=(n, len(limits)))
        low, high = ((1.48, 1.66) if upper else (0.055, 0.28)) if shift else (0.35, 1.35)
        X[:, 1] = rng.uniform(low, high, n)
        X[:, 4] = np.clip(X[:, 1] + rng.normal(0, 0.09, n), 0.02, 1.9)
        return X, law(name, X.T)

    train = draw(False)
    sigma = 0.1 * train[1].std() if noisy else 0.0

    def measured(pair):
        X, y = pair
        return X, y + rng.normal(0, sigma, n) if noisy else y

    return measured(train), {"inside": measured(draw(False)), "tail": measured(draw(True))}, bounds, noisy


def null(seed):
    rng = np.random.default_rng([2263071, seed])
    X, y = rng.uniform(0.25, 1.75, (320, 5)), rng.normal(size=320)
    return (X[:160], y[:160]), {"inside": (X[160:], y[160:])}, {f"x{i}": (0.2, 1.8) for i in range(5)}, True


def tasks():
    for panel, names, repeats, settings in [
        ("synthetic", LAWS, 12, SETTINGS),
        ("real", REAL, 6, SETTINGS),
        ("null", ["noise"], 80, ["balanced"]),
    ]:
        for name in names:
            for seed in range(repeats):
                for setting in settings:
                    yield panel, name, seed, setting
