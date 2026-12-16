"""Independent problems. No estimation code or benchmark outcomes here."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np
from settings import HERE
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, train_test_split

LAWS = {
    "development": ("cube_difference", "shifted_product", "wave_amplitude", "exp_contrast"),
    "validation": ("root_offset", "square_over_sum", "log_product_offset", "modulated_ratio"),
    "final": (
        "four_factors",
        "ratio_products",
        "angular",
        "log_energy",
        "wave_product",
        "exponential_wave",
        "shortfall",
        "reciprocal_root",
    ),
}
REAL = {
    "development": ("attitude", "Rubber"),
    "validation": ("stormer", "gilgais", "cloth"),
    "final": ("stackloss", "Cars93", "fgl", "attenu", "whiteside", "MathAchSchool", "nlschools"),
}
STAGES = (*LAWS, "controls")
GROUPED = {"nlschools", "attenu"}


def response(name, X, module=np):
    a, b, c, d = X[:4]
    functions = {
        "cube_difference": lambda: a**3 - b**3,
        "shifted_product": lambda: a * b / (c + 0.4),
        "wave_amplitude": lambda: b * module.sin(5 * a),
        "exp_contrast": lambda: module.exp((a - b) * c / 3),
        "root_offset": lambda: module.sqrt(a * b + c),
        "square_over_sum": lambda: a**2 / (b + c),
        "log_product_offset": lambda: module.log(a + b * c),
        "modulated_ratio": lambda: module.cos(4 * a) / (1 + b**2),
        "four_factors": lambda: a * b * c * d,
        "ratio_products": lambda: a * b / (c * d),
        "angular": lambda: module.atan((a - b) / c) if module is not np else np.arctan((a - b) / c),
        "log_energy": lambda: module.log(1 + a * a + b * b),
        "wave_product": lambda: module.sin(4 * a) * module.cos(3 * b),
        "exponential_wave": lambda: module.exp(module.cos(3 * a)),
        "shortfall": lambda: (module.Max(0, a - b) if module is not np else np.maximum(0, a - b)) ** 2,
        "reciprocal_root": lambda: 1 / module.sqrt(1 + a * b),
    }
    return functions[name]()


def cases(stage):
    if stage == "controls":
        return [("null", j) for j in range(120)] + [("near_constant", j) for j in range(12)]
    final = stage == "final"
    return [(law, j) for law in LAWS[stage] for j in range(12 if final else 6)] + [
        (name, j) for name in REAL[stage] for j in range(5 if final else 3)
    ]


def real_data(stage):
    if stage == "controls":
        return {}
    with tempfile.TemporaryDirectory() as path:
        subprocess.run(["Rscript", "--vanilla", str(HERE / "fresh.R"), stage, path], check=True)
        return {
            name: np.loadtxt(Path(path) / (name + ".csv"), delimiter=",", skiprows=1) for name in REAL[stage]
        }


def synthetic(stage, name, rep):
    if stage == "controls":
        rng = np.random.default_rng([24952, int(name == "null"), rep])
        n, p = 160, 6
        X = rng.normal(size=(2 * n, p))
        y = rng.normal(size=2 * n) if name == "null" else 2 + 1e-7 * X[:, 0]
        return X, y, dict(panel=name, condition=name)
    family = LAWS[stage].index(name)
    rng = np.random.default_rng([339214, STAGES.index(stage), family, rep])
    n = (96, 384, 1024)[rep % 3]
    p = (6, 48)[(rep // 3) % 2]
    noisy = rep >= 6 if stage == "final" else (family + rep) % 2 == 1
    X = rng.uniform(0.25, 2.25, size=(2 * n, p))
    if p > 6:
        X[:, 4:8] = X[:, :4] + rng.normal(0, 0.12, (2 * n, 4))
    y = response(name, X.T)
    condition = "clean"
    if noisy:
        calibration = rng.uniform(0.25, 2.25, size=(4, 10000))
        scale = response(name, calibration).std()
        e = rng.normal(size=len(y))
        condition = ("noise", "heteroscedastic", "outliers", "measurement")[(family + rep) % 4]
        if condition == "heteroscedastic":
            e *= X[:, 0] / 1.25
        if condition == "measurement":
            X[:, :4] += rng.normal(0, 0.055, (len(y), 4))
        if condition == "outliers":
            e[rng.uniform(size=len(y)) < 0.025] *= 6
        y += 0.20 * scale * e
    return X, y, dict(panel="synthetic", condition=condition)


def split(stage, name, rep, data):
    groups = None
    if name in REAL.get(stage, ()):
        state = 17345 + rep
        M = data[name]
        X, y = M[:, :-1], M[:, -1]
        if name in GROUPED:
            groups = X[:, 0]
            X = X[:, 1:]
            tr, te = next(GroupShuffleSplit(1, test_size=0.25, random_state=state).split(X, groups=groups))
        else:
            tr, te = train_test_split(np.arange(len(y)), test_size=0.25, random_state=state)
        info = dict(panel="real", condition="grouped" if groups is not None else "random")
    else:
        state = 7725 + rep
        X, y, info = synthetic(stage, name, rep)
        tr, te = np.split(np.arange(len(y)), 2)
    if groups is None:
        cv = list(KFold(3, shuffle=True, random_state=state).split(tr))
    else:
        assert not np.intersect1d(groups[tr], groups[te]).size
        cv = list(GroupKFold(3).split(tr, groups=groups[tr]))
        assert all(not np.intersect1d(groups[tr[a]], groups[tr[b]]).size for a, b in cv)
    assert not np.intersect1d(tr, te).size and np.var(y[te]) > 0
    return X[tr], y[tr], X[te], y[te], cv, dict(**info, state=state, n=len(tr), test_n=len(te), p=X.shape[1])
