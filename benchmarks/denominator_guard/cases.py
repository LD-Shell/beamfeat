"""Four laws that divide by an input column, under the three rules of guard.py.

Each case is fitted with the data, estimator settings and seed of a worked example. The guard
of 0.7.0 to 0.8.2 rules out the input column as a denominator in each. The same fits are
tests/test_estimators.py::TestInputColumnDenominators. Writes results/cases.json.

    python cases.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import constants

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import guard  # noqa: E402

from beamfeat import BeamFeatRegressor  # noqa: E402

warnings.filterwarnings("ignore")


def cases():
    rng = np.random.default_rng(303)
    V, R = rng.uniform(5, 50, 300), rng.uniform(10, 200, 300)
    P = V**2 / R * (1 + rng.normal(0, 0.005, 300))
    yield ("electrical power, P = V^2/R", "((V / R) * V)", pd.DataFrame({"V": V, "R": R}), P,
           dict(max_depth=2, beam_width=30, random_state=0))
    rng = np.random.default_rng(702)
    g = rng.uniform(0.01, 0.10, 300)
    yield ("doubling time, ln 2 / ln(1 + g)", "1/(g)", pd.DataFrame({"g": g}), np.log(2) / np.log(1 + g),
           dict(max_depth=1, beam_width=20, random_state=0))
    # Hydrogen's Balmer lines, n = 3 to 30, with 0.02% noise on the wavenumber (1/m).
    r_h = constants.Rydberg / (1 + constants.m_e / constants.m_p)
    rng = np.random.default_rng(3)
    n = np.arange(3, 31).astype(float)
    wavenumber = r_h * (1 / 4 - 1 / n**2) * (1 + rng.normal(0, 2e-4, len(n)))
    yield ("Balmer series, 1/n^2", "(1/(x0))^2", n.reshape(-1, 1), wavenumber,
           dict(max_depth=2, beam_width=40, random_state=0))
    # A Michaelis-Menten assay, Vmax = 1, Km = 2.7 mM; the target is the Lineweaver-Burk 1/v.
    rng = np.random.default_rng(0)
    S = rng.uniform(0.2, 30.0, 120)
    v = np.clip(S / (2.7 + S) + rng.normal(0, 0.02, 120), 1e-3, None)
    yield ("Lineweaver-Burk coordinate, 1/S", "1/(S)", pd.DataFrame({"S": S}), 1.0 / v,
           dict(max_depth=2, beam_width=40, random_state=0))


def main():
    rows = []
    for name, law, X, y, kw in cases():
        for arm in guard.ARMS:
            with guard.arm(arm):
                model = BeamFeatRegressor(**kw).fit(X, y)
            formulas = model.formulas()
            rows.append({"case": name, "law": law, "arm": arm, "formulas": formulas, "found": law in formulas,
                         "r2": float(model.score(X, y))})
            print(f"{arm:<8} {name:<36} found={law in formulas!s:<5} {formulas[:3]}", flush=True)
    (HERE / "results" / "cases.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
