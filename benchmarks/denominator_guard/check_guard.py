"""Checks of the run-time switch in guard.py. Run: venv/bin/python -I -B check_guard.py"""
from __future__ import annotations

import sys
import warnings
import weakref
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import guard  # noqa: E402

from beamfeat import BeamFeatRegressor  # noqa: E402

warnings.simplefilter("ignore")
rng = np.random.default_rng(0)
checks = []


def check(name, ok):
    checks.append((name, bool(ok)))
    print(("holds         " if ok else "DOES NOT HOLD ") + name)


def v2r():
    r = np.random.default_rng(303)
    V, R = r.uniform(5, 50, 300), r.uniform(10, 200, 300)
    return pd.DataFrame({"V": V, "R": R}), V**2 / R * (1 + r.normal(0, 0.005, 300))


def fit_v2r(arm):
    X, y = v2r()
    with guard.arm(arm):
        m = BeamFeatRegressor(max_depth=2, beam_width=30, random_state=0).fit(X, y)
    return m.formulas(), float((m.coef_ / m.scaler_.scale_)[0])


# 1. The default arm is beamfeat's own predicate.
samples = [rng.uniform(10, 200, 150), rng.uniform(0.3, 30, 120), rng.normal(0, 1, 100),
           -rng.uniform(1, 5, 50), np.arange(3.0, 31.0), np.array([0.0, 1.0, 2.0])]
check("default arm: reciprocal predicate equals beamfeat's",
      all(guard._reciprocal_domain(s) == guard._ORIGINAL["reciprocal"](s) for s in samples))
check("default arm: division predicate equals beamfeat's",
      all(guard._div_domain(s, s) == guard._ORIGINAL["div"](s, s) for s in samples))

# 2. The fix: an input column needs the floor only; anything else keeps beamfeat's margin.
column = rng.uniform(10, 200, 150)
guard._LEAVES[id(column)] = weakref.ref(column)
copy = column.copy()
check("fix: a registered input column is recognised, a copy of it is not",
      guard.is_input_column(column) and not guard.is_input_column(copy))
with guard.arm("fix"):
    check("fix: an input column far from zero is allowed", guard._reciprocal_domain(column))
    check("fix: the same values as a computed denominator keep beamfeat's margin",
          guard._div_domain(copy, copy) == guard._CLEAR_OF_POLE(copy))
    near = rng.uniform(0.001, 1.0, 150)  # an input column within 1% of its range of zero
    guard._LEAVES[id(near)] = weakref.ref(near)
    check("fix: an input column within the floor of zero is ruled out", not guard._reciprocal_domain(near))
    crossing = rng.normal(0, 1, 150)
    guard._LEAVES[id(crossing)] = weakref.ref(crossing)
    check("fix: an input column that crosses zero is ruled out", not guard._reciprocal_domain(crossing))

# 3. The 0.6.x rule.
with guard.arm("none"):
    check("none: the reciprocal rules out an exact zero only",
          not guard._reciprocal_domain(np.array([0.0, 1.0])) and guard._reciprocal_domain(np.array([1e-9, 1.0])))
    check("none: division has no predicate", guard._div_domain(np.ones(3), np.array([0.0, 1.0, 2.0])))

# 4. Arms nest and restore.
with guard.arm("fix"):
    with guard.arm("none"):
        inner = guard._mode
    outer = guard._mode
check("arms restore the previous rule", inner == "none" and outer == "fix" and guard._mode == "default")
try:
    with guard.arm("off"):
        pass
    check("an unknown arm is refused", False)
except ValueError:
    check("an unknown arm is refused", True)

# 5. Real fits: the evaluator's leaves are recognised, and the arms give the expected equations.
before, _ = fit_v2r("default")
guard.calls.update(leaf=0, other=0)
fixed_formulas, coef = fit_v2r("fix")
check(f"fix: the fit's input columns reach the predicate as leaves ({guard.calls['leaf']} leaf calls, "
      f"{guard.calls['other']} others)", guard.calls["leaf"] > 0 and guard.calls["other"] > 0)
check(f"fix: V^2/R is found ({fixed_formulas}, coefficient {coef:.4f})",
      fixed_formulas == ["((V / R) * V)"] and abs(coef - 1.0016) < 1e-3)
after, _ = fit_v2r("default")
check(f"default: V^2/R is not found, as in beamfeat 0.8.2 ({before[:2]} ...)",
      "((V / R) * V)" not in before)
check("default: a fit after the other arms is unchanged", before == after)

# 6. The release harness's search memo keeps the rules apart: the rule acts inside the search.
import harness  # noqa: E402

X, y = v2r()
with harness.SearchMemo():
    with guard.arm("default"):
        memo_default = BeamFeatRegressor(max_depth=2, beam_width=30, random_state=0).fit(X, y).formulas()
    with guard.arm("fix"):
        memo_fix = BeamFeatRegressor(max_depth=2, beam_width=30, random_state=0).fit(X, y).formulas()
check(f"memo: a fit under fix after one under default gets its own search ({memo_fix})",
      memo_default == before and memo_fix == fixed_formulas)

broken = [name for name, ok in checks if not ok]
print(f"\n{len(checks) - len(broken)} of {len(checks)} checks hold")
sys.exit(1 if broken else 0)
