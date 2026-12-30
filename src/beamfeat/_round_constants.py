"""Rounding a fitted equation's coefficients to simple values the data cannot tell them from."""

from __future__ import annotations

from fractions import Fraction

import numpy as np

# The values a coefficient can take, the simplest first: whole numbers up to
# 100 and fractions up to 10 with these denominators.
_SIMPLE = np.array([
    float(value)
    for value in sorted(
        {Fraction(p, q) for q in (1, 2, 3, 4, 5, 6, 8, 10) for p in range(1, 10 * q + 1)}
        | {Fraction(p) for p in range(1, 101)},
        key=lambda value: (value.denominator + value.numerator, value),
    )
])

# The equation is rounded only when each coefficient's uncertainty is within
# this share of it. Otherwise the ridge fit's shrinkage is worth more than
# simple values, and the least-squares refit would lose it.
_WIDEST = 0.1

# Most the rounding as a whole may raise the residual sum of squares, as a share.
_MAX_COST = 0.02

# Residual sums of squares below this share of the total are rounding error.
_RSS_FLOOR = 1e-12

# Relative differences below this are rounding error.
_ROUNDING = 128 * float(np.finfo(float).eps)


def _fit(design: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Least squares with heteroscedasticity-consistent errors: coefficients, errors, residual sum of squares.

    With an intercept in the last column the others are centred first, so a
    column far from zero keeps its precision. The errors are infinite when
    the columns do not determine the coefficients.
    """
    if design.shape[1] == 0:
        return np.empty(0), np.empty(0), float(target @ target)
    intercept = bool(np.all(design[:, -1] == 1.0))
    centre = np.append(design[:, :-1].mean(axis=0), 0.0) if intercept else np.zeros(design.shape[1])
    centred = design - centre
    scale = np.abs(centred).max(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    left, singular, right = np.linalg.svd(centred / scale, full_matrices=False)
    if singular[-1] <= singular[0] * max(design.shape) * np.finfo(float).eps:
        return np.zeros(len(scale)), np.full(len(scale), np.inf), float("inf")
    # Row j holds each target value's share in coefficient j.
    influence = (right.T / singular) @ left.T / scale[:, None]
    weights = influence @ target
    residual = target - centred @ weights
    if intercept:
        weights[-1] -= centre @ weights
        influence[-1] -= centre @ influence
    return weights, np.sqrt(influence**2 @ residual**2), float(residual @ residual)


def _simple_value(value: float, error: float, limit: float, intercept: bool, floor: float) -> float | None:
    """The simplest value within ``limit`` standard errors, or ``None``.

    Without noise the errors fall below rounding error, so a relative
    difference of that size counts as none, as does an intercept below
    ``floor``, rounding error at the target's scale.
    """
    if intercept and abs(value) <= max(limit * error, floor):
        return 0.0
    near = np.flatnonzero(np.abs(_SIMPLE - abs(value)) <= max(limit * error, _ROUNDING * abs(value)))
    return float(np.copysign(_SIMPLE[near[0]], value)) if near.size else None


def round_constants(matrix: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float] | None:
    """Coefficients and intercept with simple values where the data allow, or ``None`` when no constant changes.

    Nothing changes unless every coefficient is known to within a tenth, by
    ``sqrt(log(n))`` standard errors. Constants are then fixed one at a time,
    the intercept against zero first and then the closest call, and the
    others are refitted each time. A constant takes the simplest value within
    ``sqrt(log(n))`` standard errors, the point where BIC prefers one
    constant fewer, if the residual sum of squares stays within 2% of the
    least-squares fit's.
    """
    n_rows, n_terms = matrix.shape
    if n_rows <= n_terms + 2:
        return None
    design = np.column_stack([matrix, np.ones(n_rows)])
    limit = float(np.sqrt(np.log(n_rows)))
    centred = target - target.mean()
    floor = _ROUNDING * float(np.abs(target).max())
    with np.errstate(over="ignore"):
        total = float(centred @ centred)
    if not 0.0 < total < np.inf:
        return None
    values, errors, loss = _fit(design, target)
    if not np.isfinite(loss) or np.any(limit * errors[:-1] > _WIDEST * np.abs(values[:-1])):
        return None
    allowed = max(loss * (1.0 + _MAX_COST), _RSS_FLOOR * total)
    fixed: dict[int, float] = {}
    refused: set[int] = set()
    while True:
        free = [j for j in range(n_terms + 1) if j not in fixed]
        offset = design[:, list(fixed)] @ np.array(list(fixed.values())) if fixed else np.zeros(n_rows)
        values, errors, _ = _fit(design[:, free], target - offset)
        options = []
        for j, value, error in zip(free, values, errors):
            simple = None if j in refused else _simple_value(value, error, limit, j == n_terms, floor)
            if simple is not None:
                options.append((simple != 0.0, abs(value - simple) / max(error, 1e-300), j, simple))
        if not options:
            break
        _, _, j, simple = min(options)
        others = [k for k in free if k != j]
        if _fit(design[:, others], target - offset - simple * design[:, j])[2] <= allowed:
            fixed[j] = simple
        else:
            refused.add(j)
    if not fixed:
        return None
    constants = np.empty(n_terms + 1)
    constants[free] = values
    for j, value in fixed.items():
        constants[j] = value
    return constants[:-1], float(constants[-1])
