"""Local chain-rule derivatives. Sampled slopes are never interval bounds."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from beamfeat.domain import _stats
from beamfeat.expression import OPERATORS


@dataclass(frozen=True)
class Sensitivity:
    """Absolute derivative maxima on reference rows and sampled boundaries.

    The SD columns multiply a slope by the reference input SD and divide
    by the training response SD. A missing value indicates no usable
    derivative or scale. Counts describe finite slopes only.
    """

    variable: str
    observed: float | None
    observed_sd: float | None
    reference_boundary: float | None
    reference_boundary_sd: float | None
    boundary: float | None
    boundary_sd: float | None
    observed_count: int
    reference_boundary_count: int
    boundary_count: int


def _slope(node, x, value):
    c = node.const
    scale = 1.0 if c is None else c
    if node.op in ("exp", "exp_scaled"):
        return scale * value
    if node.op in ("sin", "sin_scaled"):
        return scale * np.cos(scale * x)
    if node.op in ("cos", "cos_scaled"):
        return -scale * np.sin(scale * x)
    if node.op in ("reciprocal", "inv_shift"):
        return -(value**2)
    if node.op in ("log", "log_shift"):
        return 1 / (x if c is None else x + c)
    if node.op == "sqrt":
        return 0.5 / value
    if node.op == "abs":
        return np.where(x == 0, np.nan, np.sign(x))
    if node.op in ("square", "cube", "pow"):
        power = {"square": 2, "cube": 3}.get(node.op, c)
        return power * np.power(x, power - 1) if power else np.zeros_like(x)
    # Switches, categorical features and user operators have no
    # supported derivative. Never attach a plausible zero to a jump.
    return np.full_like(x, np.nan)


def _gradient(node, data):
    """Evaluate a tree and differentiate all occurrences of each input."""
    if node.is_leaf:
        x = data[node.column]
        return x, {node.column: np.ones_like(x)}
    x, left = _gradient(node.children[0], data)
    if len(node.children) == 1:
        values = OPERATORS[node.op].fn(x, *(() if node.const is None else (node.const,)))
        slope = _slope(node, x, values)
        return values, {k: slope * v for k, v in left.items()}
    y, right = _gradient(node.children[1], data)
    values = OPERATORS[node.op].fn(x, y)
    if node.op in ("add", "sub"):
        a, b = 1, 1 if node.op == "add" else -1
    elif node.op == "mul":
        a, b = y, x
    elif node.op == "div":
        a, b = 1 / y, -values / y
    else:
        a = b = np.nan
    gradient = {}
    for name in sorted(left.keys() | right.keys()):
        gradient[name] = (a * left[name] if name in left else 0) + (b * right[name] if name in right else 0)
    return values, gradient


def _boundary(columns, box):
    """Corners through five active inputs, axis endpoints at the midpoint above five."""
    if not columns or not set(columns).issubset(box):
        return {}
    ranges = [box[k] for k in columns]
    if len(columns) <= 5:
        points = np.array(sorted(set(product(*ranges))), dtype=float)
    else:
        center = np.array([lo * 0.5 + hi * 0.5 for lo, hi in ranges])
        points = np.tile(center, (2 * len(columns), 1))
        for j, span in enumerate(ranges):
            points[2 * j : 2 * j + 2, j] = span
    return dict(zip(columns, points.T, strict=True))


def _maxima(features, weights, data):
    if not data:
        return {}
    total = {}
    valid = np.ones(len(next(iter(data.values()))), dtype=bool)
    for term, weight in zip(features, weights, strict=True):
        values, grad = _gradient(term, data)
        valid &= np.isfinite(values)
        for k, slope in grad.items():
            total[k] = total.get(k, 0.0) + weight * slope
    result = {}
    for k, slope in total.items():
        usable = np.abs(slope[valid & np.isfinite(slope)])
        if len(usable):
            result[k] = (float(usable.max()), len(usable))
    return result


def sensitivities(features, weights, data, reference, box, target_scale):
    """Sum signed gradients before taking absolute values."""
    columns = sorted(set().union(*(term.columns() for term in features)))
    if not columns:
        return ()
    with np.errstate(all="ignore"):
        groups = [
            _maxima(features, weights, points)
            for points in (data, _boundary(columns, reference), _boundary(columns, box))
        ]
        rows = []
        for k in columns:
            sd = _stats(data.get(k))[1]
            fields, counts = [], []
            for group in groups:
                value, n = group.get(k, (None, 0))
                normalized = None
                if value is not None and sd and target_scale:
                    scaled = np.longdouble(value) * sd / target_scale
                    if np.isfinite(float(scaled)):
                        normalized = float(scaled)
                fields.extend([value, normalized])
                counts.append(n)
            rows.append(Sensitivity(k, *fields, *counts))
    return tuple(rows)
