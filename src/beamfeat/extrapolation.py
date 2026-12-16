"""Optional controls for regression outside a model's working range."""

from __future__ import annotations

import math
import numbers
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np

from beamfeat._prediction import _evaluate_by_row, _regression_output
from beamfeat.domain import _TRIG, _bounds
from beamfeat.expression import Evaluator

__all__ = ["ExtrapolationPolicy", "ExtrapolationReport", "GrowthPenalty"]

Bounds = Mapping[str, tuple[float, float]]


@dataclass(frozen=True)
class ExtrapolationPolicy:
    """Action for a fitted regressor on new rows.

    Without explicit limits, use the estimator's existing feature warning.
    Supplying limits replaces that trigger with the union of the specified
    tests. Intervals are closed. Undefined predictions always count as
    flagged. Clipping requires an explicit output interval alone.

    Args:
        mode: Warn and keep the equation, raise an error, mask flagged
            predictions with NaN, or clip finite outputs to physical limits.
        input_bounds: Permitted ranges of named inputs, in their original units.
        output_bounds: Permitted range of the response.
        max_exponent_shift: Maximum increase in any individual signed
            exponential argument above its own observed maximum at fit.
    """

    mode: Literal["warn", "raise", "mask", "clip"] = "warn"
    input_bounds: Bounds | None = None
    output_bounds: tuple[float, float] | None = None
    max_exponent_shift: float | None = None


@dataclass(frozen=True)
class GrowthPenalty:
    """Experimental R² costs for the forward step on screened terms.

    Args:
        composition: Cost per term containing a nested exponential of a
            ratio, inverse power or trigonometric function, or a divisor
            containing a trigonometric function.
        interval: Maximum cost for an excursion on the supplied input box.
            Requires the display extra and bounds for all candidate inputs.
        bounds: Continuous operating ranges known before fitting. Never
            infer these from validation or test rows.
    """

    composition: float = 0.0
    interval: float = 0.0
    bounds: Bounds | None = None


@dataclass(frozen=True, eq=False)
class ExtrapolationReport:
    """Per-row predictions and flags before applying a policy.

    All arrays follow the input order. The raw prediction is NaN where
    evaluation failed. Exponent shift is the largest positive increase
    over each exponential's training maximum, or zero without growth.
    The report keeps the policy used for this batch, even if the
    estimator's settings change later.
    """

    raw: np.ndarray
    flagged: np.ndarray
    undefined: np.ndarray
    feature_warning: np.ndarray
    outside_input: np.ndarray
    outside_output: np.ndarray
    exponent_shift: np.ndarray
    above_budget: np.ndarray
    policy: ExtrapolationPolicy = ExtrapolationPolicy()

    @property
    def clipped(self) -> np.ndarray:
        """Rows where clipping would change a finite prediction."""
        if self.policy.mode == "clip":
            return self.outside_output
        return np.zeros_like(self.outside_output)

    @property
    def n_clipped(self) -> int:
        """Number of predictions that clipping would change."""
        return int(np.count_nonzero(self.clipped))

    @property
    def clipped_fraction(self) -> float:
        """Fraction of all input rows that clipping would change."""
        return self.n_clipped / len(self.raw)


def _nonnegative(name, value):
    if (
        not isinstance(value, numbers.Real)
        or isinstance(value, bool)
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{name} must be finite and non-negative")


def _policy(value, names):
    if isinstance(value, str):
        value = ExtrapolationPolicy(value)
    if not isinstance(value, ExtrapolationPolicy) or value.mode not in ("warn", "raise", "mask", "clip"):
        raise ValueError("extrapolation must be 'warn', 'raise', 'mask' or an ExtrapolationPolicy")
    box = _bounds(value.input_bounds, names)
    limits = value.output_bounds
    if limits is not None:
        try:
            limits = _bounds({"output": limits}, ["output"])["output"]
        except ValueError as e:
            raise ValueError("output_bounds must be an ordered pair of finite numbers") from e
    if value.mode == "clip" and (limits is None or box or value.max_exponent_shift is not None):
        raise ValueError("clip requires output_bounds alone")
    if value.max_exponent_shift is not None:
        _nonnegative("max_exponent_shift", value.max_exponent_shift)
    return ExtrapolationPolicy(value.mode, box or None, limits, value.max_exponent_shift)


def _is_default_policy(policy: ExtrapolationPolicy) -> bool:
    return (
        policy.mode == "warn"
        and policy.input_bounds is None
        and policy.output_bounds is None
        and policy.max_exponent_shift is None
    )


def _validate_penalty(value, names, selector, parsimony):
    if value is None:
        return
    if not isinstance(value, GrowthPenalty):
        raise ValueError("growth_penalty must be a GrowthPenalty or None")
    _nonnegative("composition", value.composition)
    _nonnegative("interval", value.interval)
    if not math.isfinite(value.composition + value.interval):
        raise ValueError("combined growth penalty must be finite")
    if (value.composition or value.interval) and (selector is None or parsimony != "forward"):
        raise ValueError("growth_penalty requires a selector and forward parsimony")
    if value.interval:
        from beamfeat._interval import Domain

        if set(_bounds(value.bounds, names)) != set(names):
            raise ValueError("interval penalty requires bounds for all inputs")
        Domain(value.bounds)
    elif value.bounds is not None:
        raise ValueError("growth_penalty bounds require a positive interval cost")


def _walk(node):
    yield node
    for child in node.children:
        yield from _walk(child)


def _divides(node):
    return node.op in ("div", "reciprocal", "inv_shift") or (node.op == "pow" and node.const < 0)


def _patterns(term):
    flags = []
    for part in _walk(term):
        if part.op in ("exp", "exp_scaled"):
            args = list(_walk(part.children[0]))
            if any(_divides(child) for child in args):
                flags.append("exponential of ratio")
            if any(child.op in _TRIG for child in args):
                flags.append("exponential of trigonometric expression")
        if _divides(part) and any(child.op in _TRIG for child in _walk(part.children[-1])):
            flags.append("trigonometric divisor")
    return tuple(dict.fromkeys(flags))


def _interval_fraction(domain, term, observed):
    status, span = domain.enclose(term)
    if status == "violation":
        return 1.0
    if span is None:
        return None
    lo, hi = float(np.min(observed)), float(np.max(observed))
    gap = max(0.0, lo - float(span.a), float(span.b) - hi)
    if gap == 0:
        return 0.0
    if not math.isfinite(gap):
        return 1.0
    return 1.0 / (1.0 + (hi - lo) / gap)


def _growth_costs(config, nodes, eligible, matrix):
    domain = None
    if config.interval:
        from beamfeat._interval import Domain

        domain = Domain(config.bounds)
    costs = np.zeros(len(nodes))
    details = []
    for j in eligible:
        term = nodes[j]
        patterns = _patterns(term)
        fraction = _interval_fraction(domain, term, matrix[:, j]) if domain else None
        costs[j] = (config.composition if patterns else 0.0) + config.interval * (fraction or 0.0)
        details.append(
            dict(index=j, term=term.name, patterns=patterns, interval_fraction=fraction, cost=costs[j])
        )
    return costs, details


def _exponentials(terms):
    return tuple(dict.fromkeys(p for t in terms for p in _walk(t) if p.op in ("exp", "exp_scaled")))


def _arguments(nodes, X, names):
    if not nodes:
        return
    data = dict(zip(names, X.T, strict=True))
    evaluator = Evaluator(data)
    for node in nodes:
        arg = node.children[0]
        values = evaluator.transform_values(arg)
        if values is None:
            values = _evaluate_by_row(arg, data, None, len(X))
        yield values * (1.0 if node.const is None else node.const)


def _training_maxima(terms, X, names):
    nodes = _exponentials(terms)
    return tuple(float(np.max(v)) for v in _arguments(nodes, X, names))


def _outside(values, limits):
    return (values < limits[0]) | (values > limits[1])


def _row_report(model, X, names, policy):
    matrix = model._apply(X, warn=False)
    n = len(X)
    warning = np.zeros(n, bool)
    if model.model_ is None:
        raw = np.full(n, model.intercept_, dtype=float)
    else:
        defined = np.isfinite(matrix).all(axis=1)
        safe = matrix if defined.all() else np.where(defined[:, None], matrix, model.scaler_.mean_)
        raw = _regression_output(safe, model.scaler_, model.model_)
        raw[~defined] = np.nan
        distances = model._feature_excursions(matrix)
        if distances is not None:
            warning = np.any(distances[0] > distances[1], axis=1)
    failed = ~np.isfinite(raw)
    inputs = np.zeros(n, bool)
    for j, name in enumerate(names):
        if policy.input_bounds and name in policy.input_bounds:
            inputs |= _outside(X[:, j], policy.input_bounds[name])
    outputs = np.zeros(n, bool)
    if policy.output_bounds:
        outputs = ~failed & _outside(raw, policy.output_bounds)
    shift = np.zeros(n)
    maxima = getattr(model, "exponent_maxima_", None)
    nodes = _exponentials(model.features_)
    if nodes and maxima is None:
        if policy.max_exponent_shift is not None:
            raise ValueError("Refit to use max_exponent_shift with this saved model")
        shift.fill(np.nan)
    elif nodes:
        with np.errstate(all="ignore"):
            for v, high in zip(_arguments(nodes, X, names), maxima, strict=True):
                # Ignore undefined arguments so another exponential's finite shift stays visible.
                shift = np.fmax(shift, v - high)
    budget = policy.max_exponent_shift
    above = np.zeros(n, bool) if budget is None else shift > budget
    explicit = policy.input_bounds or policy.output_bounds or budget is not None
    flagged = failed | ((inputs | outputs | above) if explicit else warning)
    return ExtrapolationReport(raw, flagged, failed, warning, inputs, outputs, shift, above, policy)


def _apply_policy(report):
    from beamfeat._base import ExtrapolationWarning

    n = int(report.flagged.sum())
    if not n:
        return report.raw
    policy = report.policy
    msg = f"beamfeat: {n} of {len(report.raw)} rows flagged by the extrapolation policy"
    if report.undefined.any():
        msg += f", including {int(report.undefined.sum())} undefined predictions"
    if policy.mode == "raise":
        raise ValueError(msg)
    if policy.mode == "mask":
        return np.where(report.flagged, np.nan, report.raw)
    if policy.mode == "clip":
        if report.undefined.any():
            warnings.warn(msg, ExtrapolationWarning, stacklevel=3)
        return np.clip(report.raw, *policy.output_bounds)
    warnings.warn(msg, ExtrapolationWarning, stacklevel=3)
    return report.raw
