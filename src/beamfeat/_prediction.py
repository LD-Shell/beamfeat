"""Evaluation of fitted expressions on new rows, one row's worth at a time.

A fitted expression can be undefined on some rows of new data, such as the
logarithm of a negative value. These helpers find those rows and give every
other row exactly the value it would get if evaluated alone, so a
prediction never depends on what else is in the batch.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import lru_cache

import numpy as np

from beamfeat.expression import OPERATORS, Evaluator, Node

_DECIMAL_PREC = 60
_DECIMAL_EXP_LIMIT = 999999


def _prepare_decimal_affine(scaler, coef, intercept):
    with localcontext() as ctx:
        ctx.prec = _DECIMAL_PREC
        ctx.Emax = _DECIMAL_EXP_LIMIT
        ctx.Emin = -_DECIMAL_EXP_LIMIT
        b = Decimal.from_float(float(intercept))
        offset = b
        offset_mag = abs(b)
        slopes = []
        for center, scale, weight in zip(scaler.mean_, scaler.scale_, coef, strict=True):
            w = Decimal.from_float(float(weight))
            s = Decimal.from_float(float(scale))
            c = Decimal.from_float(float(center))
            slope = w / s
            shift = slope * c
            offset -= shift
            offset_mag += abs(shift)
            slopes.append(slope)
    return offset, offset_mag, slopes


def _prepare_fraction_affine(scaler, coef, intercept):
    offset = Fraction(float(intercept))
    slopes = []
    for center, scale, weight in zip(scaler.mean_, scaler.scale_, coef, strict=True):
        slope = Fraction(float(weight)) / Fraction(float(scale))
        offset -= slope * Fraction(float(center))
        slopes.append(slope)
    return offset, slopes


def _fraction_sum(row, offset, slopes):
    total = offset
    for value, slope in zip(row, slopes, strict=True):
        if not math.isfinite(value):
            return None
        if slope:
            total += Fraction(float(value)) * slope
    return total


def _decimal_bounds(row, offset, offset_mag, slopes, err_factor):
    with localcontext() as ctx:
        ctx.prec = _DECIMAL_PREC
        ctx.Emax = _DECIMAL_EXP_LIMIT
        ctx.Emin = -_DECIMAL_EXP_LIMIT
        total = offset
        mag = offset_mag
        for value, slope in zip(row, slopes, strict=True):
            if not math.isfinite(value):
                return None
            if slope:
                term = Decimal.from_float(float(value)) * slope
                total += term
                mag += abs(term)
        err = err_factor * mag
        return total, total - err, total + err


def _make_affine_evaluator(scaler, coef, intercept):
    """Build cached row evaluators returning an exact-rounding float or exact score."""
    dec_offset, dec_offset_mag, dec_slopes = _prepare_decimal_affine(scaler, coef, intercept)
    err_factor = Decimal(len(dec_slopes) + 3) * Decimal("1e-56")
    frac_state = None

    def exact_value(row):
        nonlocal frac_state
        if frac_state is None:
            frac_state = _prepare_fraction_affine(scaler, coef, intercept)
        return _fraction_sum(row, *frac_state)

    @lru_cache(maxsize=128)
    def as_float(row):
        try:
            bounds = _decimal_bounds(row, dec_offset, dec_offset_mag, dec_slopes, err_factor)
            if bounds is None:
                return np.nan
            _, lo_d, hi_d = bounds
            lo, hi = float(lo_d), float(hi_d)
            if lo == hi:
                return lo if math.isfinite(lo) else np.nan
            total = exact_value(row)
            return np.nan if total is None else float(total)
        except (ArithmeticError, ValueError):
            return np.nan

    @lru_cache(maxsize=128)
    def as_exact(row, *, allow_saturated=False):
        try:
            bounds = _decimal_bounds(row, dec_offset, dec_offset_mag, dec_slopes, err_factor)
            if bounds is None:
                return None
            total, lo_d, hi_d = bounds
            if allow_saturated and (lo_d > 750 or hi_d < -750):
                return total
            if hi_d - lo_d < Decimal("1e-12"):
                return total
            return exact_value(row)
        except (ArithmeticError, ValueError):
            return None

    return as_float, as_exact


def _retry_affine(matrix, scaler, model, indices, output):
    """Recover affine sums from finite features, rounding the final result once."""
    try:
        evaluate, _ = _make_affine_evaluator(scaler, model.coef_, model.intercept_)
    except (ArithmeticError, ValueError):
        output[indices] = np.nan
        return

    for i in indices:
        output[i] = evaluate(tuple(matrix[i]))


def _regression_output(matrix, scaler, model):
    """Keep the ordinary ridge prediction for every representable row."""
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        scaled = scaler.transform(matrix)
        retry = ~np.isfinite(scaled).all(axis=1)
        # sklearn validates the entire batch before multiplying by the weights.
        if retry.any():
            scaled[retry] = 0.0
        output = model.predict(scaled)
    retry |= ~np.isfinite(output)
    if retry.any():
        _retry_affine(matrix, scaler, model, np.flatnonzero(retry), output)
    return output


def _sigmoid_pair(score):
    if score > 750:
        return 0.0, 1.0
    if score < -750:
        return 1.0, 0.0
    z = float(score)
    if z >= 0.0:
        e = math.exp(-z)
        p1 = 1.0 / (1.0 + e)
        return e * p1, p1
    e = math.exp(z)
    p0 = 1.0 / (1.0 + e)
    return p0, e * p0


def _softmax_row(scores):
    if any(isinstance(s, Fraction) for s in scores):
        scores = [s if isinstance(s, Fraction) else Fraction(s) for s in scores]
    top = max(scores)
    weights = []
    for score in scores:
        diff = score - top
        weights.append(0.0 if diff < -750 else math.exp(float(diff)))
    total = sum(weights)
    return [w / total for w in weights]


def _retry_classifier_row(row, evaluators, classes, method):
    binary = len(evaluators) == 1
    if method == "decision_function":
        return evaluators[0][0](row) if binary else [ev[0](row) for ev in evaluators]
    scores = [ev[1](row, allow_saturated=binary) for ev in evaluators]
    if any(s is None for s in scores):
        return np.nan if method == "predict_proba" else None
    if method == "predict_proba":
        return _sigmoid_pair(scores[0]) if binary else _softmax_row(scores)
    if binary:
        return classes[1] if scores[0] > 0 else classes[0]
    best = max(range(len(scores)), key=lambda c: scores[c])
    return classes[best]


def _classifier_output(matrix, scaler, model, method, order=None):
    """Keep ordinary logistic predictions and isolate scaling/logit overflow per row.

    ``order`` lists the classes' positions as the training rows first show
    them: of classes with equal scores the first of these is predicted, where
    scikit-learn takes the first by name.
    """
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        scaled = scaler.transform(matrix)
        retry = ~np.isfinite(scaled).all(axis=1)
        if retry.any():
            scaled[retry] = 0.0
        output = getattr(model, method)(scaled)
        if method == "predict" and order is not None and not np.array_equal(order, np.sort(order)):
            scores = model.decision_function(scaled)
            if scores.ndim == 1:
                output[scores == 0] = model.classes_[order[0]]
            else:
                output = model.classes_[order[np.argmax(scores[:, order], axis=1)]]
    if method == "decision_function":
        bad = ~np.isfinite(output) if output.ndim == 1 else ~np.isfinite(output).all(axis=1)
        retry |= bad
    if not retry.any():
        return output
    coefs = np.atleast_2d(model.coef_)
    intercepts = np.atleast_1d(model.intercept_)
    evaluators = [
        _make_affine_evaluator(scaler, coefs[c], intercepts[c]) for c in range(coefs.shape[0])
    ]
    for i in np.flatnonzero(retry):
        value = _retry_classifier_row(tuple(matrix[i]), evaluators, model.classes_, method)
        if value is not None:
            output[i] = value
    return output


def _undefined_rows(node: Node, data: Mapping[str, np.ndarray], n_rows: int) -> np.ndarray:
    """Mask of the rows on which ``node`` or any subexpression is non-finite.

    Operators are elementwise, so a row is undefined here exactly when it
    would make the evaluation of ``node`` fail on its own. Underflow is the
    one failure this pass cannot see, since it leaves finite values behind;
    :func:`_evaluate_by_row` checks the remaining rows for it.
    """
    return _walk_undefined(node, data, n_rows)[1]


def _walk_undefined(
    current: Node, data: Mapping[str, np.ndarray], n_rows: int
) -> tuple[np.ndarray, np.ndarray]:
    """Values of ``current`` and its undefined-row mask, for :func:`_undefined_rows`.

    Module-level, not a closure that calls itself, which would be a
    reference cycle holding ``data`` until the garbage collector ran.
    """
    if current.is_leaf:
        values = np.asarray(data[str(current.column)], dtype=np.float64)
        return values, ~np.isfinite(values)
    operands, undefined = [], np.zeros(n_rows, dtype=bool)
    for child in current.children:
        values, child_undefined = _walk_undefined(child, data, n_rows)
        operands.append(values)
        undefined |= child_undefined
    if current.const is not None:
        operands.append(current.const)
    with np.errstate(all="ignore"):
        values = np.asarray(OPERATORS[current.op].fn(*operands), dtype=np.float64)
    return values, undefined | ~np.isfinite(values)


def _evaluate_by_row(node: Node, data: Mapping[str, np.ndarray], units, n_rows: int) -> np.ndarray:
    """Evaluate ``node`` on every row it is defined on, with NaN on the rest.

    Each defined row gets the value it would get if evaluated alone, so a
    prediction never depends on what else is in the batch. Rows found
    undefined by :func:`_undefined_rows` are set aside first; the rest are
    evaluated as blocks, and a block that still fails is halved until the
    failing rows are isolated.
    """
    result = np.full(n_rows, np.nan)
    rows = np.flatnonzero(~_undefined_rows(node, data, n_rows))
    pending = [rows] if len(rows) else []
    while pending:
        block = pending.pop()
        values = Evaluator(
            {name: column[block] for name, column in data.items()}, units=units
        ).transform_values(node)
        if values is not None:
            result[block] = values
        elif len(block) > 1:
            half = len(block) // 2
            pending.extend([block[:half], block[half:]])
    return result
