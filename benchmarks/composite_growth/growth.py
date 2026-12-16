"""Training-only stress probes and row-local explanations for fitted regressions.

Research code for numerical arrays or named numerical data frames.
The fitted equation, screen and public predict method remain untouched.
"""

from __future__ import annotations

import warnings
from itertools import product

import numpy as np

from beamfeat.expression import OPERATORS

LIMIT = 4.0


def walk(node):
    yield node
    for child in node.children:
        yield from walk(child)


def divisors(node):
    """Use full-precision nodes and shifts for grouping, never rendered text."""
    for part in walk(node):
        if part.op in ("div", "reciprocal"):
            yield part.children[-1], 0.0
        elif part.op == "inv_shift":
            yield part.children[0], part.const
        elif part.op == "pow" and part.const < 0:
            yield part.children[0], 0.0


def exponents(node):
    for part in walk(node):
        if part.op in ("exp", "exp_scaled"):
            yield part.children[0], 1.0 if part.const is None else part.const


def nested_ratio(node):
    return any(any(divisors(arg)) for arg, _ in exponents(node))


def _values(node, data):
    if node.is_leaf:
        return data[node.column]
    args = [_values(child, data) for child in node.children]
    if node.const is not None:
        args.append(node.const)
    return OPERATORS[node.op].fn(*args)


def _columns(X, names=None):
    if names is None:
        names = [f"x{k}" for k in range(X.shape[1])]
    return dict(zip(names, X.T, strict=True))


def _names(model, *arrays):
    names = model._input_names(None, model.n_features_in_)
    if hasattr(model, "feature_names_in_"):
        for frame in arrays:
            if hasattr(frame, "columns") and list(frame.columns) != names:
                raise ValueError("Use the original training column names and order")
    return names


def _anchors(node, data, n):
    ids = set(np.linspace(0, n - 1, min(256, n), dtype=int))
    for key in sorted(node.columns()):
        ids.update([int(data[key].argmin()), int(data[key].argmax())])
    for arg, shift in divisors(node):
        ids.add(int(np.argmin(np.abs(_values(arg, data) + shift))))
    return sorted(ids)


def excess(values, low, high):
    return np.maximum(0.0, np.maximum(low - values, values - high))


def _probe(node, X, data, low, high):
    ids = _anchors(node, data, len(X))
    steps = np.r_[np.arange(-8, 0), np.arange(1, 9)] / 80
    subset = {key: data[key][ids, None] for key in sorted(node.columns())}
    worst = 0.0
    for key, center in subset.items():
        delta = steps * np.ptp(data[key])
        if not delta.any():
            continue
        # Alter the input itself, including repeated occurrences in the tree.
        trial = {**subset, key: center + delta}
        try:
            with np.errstate(all="ignore", over="raise"):
                result = _values(node, trial)
        except FloatingPointError:
            return np.inf
        finite = result[np.isfinite(result)]
        if len(finite):
            worst = max(worst, float(np.max(excess(finite, low, high))))
    return worst


def stress(model, X, sd):
    """Largest weighted term excursion per training-response SD."""
    data = _columns(X)
    if not model.features_:
        return np.empty(0)
    with np.errstate(all="ignore"):
        return np.array(
            [
                _probe(term, X, data, lo, hi) * abs(w) / scale / sd if w else 0.0
                for term, (lo, hi), w, scale in zip(
                    model.features_, model.feature_ranges_, model.coef_, model.scaler_.scale_, strict=True
                )
            ]
        )


def evaluate(model, X):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model._apply(X)


def alarms(model, matrix, pred, low, high, sd):
    """Return the existing warning mask, target alarm and contribution excess."""
    finite = np.isfinite(pred)
    with np.errstate(all="ignore"):
        alarm = finite & (excess(pred, low, high) > LIMIT * sd)
        if not model.features_:
            return np.zeros(len(pred), bool), alarm, np.zeros_like(matrix)
        lo, hi = model.feature_ranges_.T
        width = np.where(hi > lo, hi - lo, np.inf)
        gap = excess(matrix, lo, hi)
        warn = np.any(gap / width > model._extrapolation_limits(len(lo)), axis=1)
        growth = gap * np.abs(model.coef_) / model.scaler_.scale_ / sd
    return warn, alarm, growth


def _trace(term, training, test, i, cache=None):
    if cache is None:
        cache = {}
    result = {}
    nearest, largest = np.inf, -np.inf
    with np.errstate(all="ignore"):
        for arg, shift in divisors(term):
            key = ("divide", arg, shift)
            if key not in cache:
                minimum = float(np.min(np.abs(_values(arg, training) + shift)))
                cache[key] = minimum, _values(arg, test)
            minimum, values = cache[key]
            now = float(values[i] + shift)
            if minimum > 0 and abs(now) / minimum < nearest:
                nearest = abs(now) / minimum
                result.update(divisor=arg.name, shift=shift, train_min_abs=minimum, value=now, ratio=nearest)
        for arg, factor in exponents(term):
            key = ("exp", arg, factor)
            if key not in cache:
                upper = float(np.max(_values(arg, training) * factor))
                cache[key] = upper, _values(arg, test)
            upper, values = cache[key]
            current = float(values[i] * factor)
            if np.isfinite(current) and current - upper > largest:
                largest = current - upper
                result.update(
                    exponent=arg.name,
                    factor=factor,
                    train_max_argument=upper,
                    argument=current,
                    argument_increase=largest,
                )
    return result


def diagnose(model, X_train, y_train, X_new):
    """Explain outlying predictions without changing them or using any new labels.

    Supply the numerical arrays used to fit this model, in the original
    column order. Returns one record per flagged row. Exact domain failures
    have no finite weighted contribution to attribute.
    """
    names = _names(model, X_train, X_new)
    X, y, query = (np.asarray(a, dtype=float) for a in (X_train, y_train, X_new))
    if (
        X.ndim != 2
        or query.ndim != 2
        or len(X) == 0
        or len(query) == 0
        or y.shape != (len(X),)
        or X.shape[1] != query.shape[1]
        or X.shape[1] != model.n_features_in_
        or not np.isfinite(y).all()
        or not np.isfinite(X).all()
        or not np.isfinite(query).all()
    ):
        raise ValueError("Expected finite training X, y and unlabelled rows with matching columns")
    sd = float(np.std(y))
    if not 0 < sd < np.inf:
        raise ValueError("A positive, finite reference response scale is required")
    train = evaluate(model, X)
    if model.features_:
        ranges = np.column_stack([train.min(axis=0), train.max(axis=0)])
        if not np.allclose(ranges, model.feature_ranges_, rtol=1e-12, atol=0):
            raise ValueError("Reference feature ranges differ from the fitted model")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # Use the base implementation even with a wrapper that replaces NaNs.
        from beamfeat import BeamFeatRegressor

        pred = BeamFeatRegressor.predict(model, query)
    matrix = evaluate(model, query)
    warn, alarm, growth = alarms(model, matrix, pred, y.min(), y.max(), sd)
    training, test, cache = _columns(X, names), _columns(query, names), {}
    result = []
    for i in np.flatnonzero(warn | alarm | ~np.isfinite(pred)):
        item = dict(
            row=int(i),
            prediction=float(pred[i]) if np.isfinite(pred[i]) else None,
            feature_warning=bool(warn[i]),
            output_alarm=bool(alarm[i]),
        )
        if not np.isfinite(pred[i]):
            item["undefined"] = [m.name for m, z in zip(model.features_, matrix[i]) if not np.isfinite(z)]
        elif growth.shape[1] and np.max(growth[i]) > 0:
            j = int(np.argmax(growth[i]))
            term = model.features_[j]
            item.update(feature=term.name, excursion_sd=float(growth[i, j]))
            item.update(_trace(term, training, test, i, cache))
        result.append(item)
    return result


def inspect_box(model, X_train, y_train, bounds):
    """Audit a proposed continuous input box without extrapolating the target.

    Requires the display extra and complete input bounds for a
    numerical regression. A bound on an exponential argument may be loose.
    Report actual evaluations separately. Never infer support from training
    extrema or assume that untested points behave like the probes.
    """
    from beamfeat._interval import CLEAR, Domain

    X = np.asarray(X_train, dtype=float)
    names = _names(model, X_train)
    if not isinstance(bounds, dict) or set(bounds) != set(names):
        raise ValueError("Supply one continuous interval per numerical input")
    report = model.domain_report(X_train, bounds=bounds)
    box = Domain(bounds)
    args = dict.fromkeys(exp for term in model.features_ for exp in exponents(term))
    ranges = []
    for arg, factor in args:
        status, span = box.range(arg)
        entry = dict(argument=arg.name, factor=factor, status=status, lower=None, upper=None)
        if status == CLEAR:
            interval = span * factor
            entry.update(lower=float(interval.a), upper=float(interval.b))
        with np.errstate(all="ignore"):
            entry["train_max"] = float(np.max(_values(arg, _columns(X, names)) * factor))
        ranges.append(entry)
    # Avoid a full Cartesian product in many dimensions. A feature's
    # corners fix every other coordinate at the box midpoint.
    center = [float(bounds[k][0]) * 0.5 + float(bounds[k][1]) * 0.5 for k in names]
    points = {tuple(center)}
    positions = {k: j for j, k in enumerate(names)}
    groups = {tuple(sorted(term.columns())) for term in model.features_}
    for group in sorted(groups):
        subsets = [group] if len(group) <= 5 else [(k,) for k in group]
        for subset in subsets:
            for values in product(*(bounds[name] for name in subset)):
                point = center.copy()
                for name, value in zip(subset, values, strict=True):
                    point[positions[name]] = float(value)
                points.add(tuple(point))
    probe = np.asarray(sorted(points))
    findings = diagnose(model, X, y_train, probe)
    for finding in findings:
        finding["point"] = probe[finding["row"]].tolist()
    return dict(domain=report.status, arguments=ranges, probes=len(probe), flagged=findings)
