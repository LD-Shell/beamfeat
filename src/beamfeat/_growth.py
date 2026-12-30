"""Diagnostics of the original, unsimplified regression calculation."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from beamfeat._sensitivity import Sensitivity, _scale_ratio, sensitivities
from beamfeat.extrapolation import _exponentials, _patterns

Span = tuple[float, float]


@dataclass(frozen=True)
class ExponentRange:
    """Signed argument of a particular exponential, including its fitted scale."""

    expression: str
    factor: float
    training_max: float | None
    observed_max: float | None
    reference_box: Span | None
    bounds: Span | None
    increase: float | None
    upper_by_input: tuple[tuple[str, float | None], ...]
    overflow_possible: bool | None

    @property
    def largest_extension(self) -> str | None:
        """Single input giving the largest increase of the upper enclosure.

        Leave ties, missing ranges and changes requiring joint movement
        unattributed. This comparison cannot establish causation.
        """
        if self.reference_box is None or not self.upper_by_input:
            return None
        if any(upper is None for _, upper in self.upper_by_input):
            return None
        highest = max(upper for _, upper in self.upper_by_input)
        winners = [k for k, upper in self.upper_by_input if upper == highest]
        return winners[0] if highest > self.reference_box[1] and len(winners) == 1 else None


@dataclass(frozen=True)
class TermGrowth:
    """Ranges of a coefficient-weighted, centered term in target units."""

    feature: str
    patterns: tuple[str, ...]
    observed: Span | None
    reference_box: Span | None
    bounds: Span | None
    excursion_sd: float | None
    exponents: tuple[ExponentRange, ...]
    sensitivities: tuple[Sensitivity, ...]


@dataclass(frozen=True)
class GrowthReport:
    """Term and sum enclosures and local derivatives before any output policy."""

    terms: tuple[TermGrowth, ...]
    prediction_bounds: Span | None
    sensitivities: tuple[Sensitivity, ...]

    def __str__(self):
        lines = []
        for term in self.terms:
            if term.patterns:
                lines.append(f"{term.feature}  ({', '.join(term.patterns)})")
            for e in term.exponents:
                line = f"  {e.expression}"
                if e.training_max is not None:
                    line += f"  training argument max {e.training_max:.6g}"
                if e.bounds is not None:
                    line += f"  argument upper bound {e.bounds[1]:.6g}"
                if e.increase is not None:
                    line += f"  change from training max {e.increase:+.6g}"
                if e.largest_extension is not None:
                    line += f"  largest one-input extension {e.largest_extension}"
                if e.overflow_possible:
                    line += "  possible exponential overflow"
                lines.append(line)
        excursions = [(t.excursion_sd, t.feature) for t in self.terms if t.excursion_sd is not None]
        if excursions and max(excursions)[0] > 0:
            size, feature = max(excursions)
            lines.append(f"Largest enclosed term excursion  {feature}  {size:.6g} target SD")
        if self.prediction_bounds is not None:
            lo, hi = self.prediction_bounds
            lines.append(f"Prediction enclosure before policy  [{lo:.6g}, {hi:.6g}]")
        slopes = [(s.boundary_sd, s.variable) for s in self.sensitivities if s.boundary_sd is not None]
        if slopes:
            value, name = max(slopes)
            lines.append(f"Largest sampled boundary sensitivity in SD units  {name}  {value:.6g}")
        return "\n".join(lines)


def _endpoints(interval):
    if interval is None:
        return None
    lo, hi = float(interval.a), float(interval.b)
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return None
    return lo, hi


def _enclosure(domain, term):
    return domain.enclose(term)[1] if domain is not None else None


def _signed(domain, arg, factor):
    span = _enclosure(domain, arg)
    return _endpoints(span * factor) if span is not None else None


def _changes(arg, factor, reference, target):
    if reference is None or target is None:
        return ()
    from beamfeat._interval import Domain

    changes = []
    for name in sorted(arg.columns()):
        if name in target.box and reference.box[name] != target.box[name]:
            trial = Domain({**reference.box, name: target.box[name]})
            span = _signed(trial, arg, factor)
            changes.append((name, None if span is None else span[1]))
    return tuple(changes)


def _exponent(node, maximum, evaluator, reference, target):
    arg = node.children[0]
    factor = node.const if node.const is not None else 1.0
    values = evaluator.transform_values(arg) if evaluator is not None else None
    observed = float(np.max(values * factor)) if values is not None else None
    if observed is not None and not math.isfinite(observed):
        observed = None
    bound = _signed(target, arg, factor)
    increase = None if bound is None or maximum is None else bound[1] - maximum
    overflow = None if bound is None else bound[1] >= math.log(np.finfo(float).max)
    return ExponentRange(
        node.name,
        factor,
        maximum,
        observed,
        _signed(reference, arg, factor),
        bound,
        increase,
        _changes(arg, factor, reference, target),
        overflow,
    )


def _weighted(domain, term, center, scale, weight):
    span = _enclosure(domain, term)
    if span is None:
        return None
    return ((span - float(center)) / float(scale)) * float(weight)


def _observed(evaluator, term, center, scale, weight):
    if evaluator is None:
        return None
    values = evaluator.transform_values(term)
    if values is None:
        return None
    contribution = (values - center) / scale * weight
    if not np.all(np.isfinite(contribution)):
        return None
    return float(contribution.min()), float(contribution.max())


def _diff_over_scale(a: float, b: float, scale: float) -> float | None:
    diff = a - b
    if math.isfinite(diff):
        return 0.0 if diff <= 0.0 else _scale_ratio(diff, 1.0, scale)
    half = a * 0.5 - b * 0.5
    return 0.0 if half <= 0.0 else _scale_ratio(half, 2.0, scale)


def _excursion(observed, span, scale):
    if observed is None or span is None or not (scale and math.isfinite(scale)):
        return None
    left = _diff_over_scale(observed[0], span[0], scale)
    right = _diff_over_scale(span[1], observed[1], scale)
    if left is None or right is None:
        return None
    return max(left, right)


def growth_report(model, names, X, evaluator, checker):
    data = {} if X is None else dict(zip(names, X.T, strict=True))
    box = {} if checker is None else checker.box
    reference_box = {name: (float(v.min()), float(v.max())) for name, v in data.items()}
    features = model.features_
    target_scale = getattr(model, "target_scale_", None)
    maxima = getattr(model, "exponent_maxima_", None)
    exps = _exponentials(features)
    trained = dict(zip(exps, maxima, strict=True)) if maxima is not None else {}
    reference = total = None
    if checker is not None:
        from beamfeat._interval import Domain, iv

        reference = Domain(reference_box) if data else None
        total = iv.mpf(float(model.intercept_))
    terms, weights = [], []
    with np.errstate(all="ignore"):
        exponents = {e: _exponent(e, trained.get(e), evaluator, reference, checker) for e in exps}
        for j, term in enumerate(features):
            center, scale, weight = model.scaler_.mean_[j], model.scaler_.scale_[j], model.coef_[j]
            # A pair, since the quotient alone can be too small for float64 where the slope is not.
            weights.append((float(weight), float(scale)))
            span = _weighted(checker, term, center, scale, weight)
            total = None if span is None or total is None else total + span
            observed = _observed(evaluator, term, center, scale, weight)
            train = _weighted(reference, term, center, scale, weight)
            bounds = _endpoints(span)
            terms.append(
                TermGrowth(
                    term.name,
                    _patterns(term),
                    observed,
                    _endpoints(train),
                    bounds,
                    _excursion(observed, bounds, target_scale),
                    tuple(exponents[e] for e in _exponentials([term])),
                    sensitivities([term], [weights[-1]], data, reference_box, box, target_scale),
                )
            )
        slopes = sensitivities(features, weights, data, reference_box, box, target_scale)
    return GrowthReport(tuple(terms), _endpoints(total), slopes)
