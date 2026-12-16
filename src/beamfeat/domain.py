"""Domain restrictions of the features in a fitted regression equation."""

from __future__ import annotations

import math
import numbers
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from beamfeat.expression import CATEGORY_OP, Evaluator, Node

if TYPE_CHECKING:
    from beamfeat._growth import GrowthReport

__all__ = ["DomainReport", "DomainRestriction"]

_TRIG = {"cos", "cos_scaled", "sin", "sin_scaled"}
_TOTAL = {
    "leaf",
    "add",
    "sub",
    "mul",
    "square",
    "cube",
    "abs",
    "exp",
    "exp_scaled",
    "sign",
    "sign_shift",
    CATEGORY_OP,
} | _TRIG


@dataclass(frozen=True)
class DomainRestriction:
    """One requirement on an operand in the original fitted expression.

    Attributes:
        condition: The rule, using the fitted constants.
        operand: Quantity whose range and scale are measured. For a
            trigonometric divisor this is the argument before frequency scaling.
        observed_range: Minimum and maximum over the supplied reference rows.
        sd: Population standard deviation over the same rows.
        boundaries: Boundary values in operand units. For periodic zeros,
            the first and last inside the reference interval or the two
            bracketing it. Uses the input bounds if no rows are given.
        distance: Gap from the observed interval to the nearest boundary.
            A zero gap does not imply an observation at the boundary.
        distance_sd: Gap in standard deviations, absent for constant operands.
        n_violations: Number of reference rows violating this condition in
            floating-point evaluation, or None if the operand is unavailable.
        status: Box check result, or None when bounds are omitted.
    """

    condition: str
    operand: str
    observed_range: tuple[float, float] | None
    sd: float | None
    boundaries: tuple[float, ...]
    distance: float | None
    distance_sd: float | None
    n_violations: int | None
    status: str | None

    def __str__(self) -> str:
        lines = [self.condition + (f"  [{self.status}]" if self.status else "")]
        if self.observed_range is not None:
            lo, hi = self.observed_range
            lines.append(f"  Observed {self.operand} in [{lo:.9g}, {hi:.9g}]")
        if self.boundaries:
            values = ", ".join(f"{v:.9g}" for v in self.boundaries)
            label = "Boundary" if len(self.boundaries) == 1 else "Boundaries"
            lines.append(f"  {label} for {self.operand}  {values}")
        if self.distance is not None:
            scale = "SD unavailable" if self.distance_sd is None else f"{self.distance_sd:.5g} SD"
            lines.append(f"  Gap from observed range  {self.distance:.6g} ({scale})")
        if self.n_violations:
            lines.append(f"  Reference rows violating this condition  {self.n_violations}")
        elif self.distance == 0 and self.n_violations == 0:
            lines.append("  The observed range touches a boundary. No reference row violates the condition.")
        return "\n".join(lines)


@dataclass(frozen=True)
class DomainReport:
    """Result of a regressor's domain_report(). Print it to read the equation and restrictions.

    Attributes:
        equation: The usual printed regression equation.
        restrictions: Distinct restrictions, including those inside larger terms.
        bounds: Supplied continuous input intervals as (name, lower, upper) triples.
        growth: Signed exponent ranges, centered term contributions, prediction
            enclosure and sampled local sensitivities of a fitted regressor.
    """

    equation: str
    restrictions: tuple[DomainRestriction, ...]
    bounds: tuple[tuple[str, float, float], ...]
    growth: GrowthReport | None = None

    @property
    def status(self) -> str | None:
        """Overall box check. None means that no bounds were supplied.

        A violation takes precedence over an unresolved possibility.
        Clear refers only to the domain conditions checked.
        """
        if not self.bounds:
            return None
        return next(
            (s for s in ("violation", "possible") if any(r.status == s for r in self.restrictions)), "clear"
        )

    def __str__(self) -> str:
        lines = [self.equation]
        if self.bounds:
            limits = ", ".join(f"{k} in [{lo:.9g}, {hi:.9g}]" for k, lo, hi in self.bounds)
            lines.append(f"Continuous input box  {limits}")
            if self.status == "possible":
                lines.append("Some restrictions could not be resolved on the supplied bounds.")
        if not self.restrictions:
            lines.append("No domain restrictions found in the fitted terms.")
        lines.extend(map(str, self.restrictions))
        if self.growth is not None and (details := str(self.growth)):
            lines.append(details)
        return "\n".join(lines)


def _bounds(bounds, names):
    if bounds is None:
        return {}
    if not isinstance(bounds, Mapping) or not bounds:
        raise ValueError("bounds must map input names to (lower, upper) pairs")
    names = set(names)
    result = {}
    for name, pair in bounds.items():
        if name not in names:
            raise ValueError(f"Unknown input {name!r} in bounds")
        if not isinstance(pair, (tuple, list, np.ndarray)) or np.ndim(pair) != 1 or len(pair) != 2:
            raise ValueError(f"Expected a (lower, upper) pair for {name!r}")
        if not all(
            isinstance(v, numbers.Real) and not isinstance(v, bool) and math.isfinite(v) for v in pair
        ):
            raise ValueError(f"Expected finite real bounds for {name!r}")
        lo, hi = map(float, pair)
        if lo > hi:
            raise ValueError(f"Lower bound exceeds upper bound for {name!r}")
        result[name] = lo, hi
    return result


def _power_rule(exponent):
    """Match real-valued NumPy prediction, including powers at zero."""
    if exponent.is_integer():
        return "nonzero" if exponent < 0 else None
    return "positive" if exponent < 0 else "nonnegative"


def _nonzero(node):
    """Resolve products and powers so a nested trigonometric factor retains its roots."""
    if node.op == "mul":
        for child in node.children:
            yield from _nonzero(child)
    elif node.op in ("abs", "square", "cube", "sqrt", "div") or (node.op == "pow" and node.const > 0):
        yield from _nonzero(node.children[0])
    elif node.op not in ("reciprocal", "inv_shift", "exp", "exp_scaled", "pow"):
        yield node, "nonzero", 0.0


def _conditions(node: Node) -> Iterator[tuple[Node, str, float]]:
    for child in node.children:
        yield from _conditions(child)
    if node.op in ("div", "reciprocal"):
        yield from _nonzero(node.children[-1])
    elif node.op == "inv_shift":
        yield node.children[0], "nonzero", node.const
    elif node.op == "pow":
        rule = _power_rule(node.const)
        if rule == "nonzero":
            yield from _nonzero(node.children[0])
        elif rule is not None:
            yield node.children[0], rule, 0.0
    elif node.op in ("log", "log_shift"):
        yield node.children[0], "positive", node.const if node.op == "log_shift" else 0.0
    elif node.op == "sqrt":
        yield node.children[0], "nonnegative", 0.0
    elif node.op not in _TOTAL:
        yield node, "unknown", 0.0


def _roots(node, interval):
    """Locate nearby periodic zeros for display. Box decisions use interval arithmetic."""
    if interval is None:
        return ()
    lo, hi = interval
    scale = abs(node.const) if node.const is not None else 1.0
    if not scale:
        return ()
    step = math.pi / scale
    if not math.isfinite(step) or max(abs(lo), abs(hi)) / step > 1e14:
        return ()
    offset = 0.5 if node.op.startswith("cos") else 0.0
    left = math.ceil(lo / step - offset)
    right = math.floor(hi / step - offset)
    indices = {left, right}
    return tuple(sorted((k + offset) * step for k in indices if math.isfinite((k + offset) * step)))


def _stats(values):
    if values is None:
        # Do not quietly drop reference rows where the operand itself is undefined.
        return None, None
    lo, hi = float(values.min()), float(values.max())
    scale = max(abs(lo), abs(hi))
    if lo == hi:
        return (lo, hi), 0.0
    with np.errstate(all="ignore"):
        sd = float(values.std())
        if not math.isfinite(sd) or sd == 0:
            sd = float(np.std(values / scale)) * scale
    return (lo, hi), sd


def _violations(values, rule, threshold):
    if values is None or rule == "unknown":
        return None
    compare = {"positive": np.less_equal, "nonnegative": np.less, "nonzero": np.equal}
    return int(np.count_nonzero(compare[rule](values, threshold)))


def _restriction(node, rule, shift, evaluator, box, checker):
    trig = rule == "nonzero" and shift == 0 and node.op in _TRIG
    operand = node.children[0] if trig else node
    values = evaluator.transform_values(operand) if evaluator is not None else None
    observed, sd = _stats(values)
    interval = observed or box.get(operand.column)
    threshold = -shift if shift else 0.0
    if rule == "unknown":
        condition, boundaries = f"Unknown domain for {node.name}", ()
    else:
        sign = {"nonzero": "!=", "positive": ">", "nonnegative": ">="}[rule]
        condition = f"{node.name} {sign} {threshold:g}" if not shift else f"{node.name} {sign} {threshold!r}"
        boundaries = _roots(node, interval) if trig else (threshold,)
    distance = normalized = status = None
    if boundaries and observed is not None:
        lo, hi = observed
        distance = min(max(lo - b, b - hi, 0.0) for b in boundaries)
        if not math.isfinite(distance):
            distance = None
        elif sd and math.isfinite(sd):
            normalized = distance / sd
            if not math.isfinite(normalized):
                normalized = None
    if checker is not None:
        status = "possible" if rule == "unknown" else checker.check(node, rule=rule, shift=shift)
    if trig and evaluator is not None:
        values = evaluator.transform_values(node)
    count = _violations(values, rule, threshold)
    return DomainRestriction(
        condition, operand.name, observed, sd, boundaries, distance, normalized, count, status
    )


def _report(equation, features, names, X, bounds, *, model=None):
    box = _bounds(bounds, names)
    checker = None
    if box:
        from beamfeat._interval import Domain

        checker = Domain(box)
    evaluator = None
    if X is not None:
        evaluator = Evaluator({name: X[:, i] for i, name in enumerate(names)})
    conditions = dict.fromkeys(c for feature in features for c in _conditions(feature))
    items = tuple(_restriction(*c, evaluator, box, checker) for c in conditions)
    growth = None
    if model is not None:
        from beamfeat._growth import growth_report

        growth = growth_report(model, names, X, evaluator, checker)
    return DomainReport(equation, items, tuple((k, lo, hi) for k, (lo, hi) in box.items()), growth)
