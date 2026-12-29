"""Whole equations fitted at once, beside the beam search.

The beam search ranks terms one at a time by their association with the
target, so it can pass over terms that matter only together: in
``3*x - x**2 - 2*x*y``, ``x`` and ``x**2`` are each nearly uncorrelated with
the target. This step works the other way round. It fits every term of a
short fixed list at once, on the search rows, and drops the least useful one
at a time (backward elimination). The lists, for the inputs that are left
after a multiplier (below) is taken out:

* the monomials up to degree 3 with at most three inputs, and up to degree 2
  with at most seven;
* with at most three inputs, sin and cos of each input and of the sum and
  difference of each pair, and products of sin and cos with inputs;
* with at most four inputs, one root of a sum or difference of squares;
* with at most four inputs, the monomials with and without one common
  denominator, ``m + a``, ``m1 + m2`` or ``m1 - m2`` for monomials ``m``.

Each list is fitted as it is and, when some inputs look like a pure power
factor of the target, again times that factor. With five to twelve inputs all
this is done once more for the two to four most associated with the target,
whose lists are longer. The equation with the smallest extended BIC is the
step's result. The estimator then tests it on the
selection rows, each term given the others.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterator, Sequence
from functools import reduce

import numpy as np

from beamfeat._forward import forward_order
from beamfeat._operators import POLE_MARGIN_FLOOR, POLE_MARGIN_ROWS, _input_clear_of_pole
from beamfeat.expression import Node, NodeError, UnitError, combine, transform

# Most terms the step's equation can have.
MAX_TERMS = 7

# Fewest selection rows for the step. Its terms join the screen's correction,
# which on fewer rows costs the search's terms more than the step can give.
MIN_ROWS = 50

# Most columns elimination starts from; a longer list is first cut to this
# many, or half the rows, by a forward path.
_MAX_COLUMNS = 60

# Residual sums of squares below this share of the total are rounding, and tie.
_RSS_FLOOR = 1e-12

# Rows the scan over denominators uses, and how many of the best it refits.
_SCAN_ROWS = 400
_SCAN_KEPT = 6

# A denominator's constant takes a simple value when that raises n*log(RSS)
# by less than this, the 99.9% point of a chi-squared variable with one
# degree of freedom.
_SNAP_LR = 10.83

# A denominator's constant smaller than this, against the typical size of its
# monomial, is a rounding error.
_NO_CONSTANT = 1e-9

Evaluate = Callable[[Node], "np.ndarray | None"]


def bic(rss: float, total: float, n_rows: int, n_terms: int) -> float:
    """BIC of a least-squares equation with an intercept and ``n_terms`` terms."""
    return float(
        n_rows * np.log(max(rss, _RSS_FLOOR * total) / n_rows) + (n_terms + 1) * np.log(n_rows)
    )


# --------------------------------------------------------------------------- #
# Building terms
# --------------------------------------------------------------------------- #


def _build(makers: Sequence[Callable[[], Node]]) -> list[Node]:
    """The nodes the makers build, without those the units or the factories refuse."""
    nodes: dict[str, Node] = {}
    for make in makers:
        try:
            node = make()
        except (UnitError, NodeError):
            continue
        nodes.setdefault(node.key, node)
    return list(nodes.values())


def _times(left: Node, right: Node) -> Node:
    return transform("square", left) if left == right else combine("mul", left, right)


def _product(factors: Sequence[Node]) -> Node:
    return reduce(_times, factors)


def _factors(node: Node) -> tuple[list[Node], list[Node]]:
    """The factors above and below the line of a product or quotient."""
    if node.op in ("mul", "div"):
        (top, bottom), (other, under) = (_factors(child) for child in node.children)
        return (top + other, bottom + under) if node.op == "mul" else (top + under, bottom + other)
    if node.op == "square":
        top, bottom = _factors(node.children[0])
        return top * 2, bottom * 2
    if node.op == "reciprocal":
        top, bottom = _factors(node.children[0])
        return bottom, top
    return [node], []


def _cancelled(node: Node) -> Node:
    """The term without the inputs that cancel out of it.

    ``x0*x2/(x0*x2 + x1*x2)`` becomes ``x0/(x0 + x1)``, which has the same
    values wherever both are defined, ``x0*x1/(x0 + x0*x1)`` becomes
    ``x1/(x1 + 1)``, and so on. A minus sign can be lost, so the coefficient
    has to be fitted afterwards.
    """
    top, below = _factors(node)
    bottom: list[Node] = []
    changed = False
    try:
        for part in below:
            if part in top:
                top.remove(part)
                changed = True
                continue
            if part.op in ("add", "sub"):
                (left, under_left), (right, under_right) = (_factors(child) for child in part.children)
                shared = [] if under_left or under_right else [x for x in set(left) if x in right and x in top]
                for x in sorted(shared, key=lambda x: x.key):
                    while x in left and x in right and x in top:
                        for factors in (left, right, top):
                            factors.remove(x)
                if shared:
                    changed = True
                    if left and right:
                        part = combine(part.op, _product(left), _product(right))
                    elif left or right:
                        top.append(transform("inv_shift", _product(left or right), 1.0 if part.op == "add" else -1.0))
                        continue
                    else:
                        return node
            bottom.append(part)
        if not changed or not (top or bottom):
            return node
        if not bottom:
            return _product(top)
        return combine("div", _product(top), _product(bottom)) if top else transform("reciprocal", _product(bottom))
    except (UnitError, NodeError):
        return node


def _monomial_picks(n_inputs: int, degree: int) -> list[tuple[int, ...]]:
    return [
        picks
        for size in range(1, degree + 1)
        for picks in itertools.combinations_with_replacement(range(n_inputs), size)
    ]


def _monomials(leaves: Sequence[Node], degree: int) -> list[Node]:
    return _build([
        lambda picks=picks: _product([leaves[i] for i in picks])
        for picks in _monomial_picks(len(leaves), degree)
    ])


def _angle_terms(leaves: Sequence[Node]) -> list[Node]:
    """sin and cos of each input and of the sum and difference of each pair."""
    pairs = list(itertools.combinations(leaves, 2))
    angles = list(leaves) + _build([lambda op=op, a=a, b=b: combine(op, a, b) for a, b in pairs for op in ("sub", "add")])
    return _build([lambda op=op, a=a: transform(op, a) for a in angles for op in ("sin", "cos")])


def _angle_products(leaves: Sequence[Node]) -> list[Node]:
    """The inputs, their squares, sin and cos, and products of sin and cos with inputs and each other."""
    waves = [(leaf, transform(op, leaf)) for leaf in leaves for op in ("sin", "cos") if _dimensionless(op, leaf)]
    makers: list[Callable[[], Node]] = [lambda x=x: transform("square", x) for x in leaves]
    makers += [lambda x=x, w=w: combine("mul", x, w) for x in leaves for _, w in waves]
    makers += [lambda x=x, w=w: combine("div", w, x) for x in leaves for z, w in waves if z != x]
    makers += [lambda v=v, w=w: combine("mul", v, w) for (a, v), (b, w) in itertools.combinations(waves, 2) if a != b]
    makers += [
        lambda a=a, b=b, w=w: combine("mul", combine("mul", a, b), w)
        for a, b in itertools.combinations(leaves, 2)
        for z, w in waves
        if z not in (a, b)
    ]
    return list(leaves) + [w for _, w in waves] + _build(makers)


def _dimensionless(op: str, leaf: Node) -> bool:
    return bool(_build([lambda: transform(op, leaf)]))


def _root_terms(leaves: Sequence[Node]) -> list[Node]:
    """The root of each sum or difference of two or three squares, and its reciprocal.

    With four inputs, also the distance between two points whose coordinates
    they are, for each way of pairing them.
    """
    def square(node: Node) -> Node:
        return transform("square", node)

    def add(*nodes: Node) -> Node:
        return reduce(lambda a, b: combine("add", a, b), nodes)

    makers: list[Callable[[], Node]] = [
        lambda picks=picks: add(*(square(x) for x in picks))
        for size in (2, 3)
        for picks in itertools.combinations(leaves, size)
    ]
    if len(leaves) <= 3:
        makers += [lambda a=a, b=b: combine("sub", square(a), square(b)) for a, b in itertools.permutations(leaves, 2)]
    if len(leaves) == 4:
        a, *others = leaves
        for b in others:
            c, d = (x for x in others if x is not b)
            makers.append(lambda b=b, c=c, d=d: add(square(combine("sub", a, b)), square(combine("sub", c, d))))
    roots = _build([lambda inner=inner: transform("sqrt", inner) for inner in _build(makers)])
    return roots + _build([lambda root=root: transform("reciprocal", root) for root in roots])


# --------------------------------------------------------------------------- #
# Elimination
# --------------------------------------------------------------------------- #


def eliminate(matrix: np.ndarray, target: np.ndarray, max_terms: int = MAX_TERMS) -> tuple[float, list[int]] | None:
    """Backward elimination from all the columns: the extended BIC and columns of its best size.

    Each step refits the columns left and drops the one whose loss raises
    the residual sum of squares least. Sizes above ``max_terms`` are passed
    through but not returned. ``None`` when no size can be fitted. The
    extended BIC (Chen & Chen, 2008) adds ``2*log`` of the number of ways to
    pick that many of the columns, so a term chosen from a long list has to
    fit better than one from a short list.
    """
    n_rows = matrix.shape[0]
    centre, spread = matrix.mean(axis=0), matrix.std(axis=0)
    keep = np.flatnonzero(np.isfinite(spread) & (spread > 1e-10 * np.abs(centre)) & (spread > 0))
    centred = target - target.mean()
    total = float(centred @ centred)
    if not keep.size or total <= 0.0:
        return None
    scaled = (matrix[:, keep] - centre[keep]) / spread[keep]
    n_columns = keep.size
    limit = min(_MAX_COLUMNS, n_rows // 2)
    if keep.size > limit:
        path = forward_order(scaled, centred, limit // 2)
        keep, scaled = keep[path], scaled[:, path]
    # The fits only need the triangular factor, however many rows there are.
    reduced = np.linalg.qr(np.column_stack([scaled, centred]), mode="r")
    design, response = reduced[:, :-1], reduced[:, -1]
    active = list(range(len(keep)))
    best: tuple[float, list[int]] | None = None
    while active:
        left, singular, right = np.linalg.svd(design[:, active], full_matrices=False)
        live = singular > singular[0] * 1e-10
        weights = right[live].T @ ((left[:, live].T @ response) / singular[live])
        residual = response - design[:, active] @ weights
        if len(active) <= max_terms and n_rows > len(active) + 2:
            score = bic(float(residual @ residual), total, n_rows, len(active))
            score += 2.0 * math.log(math.comb(n_columns, len(active)))
            if best is None or score < best[0]:
                best = (score, [int(keep[j]) for j in active])
        variance = ((right[live] / singular[live][:, None]) ** 2).sum(axis=0)
        active.pop(int(np.argmin(weights**2 / np.maximum(variance, 1e-300))))
    return best


# --------------------------------------------------------------------------- #
# Multiplier
# --------------------------------------------------------------------------- #


def power_factor(inputs: np.ndarray, target: np.ndarray) -> dict[int, float]:
    """Inputs the target looks proportional to a power of, with the powers.

    In ``y = x0^p * g(the others)``, ``log|y|`` is ``p*log|x0|`` plus a part
    free of ``x0``, so least squares on the logs estimates ``p`` when the
    inputs are not strongly related. Estimates within 0.15 of a whole or half
    number are taken as it. The target over the product is then compared
    across eight equal parts of each input's range, and the input it still
    varies with most is put back, until it varies with none.
    """
    n_rows, n_inputs = inputs.shape
    size = np.abs(target)
    use = size > 0.05 * np.median(size)
    away = np.abs(inputs).min(axis=0) > 1e-5
    usable = [k for k in range(n_inputs) if away[k] and np.log(np.abs(inputs[:, k])).std() > 1e-6]
    if n_inputs < 2 or not usable or int(use.sum()) < 40:
        return {}
    logs = np.log(np.abs(inputs[np.ix_(use, usable)]))
    slopes = np.linalg.lstsq(np.column_stack([np.ones(len(logs)), logs]), np.log(size[use]), rcond=None)[0][1:]
    powers: dict[int, float] = {}
    for k, slope in zip(usable, slopes):
        power = round(2 * float(slope)) / 2
        whole = power == int(power)
        if power and abs(slope - power) < 0.15 and abs(power) <= 6 and (whole or (inputs[:, k] > 0).all()):
            powers[k] = power
    limit = max(21.0 / n_rows, 0.003)
    while powers:
        rest = target / np.prod([inputs[:, k] ** p for k, p in powers.items()], axis=0)
        shares = {k: max(_between_share(inputs[:, k], rest), _between_share(inputs[:, k], np.abs(rest))) for k in powers}
        worst = max(shares, key=lambda k: shares[k])
        if shares[worst] <= limit:
            break
        del powers[worst]
    return powers


def _between_share(column: np.ndarray, values: np.ndarray) -> float:
    """The share of the variance of ``values`` that lies between eight equal parts of ``column``."""
    parts = np.searchsorted(np.quantile(column, np.linspace(0, 1, 9))[1:-1], column)
    counts = np.bincount(parts, minlength=8)
    means = np.bincount(parts, weights=values, minlength=8) / np.maximum(counts, 1)
    spread = float(values.var()) * len(values)
    return float(np.sum(counts * (means - values.mean()) ** 2) / spread) if spread > 0 else 0.0


def _factor_node(leaves: Sequence[Node], powers: dict[int, float]) -> Node | None:
    """The product of powers as one expression, half powers under a single root."""
    def product(items: list[tuple[int, int]]) -> Node | None:
        top = [leaves[k] for k, p in items for _ in range(p)]
        bottom = [leaves[k] for k, p in items for _ in range(-p)]
        if not items:
            return None
        if not bottom:
            return _product(top)
        below = _product(bottom)
        return combine("div", _product(top), below) if top else transform("reciprocal", below)

    whole = [(k, int(p)) for k, p in powers.items() if p == int(p)]
    half = [(k, int(2 * p)) for k, p in powers.items() if p != int(p)]
    try:
        parts = [part for part in (product(whole), product(half) if half else None) if part is not None]
        if half:
            parts[-1] = transform("sqrt", parts[-1])
        return _product(parts) if parts else None
    except (UnitError, NodeError):
        return None


# --------------------------------------------------------------------------- #
# Common denominators
# --------------------------------------------------------------------------- #


def _one_sign(q: np.ndarray) -> bool:
    """Whether a denominator stays away from zero on these rows, on one side of it."""
    return bool((np.sign(q) == np.sign(q[0])).all() and np.abs(q).min() > 1e-6)


class _DenominatorScan:
    """Fits of ``factor * (P1 + P2/q)`` over denominators ``q``, for polynomials ``P1`` and ``P2``."""

    def __init__(self, inputs: np.ndarray, factor: np.ndarray, target: np.ndarray) -> None:
        n_inputs = inputs.shape[1]
        self.target, self.factor = target, factor
        self.numerators = np.column_stack(
            [np.ones(len(target))]
            + [np.prod(inputs[:, picks], axis=1) for picks in _monomial_picks(n_inputs, 3 if n_inputs <= 3 else 2)]
        )
        self.picks = _monomial_picks(n_inputs, 2)
        self.monomials = np.column_stack([np.prod(inputs[:, picks], axis=1) for picks in self.picks])

        self._floor = _RSS_FLOOR * float(np.sum((target - target.mean()) ** 2))
        self._polynomial = self.factor[:, None] * self.numerators
        self._basis, self._residual = self._project()
        self._last_pivot = None
        self._columns = None
        self._powers = [()] + _monomial_picks(n_inputs, 3 if n_inputs <= 3 else 2)

    def _project(self):
        """Project out the part of the model shared by all denominators once."""
        x = self._polynomial
        if x.shape[0] <= 2 * x.shape[1] or not np.isfinite(x).all():
            return None, None
        scale = np.max(np.abs(x), axis=0)
        if not (scale > 0).all():
            return None, None
        x /= scale
        basis, r = np.linalg.qr(x)
        if np.linalg.cond(r) > 1e6:
            return None, None
        residual = self.target - basis @ (basis.T @ self.target)
        if float(residual @ residual) <= self._floor:
            return None, None
        return basis, residual

    def _quotient(self, pivot: int) -> np.ndarray:
        """Keep numerator monomials indivisible by the leading monomial of q.

        For q = m + a, t*m/q = t - a*t/q. For q = m +/- b,
        t*m/q = t -/+ t*b/q. In the second identity b is earlier in
        graded monomial order, so repeated reduction terminates.
        """
        if self._last_pivot != pivot:
            m = self.picks[pivot]
            keep = [i for i, t in enumerate(self._powers) if any(t.count(k) < m.count(k) for k in m)]
            self._columns = self._polynomial[:, keep]
            self._last_pivot = pivot
        return self._columns

    def loss(self, q: np.ndarray, pivot: int | None = None) -> float:
        """Residual sum of squares, infinite when the denominator is unsafe."""
        if not _one_sign(q):
            return float("inf")
        if self._basis is not None and pivot is not None:
            # Least squares in the orthogonal complement of the polynomial
            # basis. The final augmented QR pivot is the residual norm.
            x = self._quotient(pivot) / q[:, None]
            projected = x - self._basis @ (self._basis.T @ x)
            r = np.linalg.qr(np.column_stack((projected, self._residual)), mode="r")
            norm = np.abs(np.diag(r)[:-1])
            rss = float(r[-1, -1] ** 2)
            # Keep the full SVD's rank and tie handling for near-singular
            # columns, exact fits and numerical edge cases.
            if rss > self._floor and np.isfinite(rss) and norm.min() > 1e-7 * np.abs(x).max() * np.sqrt(len(x)):
                return rss
        design = self.factor[:, None] * np.hstack([self.numerators, self.numerators / q[:, None]])
        scale = np.sqrt((design * design).mean(axis=0))
        design = design / np.where(scale > 0, scale, 1.0)
        residual = self.target - design @ np.linalg.lstsq(design, self.target, rcond=1e-11)[0]
        return float(residual @ residual)

    def linear_constant(self, j: int) -> float:
        """``a`` in ``y*(m + a) = polynomial``, by least squares: exact without noise."""
        ratio = self.target / self.factor
        design = np.column_stack([self.numerators, -ratio])
        scale = np.sqrt((design * design).mean(axis=0))
        scale = np.where(scale > 0, scale, 1.0)
        return float((np.linalg.lstsq(design / scale, ratio * self.monomials[:, j], rcond=1e-12)[0] / scale)[-1])

    def refine(self, j: int, constant: float, step: float, rounds: int, shrink: float) -> tuple[float, float]:
        """A descent on the constant of ``m + a``: its loss and value."""
        column = self.monomials[:, j]
        best = (self.loss(column + constant, j), constant)
        for _ in range(rounds):
            if not np.isfinite(best[0]):
                break
            best = min(best, *((self.loss(column + a, j), a) for a in (best[1] - step, best[1] + step)))
            step /= shrink
        return best


def _denominators(scan: _DenominatorScan) -> list[tuple[float, int, int | None, float]]:
    """Every denominator's loss, first monomial, second one or ``None``, and constant or sign."""
    found: list[tuple[float, int, int | None, float]] = []
    for j in range(len(scan.picks)):
        constant = scan.linear_constant(j)
        found.append((scan.loss(scan.monomials[:, j] + constant, j), j, None, constant))
        middle = float(np.median(np.abs(scan.monomials[:, j])))
        for share in (0.1, 0.5, 1.0, 3.0, -3.0):
            loss, value = scan.refine(j, share * middle, abs(share * middle) / 4, 5, 2.5)
            found.append((loss, j, None, value))
    for i, j in itertools.combinations(range(len(scan.picks)), 2):
        for sign in (1.0, -1.0):
            found.append((scan.loss(scan.monomials[:, i] + sign * scan.monomials[:, j], j), i, j, sign))
    return sorted((item for item in found if np.isfinite(item[0])), key=lambda item: item[0])


def _simple_constant(scan: _DenominatorScan, j: int, constant: float, loss: float, total: float) -> float:
    """A simple value close to the constant that fits these rows about as well, or the constant to six digits."""
    allowed = max(loss, _RSS_FLOOR * total) * (1.0 + _SNAP_LR / len(scan.target))
    for parts in (1, 2, 3, 4, 10):
        value = round(constant * parts) / parts
        if value and scan.loss(scan.monomials[:, j] + value, j) <= allowed:
            return value
    return float(f"{constant:.6g}")


def _keeps_from_zero(scan: _DenominatorScan, i: int, constant: float) -> bool:
    """Whether monomial ``i`` plus the constant keeps its distance from 0 on new rows as well.

    The margin is that of an input column, under which a new row one gap
    beyond the values nearest 0 at most doubles the reciprocal. The square of
    an input plus a positive constant is never below the constant, and the
    gap that counts is the input's: gaps between squares overstate how far
    the sum can fall.
    """
    values, picks = scan.monomials[:, i] + constant, scan.picks[i]
    if _input_clear_of_pole(values):
        return True
    if constant <= 0 or len(picks) != 2 or picks[0] != picks[1]:
        return False
    least = float(values.min())
    if least <= 2 * constant:
        return True
    nearest = np.sqrt(np.sort(scan.monomials[:, i])[:POLE_MARGIN_ROWS])
    gap = float(nearest[-1] - nearest[0]) / max(len(nearest) - 1, 1)
    closer = max(float(nearest[0]) - gap, 0.0) ** 2 + constant
    return least >= POLE_MARGIN_FLOOR * float(np.ptp(values)) and 2 * closer >= least


def fraction_lists(
    leaves: Sequence[Node], inputs: np.ndarray, factor: np.ndarray, target: np.ndarray, seed: int | None
) -> Iterator[list[Node]]:
    """The monomials with and without a common denominator, for the denominators that fit best."""
    n_rows, n_inputs = inputs.shape
    if not 1 <= n_inputs <= 4:
        return
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(n_rows, min(n_rows, _SCAN_ROWS), replace=False))
    scan = _DenominatorScan(inputs[rows], factor[rows], target[rows])
    found = _denominators(scan)
    if not found:
        return
    total = float(np.sum((target[rows] - target[rows].mean()) ** 2))
    limit = 1.5 * max(found[0][0], _RSS_FLOOR * total)
    whole = scan if len(rows) == n_rows else _DenominatorScan(inputs, factor, target)
    total = float(np.sum((target - target.mean()) ** 2))
    seen: set[tuple[int, float]] = set()
    monomials = _monomials(leaves, 3 if n_inputs <= 3 else 2)
    for _, i, j, value in [item for item in found if item[0] <= limit][:_SCAN_KEPT]:
        first = _product([leaves[k] for k in whole.picks[i]])
        if j is None:
            loss, value = whole.refine(i, value, 0.05 * abs(value) + 1e-6, 14, 2.0)
            if not np.isfinite(loss):
                continue
            if abs(value) <= _NO_CONSTANT * float(np.median(np.abs(whole.monomials[:, i]))):
                value = 0.0
            # A denominator that comes near zero at the edge of these rows can
            # reach it on a new one, and rounding its constant can move it there.
            simple = _simple_constant(whole, i, value, loss, total) if value else 0.0
            if _keeps_from_zero(whole, i, simple):
                value = simple
            elif not _keeps_from_zero(whole, i, value):
                continue
            # Different initial constants often round to the same denominator.
            # It yields exactly the same list and the first occurrence wins ties.
            if (i, value) in seen:
                continue
            seen.add((i, value))
            if value:
                inverse = _build([lambda m=first, a=value: transform("inv_shift", m, a)])
                over = [lambda t=t, q=q: combine("mul", t, q) for t in monomials for q in inverse]
            else:
                inverse = _build([lambda m=first: transform("reciprocal", m)])
                over = [lambda t=t, m=first: combine("div", t, m) for t in monomials]
        else:
            # The scan saw a sample of the rows; on the rest it may cross zero.
            if not _one_sign(whole.monomials[:, i] + value * whole.monomials[:, j]):
                continue
            second = _product([leaves[k] for k in whole.picks[j]])
            below = _build([lambda a=first, b=second, op="add" if value > 0 else "sub": combine(op, a, b)])
            inverse = _build([lambda q=q: transform("reciprocal", q) for q in below])
            over = [lambda t=t, q=q: combine("div", t, q) for t in monomials for q in below]
        yield monomials + inverse + _build(over)


# --------------------------------------------------------------------------- #
# The step
# --------------------------------------------------------------------------- #


def term_lists(leaves: Sequence[Node]) -> list[list[Node]]:
    """The fixed lists over these inputs, without the fractions."""
    n_inputs = len(leaves)
    lists = [_monomials(leaves, 3 if n_inputs <= 3 else 2)] if 1 <= n_inputs <= 7 else []
    if 1 <= n_inputs <= 3:
        lists += [_angle_terms(leaves), _angle_products(leaves)]
    if 2 <= n_inputs <= 4:
        lists.append(_root_terms(leaves))
    return [nodes for nodes in lists if nodes]


def _best_equation(
    leaves: Sequence[Node], evaluate: Evaluate, inputs: np.ndarray, target: np.ndarray, seed: int | None
) -> tuple[float, list[Node]] | None:
    """The equation of smallest extended BIC over all the lists of these inputs, after that BIC.

    A denominator and any multiple of it can fit equally well, so inputs that
    cancel out of a term are cancelled before the terms are returned.
    """
    best: tuple[float, list[Node]] | None = None
    powers = power_factor(inputs, target)
    for factors in [{}, powers] if powers else [{}]:
        factor = _factor_node(leaves, factors) if factors else None
        if factors and factor is None:
            continue
        kept = [k for k in range(len(leaves)) if k not in factors]
        rest = [leaves[k] for k in kept]
        values = np.ones(len(target)) if factor is None else evaluate(factor)
        if values is None:
            continue
        lists = itertools.chain(term_lists(rest), fraction_lists(rest, inputs[:, kept], values, target, seed))
        for nodes in lists if rest else [[]]:
            if factor is not None:
                nodes = [factor] + _build([lambda t=t, f=factor: _times(f, t) for t in nodes])
            pairs = [(node, column) for node in nodes if (column := evaluate(node)) is not None]
            found = eliminate(np.column_stack([column for _, column in pairs]), target) if pairs else None
            if found is not None and (best is None or found[0] < best[0]):
                best = (found[0], [pairs[j][0] for j in found[1]])
    if best is None:
        return None
    shorter = [_cancelled(node) for node in best[1]]
    return best[0], [new if evaluate(new) is not None else old for new, old in zip(shorter, best[1])]


def _octiles(values: np.ndarray) -> np.ndarray:
    """Eight equal parts of the values, 0 to 7; equal values share a part."""
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    twice_midrank = 2 * np.cumsum(counts) - counts
    return (4 * twice_midrank // len(values))[inverse]


def leading_inputs(inputs: np.ndarray, target: np.ndarray) -> list[int]:
    """The two to four of five to twelve inputs most associated with the target; empty when none stands out.

    The association is the chi-squared statistic of the table of the input's
    octiles by the target's, standardised by its mean and variance under
    independence. The choice is a heuristic of the search: it sees the search
    rows only.
    """
    n_rows, n_inputs = inputs.shape
    if not 5 <= n_inputs <= 12 or n_rows < 200:
        return []
    parts, scores = _octiles(target), np.zeros(n_inputs)
    for j in range(n_inputs):
        counts = np.bincount(8 * _octiles(inputs[:, j]) + parts, minlength=64).reshape(8, 8)
        rows, columns = counts.sum(axis=1), counts.sum(axis=0)
        freedom = (np.count_nonzero(rows) - 1) * (np.count_nonzero(columns) - 1)
        if freedom:
            expected = np.outer(rows, columns) / n_rows
            used = expected > 0
            statistic = np.sum((counts[used] - expected[used]) ** 2 / expected[used])
            scores[j] = (statistic - freedom) / math.sqrt(2 * freedom)
    if scores.max() <= 3.5:
        return []
    size = min(max(int(np.sum(scores > 3.5)), 2), 4)
    return sorted(int(j) for j in np.argsort(-scores, kind="stable")[:size])


def _full_rank(columns: Sequence[np.ndarray | None]) -> bool:
    """Whether the columns and an intercept determine every coefficient."""
    if any(column is None for column in columns):
        return False
    matrix = np.column_stack(columns)
    peak = np.abs(matrix).max(axis=0)
    if not (peak > 0).all():
        return False
    matrix = matrix / peak
    matrix -= matrix.mean(axis=0)
    norms = np.linalg.norm(matrix, axis=0)
    if (norms <= 1e-10 * math.sqrt(len(matrix))).any():
        return False
    singular = np.linalg.svd(matrix / norms, compute_uv=False)
    return bool(singular[-1] > 1e-10 * singular[0])


def whole_equation(
    leaves: Sequence[Node], evaluate: Evaluate, inputs: np.ndarray, target: np.ndarray, seed: int | None
) -> list[Node]:
    """The terms of the best equation over all the lists; empty if none can be fitted.

    ``inputs`` holds the columns ``leaves`` stand for, on the rows
    ``evaluate`` reads. The lists shorten as inputs are added, so with five
    to twelve the leading few are also tried on their own. Their equation
    wins when it fits better by an extended BIC that counts the ways to pick
    them.
    """
    if not 1 <= len(leaves) <= inputs.shape[1]:
        return []
    best = _best_equation(leaves, evaluate, inputs, target, seed)
    few = leading_inputs(inputs, target)
    if few:
        try:
            trial = _best_equation([leaves[j] for j in few], evaluate, inputs[:, few], target, seed)
        except (FloatingPointError, np.linalg.LinAlgError):
            trial = None
        if trial is not None:
            cost = trial[0] + 2.0 * math.log(math.comb(len(leaves), len(few)))
            if (best is None or cost < best[0]) and _full_rank([evaluate(node) for node in trial[1]]):
                best = trial
    return best[1] if best is not None else []
