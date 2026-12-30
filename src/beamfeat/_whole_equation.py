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
  difference of each pair, and products of sin and cos with inputs. Where
  ``angle_columns`` names the angles, of those only, and with four inputs too;
* with at most four inputs, one root of a sum or difference of squares;
* with at most four inputs, the monomials with and without one common
  denominator, ``m + a``, ``m1 + m2`` or ``m1 - m2`` for monomials ``m``.

Each list is fitted as it is and, when some inputs look like a pure power
factor of the target, again times that factor. When only some of the inputs
look relevant, all this is done for those alone, whose lists are longer, and
for all of them only if the few leave something unexplained. The equation with the smallest extended BIC is the step's result. The estimator then tests it on the
selection rows, each term given the others.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Collection, Iterator, Sequence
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

# Most inputs the smooth fit that looks for the relevant ones is given.
_MOST_SCREENED = 12

# Most rows it uses.
_SCREEN_ROWS = 4000

# How far from independence an input left out may be of what an equation
# leaves, in standard deviations, before all inputs are tried after all.
_IN_DOUBT = 1.5

# Of more relevant inputs than this, the most useful few are also tried on
# their own, for they get longer lists.
_STRONGEST = (4, 3)

# What each operator of an equation adds to its BIC.
_OPERATOR_COST = 1.0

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


def _shortest(node: Node, evaluate: Evaluate) -> Node:
    short = _cancelled(node)
    return short if short is node or evaluate(short) is not None else node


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
    """sin and cos of each angle and of the sum and difference of each pair."""
    pairs = list(itertools.combinations(leaves, 2))
    angles = list(leaves) + _build([lambda op=op, a=a, b=b: combine(op, a, b) for a, b in pairs for op in ("sub", "add")])
    return _build([lambda op=op, a=a: transform(op, a) for a in angles for op in ("sin", "cos")])


def _angle_products(leaves: Sequence[Node], angles: Sequence[Node]) -> list[Node]:
    """The inputs, their squares, the angles' sin and cos, and products of these with inputs and each other."""
    waves = [(leaf, transform(op, leaf)) for leaf in angles for op in ("sin", "cos") if _dimensionless(op, leaf)]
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


def eliminate(
    matrix: np.ndarray, target: np.ndarray, max_terms: int = MAX_TERMS, below: float = math.inf
) -> tuple[float, list[int]] | None:
    """Backward elimination from all the columns: the extended BIC and columns of its best size.

    Each step refits the columns left and drops the one whose loss raises
    the residual sum of squares least. Sizes above ``max_terms`` are passed
    through but not returned. ``None`` when no size can be fitted, or when
    all the columns together fit too badly for any size to score ``below``. The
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
    if bic(0.99 * float(reduced[-1, -1] ** 2), total, n_rows, 1) > below:
        return None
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
        if len(active) > max_terms and singular[-1] > 1e-4 * singular[0]:
            # Well conditioned: the sizes that are only passed through need no
            # decomposition each, one inverse updated will do.
            inverse = (right.T / singular**2) @ right
            while len(active) > max_terms:
                j = int(np.argmin(weights**2 / np.diagonal(inverse)))
                column, pivot, weight = inverse[:, j].copy(), inverse[j, j], weights[j]
                stay = np.arange(len(active)) != j
                weights = weights[stay] - column[stay] * (weight / pivot)
                inverse = inverse[np.ix_(stay, stay)] - np.outer(column[stay], column[stay] / pivot)
                active.pop(j)
            continue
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
    if not usable or int(use.sum()) < 40:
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


def _gram_error(size: np.ndarray, scale: np.ndarray, factor: np.ndarray) -> np.ndarray:
    """How far rounding can move the solution of the normal equations of projected columns, as a share of it.

    ``size`` holds the columns' lengths and ``scale`` what the projection
    leaves of them. The products of the full columns are exact to rounding
    error, which is ``(size / scale)**2`` times as large beside what is left,
    and solving with the Cholesky ``factor`` divides it by about its smallest
    pivot squared.
    """
    pivot = np.diagonal(factor, axis1=-2, axis2=-1).min(axis=-1)
    return 10.0 * np.finfo(np.float64).eps * ((size / scale).max(axis=-1) / np.maximum(pivot, 1e-150)) ** 2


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
        self._left = 0.0 if self._residual is None else float(self._residual @ self._residual)
        self._last_pivot = None
        self._columns = None
        self._products: dict[int, tuple] = {}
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
            cross = self._basis.T @ x
            rss = self._from_products(x, cross)
            if rss is not None:
                return rss
            projected = x - self._basis @ cross
            projected = projected - self._basis @ (self._basis.T @ projected)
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

    def _from_products(self, x: np.ndarray, cross: np.ndarray) -> float | None:
        """The loss from the normal equations, ``None`` where these are not accurate enough.

        The residuals are computed from the coefficients, so an error in a
        coefficient enters the loss only squared.
        """
        size = np.einsum("ij,ij->j", x, x)
        gram = x.T @ x - cross.T @ cross
        left = np.diagonal(gram)
        if not (np.isfinite(size).all() and (left > 1e-10 * size).all()):
            return None
        scale = np.sqrt(left)
        try:
            factor = np.linalg.cholesky(gram / (scale[:, None] * scale))
        except np.linalg.LinAlgError:
            return None
        # What rounding does to the coefficients; to the loss, that squared.
        if _gram_error(np.sqrt(size), scale, factor) > 1e-5:
            return None
        residual, rss = self._residual, self._left
        for _ in range(3):
            # A close fit needs more digits of the coefficients: solve again for what is left.
            moments = residual @ x - (residual @ self._basis) @ cross
            weights = np.linalg.solve(factor.T, np.linalg.solve(factor, moments / scale)) / scale
            residual = residual - x @ weights + self._basis @ (cross @ weights)
            before, rss = rss, float(residual @ residual)
            if rss > 1e-4 * before:
                break
        return rss if rss > max(self._floor, 1e-12 * self._left) else None

    def losses(self, q: np.ndarray, pivot: int) -> list[float]:
        """``loss`` of each row of ``q``, from products of matrices where these are accurate enough.

        With ``w = 1/q``, the inner products of the columns ``c/q`` are
        linear in ``w`` and ``w**2``. That pays for several denominators on
        few rows. A fit that is close to exact or badly conditioned is left
        to ``loss``.
        """
        if self._basis is None or len(q) < 4 or len(self.target) > 4 * _SCAN_ROWS:
            return [self.loss(row, pivot) for row in q]
        if pivot not in self._products:
            c = self._quotient(pivot)
            c = c / np.maximum(np.abs(c).max(axis=0), 1e-300)
            upper = np.triu_indices(c.shape[1])
            shared = (self._basis[:, :, None] * c[:, None, :]).reshape(len(c), -1)
            self._products[pivot] = upper, c[:, upper[0]] * c[:, upper[1]], shared, self._residual[:, None] * c
        upper, squares, shared, moments = self._products[pivot]
        least = np.abs(q).min(axis=1)
        safe = (least > 1e-6) & ((q > 0).all(axis=1) | (q < 0).all(axis=1))
        found = np.full(len(q), np.inf)
        if not safe.any():
            return found.tolist()
        w = least[safe, None] / q[safe]
        m = moments.shape[1]
        gram = np.empty((len(w), m, m))
        gram[:, upper[0], upper[1]] = gram[:, upper[1], upper[0]] = (w * w) @ squares
        cross = (w @ shared).reshape(len(w), -1, m)
        size = np.sqrt(np.diagonal(gram, axis1=1, axis2=2))
        gram -= np.swapaxes(cross, 1, 2) @ cross
        scale = np.sqrt(np.maximum(np.diagonal(gram, axis1=1, axis2=2), 0.0))
        clear = (scale > 1e-5 * size).all(axis=1)
        scale[~clear] = 1.0
        gram[~clear] = np.eye(m)
        gram /= scale[:, :, None] * scale[:, None, :]
        try:
            factor = np.linalg.cholesky(gram)
        except np.linalg.LinAlgError:
            found[safe] = [self.loss(row, pivot) for row in q[safe]]
            return found.tolist()
        part = np.linalg.solve(factor, ((w @ moments) / scale)[:, :, None])[:, :, 0]
        rss = self._left - np.sum(part * part, axis=1)
        # Here rounding enters the loss itself.
        clear &= (rss > 1e-5 * self._left) & (_gram_error(size, scale, factor) * self._left <= 1e-4 * rss)
        found[safe] = rss
        for k in np.flatnonzero(safe)[~clear]:
            found[k] = self.loss(q[k], pivot)
        return found.tolist()

    def linear_constants(self) -> list[float]:
        """For each monomial, ``a`` in ``y*(m + a) = polynomial``, by least squares: exact without noise."""
        ratio = self.target / self.factor
        design = np.column_stack([self.numerators, -ratio])
        scale = np.sqrt((design * design).mean(axis=0))
        scale = np.where(scale > 0, scale, 1.0)
        solved = np.linalg.lstsq(design / scale, ratio[:, None] * self.monomials, rcond=1e-12)[0]
        return (solved[-1] / scale[-1]).tolist()

    def refine(self, j: int, constant: float, step: float, rounds: int, shrink: float) -> tuple[float, float]:
        """A descent on the constant of ``m + a``: its loss and value."""
        column = self.monomials[:, j]
        best = (self.losses(column[None] + constant, j)[0], constant)
        for _ in range(rounds):
            if not np.isfinite(best[0]):
                break
            sides = [best[1] - step, best[1] + step]
            best = min(best, *zip(self.losses(column + np.array(sides)[:, None], j), sides))
            step /= shrink
        return best


def _denominators(scan: _DenominatorScan, constants: bool = True) -> list[tuple[float, int, int | None, float]]:
    """Every denominator's loss, first monomial, second one or ``None``, and constant or sign.

    Without ``constants`` a denominator of one monomial has the constant 0.
    """
    found: list[tuple[float, int, int | None, float]] = []
    if not constants:
        found = [(scan.losses(scan.monomials[None, :, j], j)[0], j, None, 0.0) for j in range(len(scan.picks))]
    for j, linear in enumerate(scan.linear_constants() if constants else []):
        column = scan.monomials[:, j]
        middle = float(np.median(np.abs(column)))
        starts = np.array([0.1, 0.5, 1.0, 3.0, -3.0]) * middle
        losses = scan.losses(column + np.append(starts, linear)[:, None], j)
        found.append((losses.pop(), j, None, linear))
        # A descent from each start, all of them a round at a time.
        best, steps = list(zip(losses, starts.tolist())), np.abs(starts) / 4
        for _ in range(5):
            going = [k for k, (loss, _) in enumerate(best) if np.isfinite(loss)]
            values = [best[k][1] + side * steps[k] for k in going for side in (-1.0, 1.0)]
            if values:
                tried = list(zip(scan.losses(column + np.array(values)[:, None], j), values))
                for place, k in enumerate(going):
                    best[k] = min(best[k], *tried[2 * place : 2 * place + 2])
            steps = steps / 2.5
        found += [(loss, j, None, value) for loss, value in best]
    for j in range(1, len(scan.picks)):
        pairs = [(i, sign) for i in range(j) for sign in (1.0, -1.0)]
        q = np.stack([scan.monomials[:, i] + sign * scan.monomials[:, j] for i, sign in pairs])
        found += [(loss, i, j, sign) for loss, (i, sign) in zip(scan.losses(q, j), pairs)]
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
    leaves: Sequence[Node],
    inputs: np.ndarray,
    factor: np.ndarray,
    target: np.ndarray,
    seed: int | None,
    hopeless: Callable[[float], bool] = lambda rss: False,
    constants: bool = True,
) -> Iterator[list[Node]]:
    """The monomials with and without a common denominator, for the denominators that fit best.

    ``hopeless`` says of the residual sum of squares of a whole list that no
    equation from it can win; such a list is left out. ``constants`` allows
    a fitted constant in a denominator.
    """
    n_rows, n_inputs = inputs.shape
    if not 1 <= n_inputs <= 4:
        return
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(n_rows, min(n_rows, _SCAN_ROWS), replace=False))
    scan = _DenominatorScan(inputs[rows], factor[rows], target[rows])
    found = _denominators(scan, constants)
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
            if constants:
                loss, value = whole.refine(i, value, 0.05 * abs(value) + 1e-6, 14, 2.0)
            else:
                loss = whole.loss(whole.monomials[:, i], i)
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
            # The rounded constant can fit better than the one it came from.
            if hopeless(loss) and hopeless(whole.loss(whole.monomials[:, i] + value, i)):
                continue
            if value:
                inverse = _build([lambda m=first, a=value: transform("inv_shift", m, a)])
                over = [lambda t=t, q=q: combine("mul", t, q) for t in monomials for q in inverse]
            else:
                inverse = _build([lambda m=first: transform("reciprocal", m)])
                over = [lambda t=t, m=first: combine("div", t, m) for t in monomials]
        else:
            # The scan saw a sample of the rows; on the rest it may cross zero.
            q = whole.monomials[:, i] + value * whole.monomials[:, j]
            if not _one_sign(q) or hopeless(whole.loss(q, j)):
                continue
            second = _product([leaves[k] for k in whole.picks[j]])
            below = _build([lambda a=first, b=second, op="add" if value > 0 else "sub": combine(op, a, b)])
            inverse = _build([lambda q=q: transform("reciprocal", q) for q in below])
            over = [lambda t=t, q=q: combine("div", t, q) for t in monomials for q in below]
        yield monomials + inverse + _build(over)


# --------------------------------------------------------------------------- #
# The step
# --------------------------------------------------------------------------- #


def term_lists(leaves: Sequence[Node], angles: Collection[str] = ()) -> list[list[Node]]:
    """The fixed lists over these inputs, without the fractions.

    Where ``angles`` names columns, sin and cos are taken of those only, and
    with four inputs as well as with fewer.
    """
    n_inputs = len(leaves)
    turning = [leaf for leaf in leaves if not angles or leaf.column in angles]
    lists = [_monomials(leaves, 3 if n_inputs <= 3 else 2)] if 1 <= n_inputs <= 7 else []
    if turning and 1 <= n_inputs <= (4 if angles else 3):
        lists += [_angle_terms(turning), _angle_products(leaves, turning)]
    if 2 <= n_inputs <= 4:
        lists.append(_root_terms(leaves))
    return [nodes for nodes in lists if nodes]


def _best_equation(
    leaves: Sequence[Node],
    evaluate: Evaluate,
    inputs: np.ndarray,
    target: np.ndarray,
    seed: int | None,
    angles: Collection[str] = (),
    below: float = math.inf,
    constants: bool = True,
) -> tuple[float, list[Node]] | None:
    """The equation of smallest extended BIC over all the lists of these inputs, after that BIC.

    ``None`` if there is none; one that does not score ``below`` may be left out.

    A denominator and any multiple of it can fit equally well, so inputs that
    cancel out of a term are cancelled. So can ``x`` and ``sin(x)`` where
    ``x`` is small: each operator costs a little, and the plainer one is
    taken unless the data tell them apart.
    """
    best: tuple[float, list[Node]] | None = None
    total = float(np.sum((target - target.mean()) ** 2))

    def hopeless(rss: float) -> bool:
        return bic(0.99 * rss, total, len(target), 1) > (below if best is None else min(below, best[0]))

    powers = power_factor(inputs, target)
    for factors in [{}, powers] if powers else [{}]:
        factor = _factor_node(leaves, factors) if factors else None
        if factors and factor is None:
            continue
        kept = [k for k in range(len(leaves)) if k not in factors]
        rest = [leaves[k] for k in kept]
        values = np.ones(len(target)) if factor is None else evaluate(factor)
        if values is None and factor.is_leaf:  # a bare input is no term of its own here, but it can multiply one
            values = inputs[:, next(iter(factors))]
        if values is None:
            continue
        # With a factor the equation also has an intercept, which the fractions' losses leave out.
        loses = (lambda rss: False) if factors else hopeless
        fractions = fraction_lists(rest, inputs[:, kept], values, target, seed, loses, constants)
        lists = itertools.chain(term_lists(rest, angles), fractions)
        for nodes in lists if rest else [[]]:
            if factor is not None:
                nodes = [factor] + _build([lambda t=t, f=factor: _times(f, t) for t in nodes])
            pairs = [(node, column) for node in nodes if (column := evaluate(node)) is not None]
            limit = below if best is None else min(below, best[0])
            found = eliminate(np.column_stack([column for _, column in pairs]), target, below=limit) if pairs else None
            if found is None or (best is not None and found[0] >= best[0]):
                continue
            chosen = [_shortest(pairs[j][0], evaluate) for j in found[1]]
            cost = found[0] + _OPERATOR_COST * sum(node.n_operators for node in chosen)
            if best is None or cost < best[0]:
                best = (cost, chosen)
    return best


def _centred_ranks(columns: np.ndarray) -> np.ndarray:
    """Each column's ranks, spread evenly over -1 to 1; equal values share the middle of theirs."""
    rows = np.ascontiguousarray(columns.T)
    order = np.argsort(rows, axis=1, kind="stable")
    ordered = np.take_along_axis(rows, order, axis=1)
    n = rows.shape[1]
    place = np.broadcast_to(np.arange(n), rows.shape)
    starts = np.ones(rows.shape, dtype=bool)
    starts[:, 1:] = ordered[:, 1:] != ordered[:, :-1]
    middle = place.astype(float)
    if not starts.all():
        ends = np.ones(rows.shape, dtype=bool)
        ends[:, :-1] = starts[:, 1:]
        first = np.maximum.accumulate(np.where(starts, place, 0), axis=1)
        last = np.minimum.accumulate(np.where(ends, place, n)[:, ::-1], axis=1)[:, ::-1]
        middle = (first + last) / 2.0
    ranks = np.empty(rows.shape)
    np.put_along_axis(ranks, order, middle, axis=1)
    return (2.0 * ranks.T + 1.0) / n - 1.0


def _smooth_terms(ranks: np.ndarray, degree: int) -> tuple[np.ndarray, np.ndarray]:
    """Polynomials in each column and the product of each pair, and which columns each term reads.

    A column of ``k`` distinct values gets powers below ``k`` only, since
    these fit it exactly.
    """
    n_inputs = ranks.shape[1]
    levels = np.array([len(np.unique(column)) for column in ranks.T])
    square = ranks**2
    powers = [ranks, 1.5 * square - 0.5, ranks * (2.5 * square - 1.5), square * (4.375 * square - 3.75) + 0.375][:degree]
    first, second = np.triu_indices(n_inputs, 1)
    terms = np.column_stack([*powers, ranks[:, first] * ranks[:, second]])
    single = np.tile(np.eye(n_inputs, dtype=bool), degree)
    pair = np.zeros((n_inputs, len(first)), dtype=bool)
    pair[first, np.arange(len(first))] = pair[second, np.arange(len(first))] = True
    own = np.concatenate([levels > d for d in range(1, degree + 1)] + [np.ones(len(first), dtype=bool)])
    return terms[:, own], np.column_stack([single, pair])[:, own]


def _associated(ranks: np.ndarray, others: np.ndarray, limit: float = 3.5) -> bool:
    """Whether the table of two sets of ranks, each in eight equal parts, is far from that of unrelated ones.

    The chi-squared statistic, standardised by its mean and variance under
    independence, is above the limit.
    """
    parts = [np.minimum((4.0 * (values + 1.0)).astype(int), 7) for values in (ranks, others)]
    counts = np.bincount(8 * parts[0] + parts[1], minlength=64).reshape(8, 8)
    expected = np.outer(counts.sum(axis=1), counts.sum(axis=0)) / len(ranks)
    freedom = (np.count_nonzero(counts.sum(axis=1)) - 1) * (np.count_nonzero(counts.sum(axis=0)) - 1)
    used = expected > 0
    statistic = float(np.sum((counts[used] - expected[used]) ** 2 / expected[used]))
    return freedom > 0 and statistic - freedom > limit * math.sqrt(2 * freedom)


def relevant_inputs(inputs: np.ndarray, target: np.ndarray) -> list[int]:
    """The inputs the target depends on, given the others, as far as a smooth fit can tell.

    The target's ranks are fitted by polynomials in the inputs' ranks and the
    products of pairs. The input whose terms all together help least is then
    dropped, one after another, while the BIC falls. Judging an input given
    the others drops one that merely follows another, which its own
    association with the target would not. An input that acts in ways no such
    fit follows, like a sine over several periods, is put back when it is
    associated with what the fit leaves. Of more inputs than the rows can
    carry, those most associated with the target are taken first.
    The choice is a heuristic of the search: it sees the search rows only.
    The most useful input comes first.
    """
    every = math.ceil(len(target) / _SCREEN_ROWS)
    ranks, y = _centred_ranks(inputs[::every]), _centred_ranks(target[::every, None])[:, 0]
    n_rows, n_inputs = ranks.shape
    total = float(y @ y) if ranks.any() else 0.0
    widest = max((p for p in range(1, _MOST_SCREENED + 1) if p * (p + 3) <= n_rows), default=0)
    if total == 0 or widest < 2:
        return []
    chosen = np.arange(n_inputs)
    line = ranks - ranks.mean(axis=0)
    if n_inputs > widest:
        # The R^2 of a parabola in each input alone.
        curve = line**2 - (line**2).mean(axis=0)
        curve -= line * (np.sum(curve * line, axis=0) / np.maximum(np.sum(line**2, axis=0), 1e-300))
        share = sum((y @ part) ** 2 / np.maximum(np.sum(part**2, axis=0), 1e-300) for part in (line, curve))
        chosen = np.sort(np.argsort(-share, kind="stable")[:widest])
    n = len(chosen)
    terms, reads = _smooth_terms(ranks[:, chosen], 4 if n * (n + 7) <= n_rows else 2)
    terms -= terms.mean(axis=0)
    gram = terms.T @ terms
    gram[np.diag_indices_from(gram)] += 1e-8 * np.diagonal(gram).max()
    inverse = np.linalg.inv(gram)
    moments = terms.T @ y
    weights = inverse @ moments
    rss = max(total - float(weights @ moments), _RSS_FLOOR * total)
    live, order = np.ones(len(weights), dtype=bool), list(range(n))
    kept, left = None, None
    dropped: list[int] = []
    while order:
        trials = []
        for k in order:
            own = np.flatnonzero(reads[k] & live)
            step = np.linalg.solve(inverse[np.ix_(own, own)], weights[own])
            rise = max(float(weights[own] @ step), 0.0)
            trials.append((n_rows * math.log1p(rise / rss) - len(own) * math.log(n_rows), k, own, step, rise))
        change, k, own, step, rise = min(trials, key=lambda trial: trial[0])
        if change > 0 and kept is None:
            # These stay. Going on only ranks them.
            kept, left = len(order), y - terms @ np.where(live, weights, 0.0)
        # The fit without these terms, from the fit with them.
        weights = weights - inverse[:, own] @ step
        inverse = inverse - inverse[:, own] @ np.linalg.solve(inverse[np.ix_(own, own)], inverse[own, :])
        live[own] = False
        rss += rise
        order.remove(k)
        dropped.append(k)
    ranked = dropped[::-1]
    useful, others = ranked[: kept or 0], ranked[kept or 0 :]
    left = y if left is None else left
    if float(left @ left) > 1e-6 * total:
        left = _centred_ranks(left[:, None])[:, 0]
        columns = line[:, chosen] / np.maximum(np.linalg.norm(line[:, chosen], axis=0), 1e-300)
        copies = (np.abs(columns.T @ columns[:, useful]) > 0.999).any(axis=1)
        useful += [k for k in others if not copies[k] and _associated(ranks[:, chosen[k]], left)]
    return [int(chosen[k]) for k in useful]


def _full_rank(columns: Sequence[np.ndarray | None]) -> bool:
    """Whether the columns and an intercept determine every coefficient."""
    if not columns or any(column is None for column in columns):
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


def _reads_too_few(columns: Sequence[np.ndarray], others: np.ndarray, target: np.ndarray) -> bool:
    """Whether what the equation of these terms leaves is still associated with one of the other inputs."""
    if others.shape[1] > _MOST_SCREENED:
        return False
    design = np.column_stack([np.ones(len(target)), *(column / np.abs(column).max() for column in columns)])
    left = target - design @ np.linalg.lstsq(design, target, rcond=None)[0]
    if float(left @ left) <= _RSS_FLOOR * float(np.sum((target - target.mean()) ** 2)):
        return False
    ranks, left = _centred_ranks(others), _centred_ranks(left[:, None])[:, 0]
    return any(_associated(ranks[:, k], left, _IN_DOUBT) for k in range(ranks.shape[1]))


def whole_equation(
    leaves: Sequence[Node],
    evaluate: Evaluate,
    inputs: np.ndarray,
    target: np.ndarray,
    seed: int | None,
    angles: Collection[str] = (),
    constants: bool = True,
) -> list[Node]:
    """The terms of the best equation over all the lists; empty if none can be fitted.

    ``inputs`` holds the columns ``leaves`` stand for, on the rows
    ``evaluate`` reads, ``angles`` the columns known to be angles, if
    any are, and ``constants`` allows a fitted constant in a denominator. The lists shorten as inputs are added, so when only some of the
    inputs look relevant these are tried on their own first. If what their
    equation leaves is still associated with an input left out, all inputs
    are tried as well, and the few win when they fit better by an extended
    BIC that counts the ways to pick them.
    """
    if not 1 <= len(leaves) <= inputs.shape[1]:
        return []
    n_inputs = len(leaves)
    relevant = relevant_inputs(inputs, target) if n_inputs > 1 else []
    sets = [sorted(relevant)] if 0 < len(relevant) < n_inputs else []
    sets += [sorted(relevant[:size]) for size in _STRONGEST if len(relevant) > size]
    best: tuple[float, list[Node]] | None = None
    for few in sets:
        ways = 2.0 * math.log(math.comb(n_inputs, len(few)))
        limit = math.inf if best is None else best[0] - ways
        try:
            trial = _best_equation([leaves[j] for j in few], evaluate, inputs[:, few], target, seed, angles, limit, constants)
        except (FloatingPointError, np.linalg.LinAlgError):
            continue
        if trial is None or not _full_rank([evaluate(node) for node in trial[1]]):
            continue
        if best is None or trial[0] + ways < best[0]:
            best = (trial[0] + ways, trial[1])
    if best is None or len(relevant) == n_inputs or _reads_too_few(
        [evaluate(node) for node in best[1]], np.delete(inputs, relevant, axis=1), target
    ):
        limit = math.inf if best is None else best[0]
        try:
            full = _best_equation(leaves, evaluate, inputs, target, seed, angles, limit, constants)
        except (FloatingPointError, np.linalg.LinAlgError):
            # A column too large to multiply need not cost the equation found without it.
            if best is None:
                raise
            full = None
        if full is not None and (
            best is None or (full[0] <= best[0] and _full_rank([evaluate(node) for node in full[1]]))
        ):
            best = full
    return best[1] if best is not None else []
