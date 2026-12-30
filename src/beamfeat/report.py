"""One record of a fit: what it printed, on what evidence, and how it does on rows it never saw.

:meth:`~beamfeat.estimators.BeamFeatRegressor.fit_report` and
:meth:`~beamfeat.estimators.BeamFeatClassifier.fit_report` return a
:class:`FitReport`. ``print`` it to read it; :meth:`FitReport.to_dict` gives
the same record for ``json.dump``.

Without new rows the report collects what the fit already recorded. With new
rows and their targets it adds what only they can tell. The terms were chosen
on the training rows, so a p-value or an interval computed there again would
be too good; on rows that played no part the terms are fixed beforehand, and
the usual inference holds. Each term's null is tested, given the equation's
other terms for regression and against the classes for classification, with
one correction over the terms, and the regression coefficients are estimated
again by least squares with 95% intervals from HC3 standard errors. The
regression tests and intervals are approximate: their levels are nominal, and
come near as the rows that determine a term grow in number.

No report can tell whether rows are independent of the fit. One sign that they
are not is a row equal to a row of the fit in every input and in the target, and
then no term is tested. New observations can equal old ones too, where the
columns hold few values, and only the caller knows which it is: with
``independent=True`` the terms are tested on every row. Rows are never dropped
for being equal, which would choose them by their outcome and bias the scores
and the tests. That the rows were not used to choose the fit's settings, nor
repeat its experiments, is likewise for the caller to know.
"""

from __future__ import annotations

import dataclasses
import math
import warnings
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

import numpy as np

from beamfeat._rendering import _slopes
from beamfeat.extrapolation import _policy, _row_report
from beamfeat.scoring import _r2, _root_mean_square
from beamfeat.selection import (
    PermutationSelector,
    _ConditionalPermutationSelector,
    _few_rows_df,
    _orthonormal_basis,
    _residual,
)

__all__ = ["FitReport", "NewRows", "Retest", "TermReport"]

# Above this, a coefficient depends on what the other terms explain (Belsley, Kuh & Welsch, 1980).
_CONDITION = 30.0
# Below this many effective rows the conditional test can reject too often, under skewed noise (benchmarks/conditional_test/).
_FEW_ROWS = 50


@dataclass(frozen=True)
class TermReport:
    """One term of the printed equation.

    Attributes:
        formula: The term, as ``formulas()`` gives it.
        coefficient: Its coefficient in the printed equation, or one per
            class with more than two. A ``Decimal`` where float64 cannot hold
            it, as are the estimate and interval below.
        test: How the fit's screen tested it: ``"marginal"``, against the
            target on its own; ``"conditional"``, given the whole equation's
            other terms; ``None`` when no screen ran, or in a model saved by
            a version that did not record it.
        p_value: The screen's p-value; ``None`` for knockoffs, which have none.
        q_value: The p-value adjusted for every hypothesis of the screen.
        new_p_value: The p-value on the new rows, or ``None`` when the term
            was not tested, or could not be on these rows.
        new_q_value: That p-value adjusted for the equation's terms.
        new_rejected: Whether the new rows reject the term's null; ``None``
            when there is no p-value.
        new_coefficient: Regression only: the coefficient by least squares
            on the new rows.
        new_interval: Its 95% interval, for a coefficient of this set of
            terms fixed beforehand.
        effective_rows: Regression only: how many new rows the coefficient
            rests on, ``sum(d**2)**2 / sum(d**4)`` for the part ``d`` of the
            term that the other terms do not explain.
        few_rows: Regression only: whether those are fewer than 50. The test
            then rejects a true null more often than its level says, and a
            rejection is not a confirmation of the term.
        retest_p_value: The p-value of the ``parsimony_holdout`` re-test, or
            ``None`` without one.
        retest_q_value: That p-value adjusted for the terms re-tested.
    """

    formula: str
    coefficient: float | Decimal | tuple[float | Decimal, ...]
    test: str | None
    p_value: float | None
    q_value: float | None
    new_p_value: float | None = None
    new_q_value: float | None = None
    new_rejected: bool | None = None
    new_coefficient: float | Decimal | None = None
    new_interval: tuple[float | Decimal, float | Decimal] | None = None
    effective_rows: float | None = None
    few_rows: bool | None = None
    retest_p_value: float | None = None
    retest_q_value: float | None = None


@dataclass(frozen=True)
class Retest:
    """The re-test of the chosen terms on rows held back for it (``parsimony_holdout``).

    Attributes:
        test: ``"marginal"`` or ``"conditional"``, the test that ran, or the
            selector's name when it was another.
        tested: How many terms were re-tested.
        rejected: How many of their nulls were rejected.
        terms: The terms re-tested. The conditional test is of each given all
            the others here, whether or not they are in the printed equation.
        n_rows: The rows it ran on, which neither the search nor the screen saw.
        target_fdr: Its level, over the terms re-tested alone.
    """

    test: str
    tested: int
    rejected: int
    n_rows: int
    target_fdr: float
    terms: tuple[str, ...] = ()


@dataclass(frozen=True)
class NewRows:
    """The equation on rows passed to ``fit_report``.

    Attributes:
        n_rows: The number of rows.
        n_undefined: Rows on which a term is undefined, or the prediction is
            not finite. No score below counts them.
        n_flagged: Rows the extrapolation check flags, undefined ones
            included; ``None`` for a classifier.
        scores: ``"r2"`` and ``"rmse"``, or ``"accuracy"`` and
            ``"log_loss"``, of the equation itself on every defined row;
            empty without targets.
        n_scored: The number of those rows.
        n_tested: Rows the terms were tested on: the same rows, or 0 when no
            term was tested, or none could be.
        n_repeated: Rows equal to a row of the fit in every input and the
            target; ``None`` when that was not or could not be compared.
        overlap: ``"none"``, ``"some"`` or ``"all"`` of the rows, for that
            number; ``"same rows"`` when they are exactly the fit's, in any
            order; ``"unknown"`` for a model saved before 0.11.0, which holds
            no record of its rows; ``None`` without targets. ``"none"`` does
            not show the rows to be independent of the fit.
        independent: Whether the caller stated that they are.
        not_tested: Why no term was tested; ``None`` when they were, or
            without targets.
    """

    n_rows: int
    n_undefined: int
    n_flagged: int | None
    scores: dict[str, float]
    n_scored: int
    n_tested: int
    n_repeated: int | None = None
    overlap: str | None = None
    independent: bool = False
    not_tested: str | None = None


@dataclass(frozen=True)
class FitReport:
    """What ``fit_report`` returns; ``print`` it for the text.

    Attributes:
        equation: The printed equation, without its note.
        terms: One :class:`TermReport` per term.
        nodes: The size of the equation as arithmetic, ``equation_nodes_``;
            ``None`` for a classifier.
        inputs: The input columns the equation reads.
        n_inputs: The number of input columns of the fit.
        rows: How many training rows each stage used: ``"search"``, the rows
            the search ran on; ``"checked"``, those its expressions were then
            checked on, more than the first with ``max_search_rows``;
            ``"selection"``, the rows the screen tested on; ``"retest"``, those
            held back for ``parsimony_holdout``. Empty for a model saved
            before 0.11.0, which holds no record of them.
        selection_reused: Whether the screen ran on the search's own rows
            (``selection_holdout=None``, or too few rows to split), so that
            its p-values are too good.
        hypotheses: For each test, ``"marginal"`` and ``"conditional"``, how
            many nulls were ``"tested"`` and how many ``"rejected"``. One
            correction covers both. ``"not recorded"`` for a model saved by a
            version that did not name the test.
        target_fdr: The level of the screen, or ``None`` without one.
        correction: ``"by"`` (Benjamini-Yekutieli) or ``"bh"``
            (Benjamini-Hochberg), or ``None`` for a screen without p-values.
        fdr_controlled: ``fdr_controlled_``.
        fdr_scope: ``fdr_scope_``: the set the level is a statement about.
        modified_fdr: Whether the level is of the modified false discovery
            rate, which is what ``KnockoffSelector(offset=0)`` controls.
        heuristic_screen: Whether the screen was knockoffs on a classification
            target, which carry no guarantee.
        whole_equation: What became of the whole equation of ``exact_form``:
            ``"used"``, or why it was not; ``None`` for a classifier.
        retest: The :class:`Retest`, or ``None`` when none ran.
        input_test: What became of ``input_test``: ``"applied"``, or why the
            terms were used without it; ``None`` when it was not asked for.
        inputs_not_rejected: Inputs the equation reads whose null the input
            test did not reject. Not empty only when ``input_test`` was not
            applied.
        inputs_not_tested: Inputs the equation reads that the input test did
            not test, though it ran: ``input_test="equation"`` tests the
            columns of the equation it chose, and a certified term may read
            another. Not empty only when ``input_test`` was not applied.
        condition: The condition number of the standardised terms on the
            training rows: 1 when they are uncorrelated, infinite when one
            is a combination of the others.
        restrictions: What the terms need of the inputs to be defined; ``None``
            for a classifier.
        new_rows: The equation on the rows passed in, or ``None``.
    """

    equation: str
    terms: tuple[TermReport, ...]
    nodes: int | None
    inputs: tuple[str, ...]
    n_inputs: int
    rows: dict[str, int]
    selection_reused: bool
    hypotheses: dict[str, dict[str, int]]
    target_fdr: float | None
    correction: str | None
    fdr_controlled: bool | None
    fdr_scope: str | None
    whole_equation: str | None
    condition: float | None
    restrictions: tuple[str, ...] | None
    retest: Retest | None = None
    input_test: str | None = None
    inputs_not_rejected: tuple[str, ...] = ()
    inputs_not_tested: tuple[str, ...] = ()
    new_rows: NewRows | None = None
    modified_fdr: bool = False
    heuristic_screen: bool = False

    def to_dict(self) -> dict[str, Any]:
        """The record as plain Python values that ``json.dump`` accepts.

        A number that is not finite is ``None``, and one outside float64's range a string.
        """
        return _plain(dataclasses.asdict(self))

    def summary(self) -> str:
        """The report as text."""
        lines = [self.equation, self._size_line(), "", "Evidence from the fit", *self._evidence_lines()]
        if self.terms:
            lines += ["", *self._term_table()]
        if self.new_rows is not None:
            lines += ["", *self._new_lines()]
        if self.restrictions is not None:
            lines += ["", "Defined " + ("where " + "; ".join(self.restrictions) if self.restrictions else "for every input")]
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()

    def _size_line(self) -> str:
        parts = [_count(len(self.terms), "term")]
        if self.nodes is not None:
            parts.append(_count(self.nodes, "node"))
        used = f" ({', '.join(self.inputs)})" if 0 < len(self.inputs) <= 8 else ""
        return ", ".join(parts) + f", {len(self.inputs)} of {_count(self.n_inputs, 'input')}{used}"

    def _evidence_lines(self) -> list[str]:
        lines = []
        names = {"marginal": "candidates of the search, each against the target",
                 "conditional": "terms of a whole equation, each given the others (approximate)",
                 "not recorded": "candidates; this model was saved by a version that did not record the test"}
        seen = "rows the search had used" if self.selection_reused else "rows the search did not see"
        if self.hypotheses:
            count = f"{self.rows['selection']:,} " if self.rows else ""
            lines.append(f"  screen, on {count}{seen}:")
        for test, counts in self.hypotheses.items():
            what = names.get(test, f"candidates of the search, {test} test")
            lines.append(f"    {counts['rejected']} of {_count(counts['tested'], 'null')} rejected: {what}")
        again = self.retest
        if again is not None:
            what = {"conditional": "given the others (approximate)", "marginal": "against the target"}.get(
                again.test, f"by the {again.test} test")
            rows = _count(again.n_rows, "row") if again.n_rows else "rows"
            lines.append(f"  re-test, on {rows} neither had seen:")
            lines.append(f"    {again.rejected} of {_count(again.tested, 'null')} rejected: the terms chosen, each {what}")
        if not self.hypotheses:
            lines.append("  no screen ran, so no term was tested")
        elif self.fdr_controlled:
            certified = again is not None and again.rejected and self.fdr_scope in ("printed equation", "re-tested terms")
            tests = {again.test} if certified else set(self.hypotheses)
            level = "at most" if tests == {"marginal"} else "nominally"
            why = ", if the tests depend on each other positively (Benjamini-Hochberg)" if self.correction == "bh" else ""
            why += "; conditional tests are approximate" if "conditional" in tests else ""
            rate = "modified false discovery rate" if self.modified_fdr else "false discovery rate"
            lines.append(f"  {rate} {level} {self.target_fdr:g} over the {self.fdr_scope}, "
                         f"by the {'re-test' if certified else 'screen'}{why}")
            if self.fdr_scope == "re-tested terms":
                lines.append(f"    each null is about the equation with all {again.tested} terms re-tested, not the one printed")
        else:
            lines.append("  no false discovery rate is guaranteed"
                         + (": knockoffs are heuristic for classification" if self.heuristic_screen else ""))
        if self.input_test is not None:
            lines.append(f"  input test: {self.input_test}")
        if self.inputs_not_rejected:
            lines.append(f"    so the equation reads {', '.join(self.inputs_not_rejected)}, whose null was not rejected")
        if self.inputs_not_tested:
            lines.append(f"    so the equation reads {', '.join(self.inputs_not_tested)}, which it did not test")
        if self.whole_equation is not None:
            lines.append(f"  whole equation: {self.whole_equation}")
        if self.condition is not None and len(self.terms) > 1:
            text = ("not determined: a term is a combination of the others" if self.condition > 1e10
                    else f"condition number {self.condition:.3g}")
            if _CONDITION < self.condition <= 1e10:
                text += "; the terms overlap, so read them together and not one by one"
            lines.append(f"  coefficients: {text}")
        return lines

    def _term_table(self) -> list[str]:
        tested = self.new_rows is not None and self.new_rows.n_tested > 0
        intervals = any(term.new_interval is not None for term in self.terms)
        head = ["term", "coefficient", "p"]
        if self.retest is not None:
            head.append("p, re-test")
        if intervals:
            head += ["on new rows", "95% interval"]
        if tested:
            head += ["p, new rows", "null"]
        rows = [head]
        for term in self.terms:
            several = isinstance(term.coefficient, tuple)
            row = [term.formula, "per class" if several else f"{term.coefficient:.4g}", _p(term.p_value)]
            if self.retest is not None:
                row.append(_p(term.retest_p_value))
            if intervals:
                low, high = term.new_interval or (math.nan, math.nan)
                row += [_number(term.new_coefficient), f"{low:.4g} to {high:.4g}" if _finite(low) and _finite(high) else "-"]
            if tested:
                verdict = ("cannot be tested" if term.new_rejected is None
                           else "rejected" if term.new_rejected else "not rejected")
                row += [_p(term.new_p_value), verdict + (" (few rows)" if term.new_rejected and term.few_rows else "")]
            rows.append(row)
        widths = [max(len(row[i]) for row in rows) for i in range(len(head))]
        return ["  ".join([row[0].ljust(widths[0]), *(cell.rjust(w) for cell, w in zip(row[1:], widths[1:], strict=True))]).rstrip()
                for row in rows]

    def _new_lines(self) -> list[str]:
        new = self.new_rows
        matched = new.overlap in ("some", "all")
        if new.overlap == "same rows":
            lines = [f"The {_count(new.n_rows, 'row')} passed are the rows of the fit, so the scores are in-sample"]
        elif matched:
            which = "each" if new.overlap == "all" else f"{new.n_repeated:,} of them"
            lines = [f"On {_count(new.n_rows, 'row')}, {which} equal to a row of the fit in every input and the target"]
        else:
            lines = [f"On {_count(new.n_rows, 'new row')}"]
        names = {"r2": "R^2", "rmse": "RMSE", "accuracy": "accuracy", "log_loss": "log loss"}
        if new.scores:
            lines.append("  " + ", ".join(f"{names[name]} {value:.4g}" for name, value in new.scores.items())
                         + (f", on {_count(new.n_scored, 'row')}" if new.n_scored < new.n_rows else ""))
        if new.n_undefined:
            lines.append(f"  {_count(new.n_undefined, 'row')} without a prediction, left out of the scores")
        if new.n_flagged is not None:
            lines.append(f"  {_count(new.n_flagged, 'row')} flagged as extrapolation")
        if new.n_tested:
            rejected = sum(bool(term.new_rejected) for term in self.terms)
            n_tested = sum(term.new_rejected is not None for term in self.terms)
            regression = self.restrictions is not None
            against = "given the equation's others" if regression else "against the classes on its own"
            again = " again" if any(counts["rejected"] for counts in self.hypotheses.values()) else ""
            nominal = "nominal " if regression or self.correction == "bh" else ""
            lines.append(f"  {rejected} of {_count(n_tested, 'null')} rejected{again}, each term {against}, "
                         f"at {nominal}false discovery rate {self._level():g}")
            if n_tested < len(self.terms):
                lines.append(f"  {_count(len(self.terms) - n_tested, 'term')} cannot be tested on these rows")
            if regression and rejected < n_tested:
                lines.append("  not rejected: not enough evidence on these rows that the term adds to the others; "
                             "near-copies can each read so")
            few = [t.formula for t in self.terms if t.few_rows and t.new_rejected is not None]
            if few:
                lines.append(f"  fewer than {_FEW_ROWS} rows determine {', '.join(few)}: such a test can reject too often, "
                             "so a rejection does not confirm the term")
            lines.append(f"  the tests {'and intervals are approximate, and ' if regression else ''}hold only if these rows "
                         "played no part in the fit or its settings, "
                         + ("as independent=True states" if new.independent else "which this report cannot check"))
        elif new.scores and self.terms:
            lines.append(f"  no term is tested: {new.not_tested}")
            if not new.independent and new.overlap in ("some", "all", "unknown"):
                lines.append(f"  if all {new.n_rows:,} are new observations, independent=True tests the terms on them")
        return lines

    def _level(self) -> float:
        return 0.1 if self.target_fdr is None else self.target_fdr


def _count(n: int, noun: str) -> str:
    return f"{n:,} {noun}" + ("" if n == 1 else "s")


def _finite(value: float | Decimal) -> bool:
    # A Decimal stands for a number float cannot hold, which math.isfinite would call infinite.
    return value.is_finite() if isinstance(value, Decimal) else math.isfinite(value)


def _number(value: float | Decimal | None) -> str:
    return "-" if value is None or not _finite(value) else f"{value:.4g}"


def _p(value: float | None) -> str:
    return "-" if value is None else f"{value:.2g}"


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, Decimal):
        return str(value)
    return None if isinstance(value, float) and not math.isfinite(value) else value


def condition_number(standardised: np.ndarray) -> float:
    """Largest singular value of the standardised terms over the smallest; infinite when they are dependent."""
    if standardised.shape[1] == 0:
        return 1.0
    if standardised.shape[1] >= standardised.shape[0]:
        return math.inf
    singular = np.linalg.svd(standardised, compute_uv=False)
    floor = singular[0] * max(standardised.shape) * np.finfo(np.float64).eps
    return float(singular[0] / singular[-1]) if singular[-1] > floor else math.inf


def _intervals(matrix: np.ndarray, target: np.ndarray) -> list[tuple[float, tuple[float, float], float]]:
    """Each column's least-squares coefficient, its 95% interval and the rows it rests on.

    The interval uses the HC3 standard error and Student's t on one degree of
    freedom less than those rows, and at most the residual's: a coefficient
    that few rows determine has a standard error as uncertain as if there
    were no others (benchmarks/fit_report/). A column that the others explain,
    or that rests on one row, gets an infinite interval.
    """
    from scipy.stats import t

    n_rows, n_terms = matrix.shape
    # Centred first: a large common offset would leave the differences between rows below the rank tolerance.
    shifted = matrix - matrix[0]
    centred = shifted - shifted.mean(axis=0)
    peak = np.abs(centred).max(axis=0)
    # A constant column's differences are 0 exactly, since its first value was subtracted.
    scaled = centred / np.where(peak > 0, peak, 1.0)
    moved = target - target[0]
    level = max(float(np.abs(moved).max()), np.finfo(np.float64).tiny)
    y = moved / level
    found = []
    for j in range(n_terms):
        basis = _orthonormal_basis(np.column_stack([np.ones(n_rows), np.delete(scaled, j, axis=1)]))
        part = _residual(basis, scaled[:, j])
        length = float(part @ part)
        if peak[j] == 0 or length <= 1e-20 * float(scaled[:, j] @ scaled[:, j]):
            found.append((math.nan, (-math.inf, math.inf), 0.0))
            continue
        rest = _residual(basis, y)
        estimate = float(part @ rest) / length
        rows = length**2 / float(np.sum(part**4))
        leverage = np.einsum("ij,ij->i", basis, basis) + part**2 / length
        if np.any((1.0 - leverage <= 1e-12) & (np.abs(part) > 1e-10 * math.sqrt(length))):
            half = math.inf
        else:
            error = (rest - estimate * part) / np.maximum(1.0 - leverage, 1e-12)
            quantile = float(t.ppf(0.975, _few_rows_df(part, n_rows - basis.shape[1] - 1)))
            half = quantile * math.sqrt(float(np.sum((part * error) ** 2))) / length
        slope, low, high = _slopes([estimate, estimate - half, estimate + half], float(peak[j]), level)
        found.append((slope, (low, high), rows))
    return found


def _row_keys(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """A 64-bit number per row, the same for two rows equal in every input and in the target.

    Two rows that differ get the same number about once in 2**64 pairs.
    """
    keys = np.zeros(len(X), dtype=np.uint64)
    for column in (*np.asarray(X, dtype=np.float64).T, np.asarray(y, dtype=np.float64)):
        keys += np.uint64(0x9E3779B97F4A7C15)
        keys ^= (column + 0.0).view(np.uint64)  # adding 0 makes -0 and 0 the same bits
        for shift, factor in ((30, 0xBF58476D1CE4E5B9), (27, 0x94D049BB133111EB)):
            keys ^= keys >> np.uint64(shift)
            keys *= np.uint64(factor)
        keys ^= keys >> np.uint64(31)
    return keys


def _overlap(fitted: np.ndarray | None, new: np.ndarray) -> tuple[int | None, str]:
    """How many new rows equal a row of the fit, and which share of them that is.

    ``fitted`` and ``new`` are :func:`_row_keys`; ``fitted`` is ``None`` for a
    model saved before they were recorded. Whether equal rows are the fit's
    own or new observations of the same few values is not in the data, so
    this does not guess.
    """
    if fitted is None:
        return None, "unknown"
    count = int(np.count_nonzero(np.isin(new, fitted)))
    if count and len(new) == len(fitted) and np.array_equal(np.sort(new), np.sort(fitted)):
        return count, "same rows"
    return count, "none" if count == 0 else "some" if count < len(new) else "all"


def _why_not(overlap: str, independent: bool, matrix: np.ndarray, y: np.ndarray, regression: bool) -> str | None:
    """Why the terms cannot be tested on these rows, or ``None`` when they can."""
    n_rows, n_terms = matrix.shape
    if n_terms == 0:
        return "the equation has none"
    if overlap == "same rows":
        return "these rows chose it"
    if not independent and overlap in ("some", "all"):
        return "a row of the fit would test it on the data that chose it"
    if not independent and overlap == "unknown":
        return "this model was saved before 0.11.0, without the record that shows whether these are rows of the fit"
    if n_rows < n_terms + 10:
        return f"that needs {n_terms + 10} rows with a prediction, and there are {n_rows}"
    if regression and np.ptp(y) == 0:
        return "the target has one value on these rows"
    if not regression and len(np.unique(y)) < 2:
        return "these rows hold one class"
    return None


def _retest(model: Any, matrix: np.ndarray, y: np.ndarray, regression: bool, level: float) -> list[dict[str, Any]]:
    """The new rows' evidence on each term: tests with one correction, and for regression the coefficients."""
    # The correction the screen used, which a selector instance sets, and not the estimator's parameter.
    correction = getattr(model, "_correction_", None) or "by"
    kind = _ConditionalPermutationSelector if regression else PermutationSelector
    test = kind(target_fdr=level, correction=correction, random_state=model.random_state)
    test.problem_type = "regression" if regression else "classification"
    test.quiet = test.student = True
    result = test.select(matrix, y)
    chosen = set(int(i) for i in result.selected)
    found: list[dict[str, Any]] = [
        {} if i in result.untestable
        else {"new_p_value": float(result.p_values[i]), "new_q_value": float(result.q_values[i]), "new_rejected": i in chosen}
        for i in range(matrix.shape[1])]
    if regression:
        for record, (estimate, interval, rows) in zip(found, _intervals(matrix, y), strict=True):
            record.update(new_coefficient=estimate, new_interval=interval, effective_rows=rows, few_rows=rows < _FEW_ROWS)
    return found


def _on_new_rows(
    model: Any, X: np.ndarray, y: np.ndarray | None, level: float, independent: bool
) -> tuple[NewRows, list[dict[str, Any]]]:
    """Scores, flags and tests of the equation itself, before any prediction policy."""
    from sklearn.metrics import accuracy_score, log_loss

    regression = model._problem_type == "regression"
    matrix = model._apply(X, warn=False)
    defined = np.isfinite(matrix).all(axis=1)
    if regression:
        names = model._input_names(None, model.n_features_in_)
        audit = _row_report(model, X, names, _policy(model.extrapolation, names))
        defined = defined & np.isfinite(audit.raw)
        flagged = int(np.count_nonzero(audit.flagged))
    else:
        flagged = None
    scores: dict[str, float] = {}
    evidence: list[dict[str, Any]] = []
    n_repeated = overlap = why = None
    if y is not None and len(X):
        n_repeated, overlap = _overlap(
            getattr(model, "_training_keys_", None), _row_keys(X, y if regression else _codes(model, y)))
        why = _why_not(overlap, independent, matrix[defined], y[defined], regression)
    if y is not None and defined.sum() >= 2:
        truth = y[defined]
        if regression:
            raw = audit.raw[defined]
            # Over the largest value first, since the difference of two finite numbers can overflow.
            peak = max(float(np.abs(truth).max()), float(np.abs(raw).max())) or 1.0
            scores = {"r2": _r2(truth, raw), "rmse": peak * _root_mean_square(truth / peak - raw / peak)}
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                scores = {"accuracy": float(accuracy_score(truth, model.predict(X[defined])))}
                # One class has no log loss to speak of: its probability is 1 whatever the row.
                if len(model.classes_) > 1 and set(np.unique(truth)) <= set(model.classes_):
                    scores["log_loss"] = float(log_loss(truth, model.predict_proba(X[defined]), labels=model.classes_))
        if why is None:
            evidence = _retest(model, matrix[defined], truth, regression, level)
            if all(record.get("new_rejected") is None for record in evidence):
                # Of a regression only: against the classes, a constant term has p = 1.
                why = "each is constant on these rows, rests on one of them or is a combination of the others"
    n_defined = int(defined.sum())
    return NewRows(
        n_rows=len(X), n_undefined=len(X) - n_defined, n_flagged=flagged, scores=scores,
        n_scored=n_defined if scores else 0, n_tested=n_defined if evidence and why is None else 0,
        n_repeated=n_repeated, overlap=overlap, independent=independent, not_tested=why,
    ), evidence


def _codes(model: Any, y: np.ndarray) -> np.ndarray:
    """The position of each label in ``classes_``, as the fit numbered them; -1 for a class it never saw."""
    known = {label: code for code, label in enumerate(model.classes_.tolist())}
    return np.array([known.get(label, -1) for label in np.asarray(y).tolist()], dtype=np.float64)


def _new_data(model: Any, X: Any, y: Any, regression: bool) -> tuple[np.ndarray | None, np.ndarray | None]:
    """The rows passed to ``fit_report``, checked as ``predict`` and ``score`` check theirs."""
    from sklearn.utils.validation import check_consistent_length, column_or_1d

    from beamfeat.estimators import _validate_input

    if X is None:
        if y is not None:
            raise ValueError("fit_report needs X_new to go with y_new")
        return None, None
    X = _validate_input(model, X, dtype=np.float64, reset=False)
    if y is not None:
        y = column_or_1d(y)
        check_consistent_length(X, y)
        if regression:
            y = y.astype(np.float64)
            if not np.isfinite(y).all():
                raise ValueError("y_new contains NaN or infinity")
        elif any(label is None or label != label for label in y.tolist()):
            raise ValueError("y_new contains missing values")
    return X, y


def _fit_report(model: Any, X: Any, y: Any, independent: bool) -> FitReport:
    """The record of a fitted regressor or classifier.

    A model saved by an earlier version lacks some of what this one records;
    the report then says less, and guesses nothing.
    """
    from sklearn.utils.validation import check_is_fitted

    check_is_fitted(model, ["model_"])
    if not isinstance(independent, (bool, np.bool_)):
        raise TypeError(f"independent must be True or False, got {independent!r}")
    regression = model._problem_type == "regression"
    X, y = _new_data(model, X, y, regression)
    records = model.selection_report_ or []
    hypotheses: dict[str, dict[str, int]] = {}
    for record in records:
        counts = hypotheses.setdefault(record.get("test", "not recorded"), {"tested": 0, "rejected": 0})
        counts["tested"] += 1
        counts["rejected"] += bool(record["screened"])
    # Terms are matched by position and structure: a column may be named like the formula of another term.
    places = getattr(model, "_term_places_", None)
    if places is None:
        by_formula = {record["formula"]: i for i, record in enumerate(records) if record["kept"]}
        places = [by_formula.get(formula) for formula in model.feature_formulas_]
    result = model.selection_result_
    level = None if result is None else float(result.target_fdr)
    new, evidence = (None, []) if X is None else _on_new_rows(
        model, X, y, 0.1 if level is None else level, bool(independent))
    if model.model_ is None:
        coefficients = [[0.0]] * len(model.feature_formulas_)
    else:
        scale = np.where(model.scaler_.scale_ == 0, 1.0, model.scaler_.scale_)
        coefficients = [_slopes(row, float(unit)) for row, unit in zip(np.atleast_2d(model.coef_).T, scale, strict=True)]
    certified, retested, retest = model.certification_result_, {}, None
    stage_rows = dict(getattr(model, "_stage_rows_", None) or {})
    if certified is not None:
        if certified.p_values is not None:
            retested = {node.key: {"retest_p_value": float(p), "retest_q_value": float(q)}
                        for node, p, q in zip(getattr(model, "_retested_", ()), certified.p_values, certified.q_values)}
        method = {"permutation": "marginal", "conditional_permutation": "conditional"}.get(certified.method, certified.method)
        retest = Retest(test=method, tested=int(certified.n_candidates), rejected=int(certified.n_selected),
                        n_rows=stage_rows.get("retest", 0), target_fdr=float(certified.target_fdr),
                        terms=tuple(node.name for node in getattr(model, "_retested_", ())))
    terms = []
    for i, (formula, node, place) in enumerate(zip(model.feature_formulas_, model.features_, places, strict=True)):
        record = {} if place is None else records[place]
        values = tuple(coefficients[i])
        terms.append(TermReport(
            formula=formula, coefficient=values[0] if len(values) == 1 else values, test=record.get("test"),
            p_value=record.get("p_value"), q_value=record.get("q_value"), **retested.get(node.key, {}),
            **(evidence[i] if evidence else {}),
        ))
    used = set().union(*(node.columns() for node in model.features_)) if model.features_ else set()
    missed = {row["column"] for row in (model.input_report_ or []) if not row["null_rejected"]
              and ("formula" not in row or row["formula"] in model.feature_formulas_)}
    by_column = [row["column"] for row in (model.input_report_ or []) if "formula" not in row]
    untested = used - set(by_column) if by_column else set()
    names = model._input_names(None, model.n_features_in_)
    return FitReport(
        equation=model.equation(note=False) if regression else model.equation().removesuffix(model._parsimony_note()),
        terms=tuple(terms), nodes=model.equation_nodes_ if regression else None,
        inputs=tuple(name for name in names if name in used), n_inputs=len(names), rows=stage_rows,
        selection_reused=bool(hypotheses) and model._holdout_rows_ is None, hypotheses=hypotheses, target_fdr=level,
        correction=getattr(model, "_correction_", None), fdr_controlled=model.fdr_controlled_, fdr_scope=model.fdr_scope_,
        whole_equation=getattr(model, "_whole_status_", None) if regression else None,
        condition=getattr(model, "_condition_", None),
        restrictions=tuple(r.condition for r in model.domain_report().restrictions) if regression else None,
        retest=retest, input_test=getattr(model, "_input_status_", None), inputs_not_rejected=tuple(name for name in names if name in used & missed),
        inputs_not_tested=tuple(name for name in names if name in untested),
        new_rows=new, modified_fdr=bool(getattr(model, "_modified_fdr_", False)),
        heuristic_screen=model._heuristic_screen(),
    )
