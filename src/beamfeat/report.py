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
again by least squares with 95% intervals from HC3 standard errors.
"""

from __future__ import annotations

import dataclasses
import math
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np

from beamfeat.selection import (
    PermutationSelector,
    _ConditionalPermutationSelector,
    _orthonormal_basis,
    _residual,
)

__all__ = ["FitReport", "NewRows", "TermReport"]

# Above this, a coefficient depends on what the other terms explain (Belsley, Kuh & Welsch, 1980).
_CONDITION = 30.0
# Below this many effective rows the conditional test rejects too often (benchmarks/conditional_test/).
_FEW_ROWS = 50


@dataclass(frozen=True)
class TermReport:
    """One term of the printed equation.

    Attributes:
        formula: The term, as ``formulas()`` gives it.
        coefficient: Its coefficient in the printed equation, or one per
            class with more than two.
        test: How the fit's screen tested it: ``"marginal"``, against the
            target on its own; ``"conditional"``, given the whole equation's
            other terms; ``None`` when no screen ran.
        p_value: The screen's p-value.
        q_value: The p-value adjusted for every hypothesis of the screen.
        new_p_value: The p-value on the new rows, or ``None``.
        new_q_value: That p-value adjusted for the equation's terms.
        new_rejected: Whether the new rows reject the term's null.
        new_coefficient: Regression only: the coefficient by least squares
            on the new rows.
        new_interval: Its 95% interval, for a coefficient of this set of
            terms fixed beforehand.
        effective_rows: Regression only: how many new rows the coefficient
            rests on, ``sum(d**2)**2 / sum(d**4)`` for the part ``d`` of the
            term that the other terms do not explain.
    """

    formula: str
    coefficient: float | tuple[float, ...]
    test: str | None
    p_value: float | None
    q_value: float | None
    new_p_value: float | None = None
    new_q_value: float | None = None
    new_rejected: bool | None = None
    new_coefficient: float | None = None
    new_interval: tuple[float, float] | None = None
    effective_rows: float | None = None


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
            ``"log_loss"``, of the equation itself on the defined rows; empty
            without targets.
        n_tested: Rows the terms were tested on, or 0 when they were not.
        training_rows: The rows are the very ones of the fit, so the scores
            are in-sample and no term is tested.
    """

    n_rows: int
    n_undefined: int
    n_flagged: int | None
    scores: dict[str, float]
    n_tested: int
    training_rows: bool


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
        rows: How many training rows each stage used: ``"search"``,
            ``"selection"`` and ``"retest"``.
        hypotheses: For each test, ``"marginal"`` and ``"conditional"``, how
            many nulls were ``"tested"`` and how many ``"rejected"``. One
            correction covers both.
        target_fdr: The level of the screen, or ``None`` without one.
        fdr_controlled: ``fdr_controlled_``.
        fdr_scope: ``fdr_scope_``: the set the level is a statement about.
        whole_equation: What became of the whole equation of ``exact_form``:
            ``"used"``, or why it was not; ``None`` for a classifier.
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
    hypotheses: dict[str, dict[str, int]]
    target_fdr: float | None
    fdr_controlled: bool | None
    fdr_scope: str | None
    whole_equation: str | None
    condition: float | None
    restrictions: tuple[str, ...] | None
    new_rows: NewRows | None = None

    def to_dict(self) -> dict[str, Any]:
        """The record as plain Python values that ``json.dump`` accepts; a number that is not finite is ``None``."""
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
                 "conditional": "terms of a whole equation, each given the others (approximate)"}
        for test, counts in self.hypotheses.items():
            what = names.get(test, f"candidates of the search, {test} test")
            lines.append(f"  {counts['rejected']} of {_count(counts['tested'], 'null')} rejected: {what}")
        if not self.hypotheses:
            lines.append("  no screen ran, so no term was tested")
        elif self.fdr_controlled:
            retested = self.fdr_scope == "printed equation" and self.rows["retest"]
            lines.append(f"  false discovery rate at most {self.target_fdr:g} over the {self.fdr_scope}, "
                         f"tested on {_count(retested or self.rows['selection'], 'row')} the search did not see")
        else:
            lines.append("  no false discovery rate is guaranteed")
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
        if intervals:
            head += ["on new rows", "95% interval"]
        if tested:
            head += ["p, new rows", "null"]
        rows = [head]
        for term in self.terms:
            several = isinstance(term.coefficient, tuple)
            row = [term.formula, "per class" if several else f"{term.coefficient:.4g}", _p(term.p_value)]
            if intervals:
                low, high = term.new_interval or (math.nan, math.nan)
                row += [_number(term.new_coefficient), f"{low:.4g} to {high:.4g}" if math.isfinite(high - low) else "-"]
            if tested:
                row += [_p(term.new_p_value), "rejected" if term.new_rejected else "not rejected"]
            rows.append(row)
        widths = [max(len(row[i]) for row in rows) for i in range(len(head))]
        return ["  ".join([row[0].ljust(widths[0]), *(cell.rjust(w) for cell, w in zip(row[1:], widths[1:], strict=True))]).rstrip()
                for row in rows]

    def _new_lines(self) -> list[str]:
        new = self.new_rows
        if new.training_rows:
            lines = [f"The {_count(new.n_rows, 'row')} passed are those of the fit: the scores are in-sample and no term is tested"]
        else:
            lines = [f"On {_count(new.n_rows, 'new row')}"]
        names = {"r2": "R^2", "rmse": "RMSE", "accuracy": "accuracy", "log_loss": "log loss"}
        if new.scores:
            lines.append("  " + ", ".join(f"{names[name]} {value:.4g}" for name, value in new.scores.items()))
        if new.n_undefined:
            lines.append(f"  {_count(new.n_undefined, 'row')} without a prediction, left out of the scores")
        if new.n_flagged is not None:
            lines.append(f"  {_count(new.n_flagged, 'row')} flagged as extrapolation")
        if new.n_tested:
            rejected = sum(bool(term.new_rejected) for term in self.terms)
            against = "given the equation's others" if self.restrictions is not None else "against the classes on its own"
            lines.append(f"  {rejected} of {_count(len(self.terms), 'null')} rejected again, each term {against}, "
                         f"at false discovery rate {self._level():g}")
            if against.startswith("given") and rejected < len(self.terms):
                lines.append("  not rejected: the others do about as well without that term; near-copies can each read so")
            few = [t.formula for t in self.terms if t.effective_rows is not None and t.effective_rows < _FEW_ROWS]
            if few:
                lines.append(f"  fewer than {_FEW_ROWS} rows determine {', '.join(few)}: its test rejects too often")
        elif new.scores and not new.training_rows and self.terms:
            lines.append("  too few rows to test the terms")
        return lines

    def _level(self) -> float:
        return 0.1 if self.target_fdr is None else self.target_fdr


def _count(n: int, noun: str) -> str:
    return f"{n:,} {noun}" + ("" if n == 1 else "s")


def _number(value: float | None) -> str:
    return "-" if value is None or not math.isfinite(value) else f"{value:.4g}"


def _p(value: float | None) -> str:
    return "-" if value is None else f"{value:.2g}"


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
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

    The interval uses the HC3 standard error and Student's t. A column that
    the others explain, or that rests on one row, gets an infinite interval.
    """
    from scipy.stats import t

    n_rows, n_terms = matrix.shape
    peak = np.abs(matrix).max(axis=0)
    scaled = matrix / np.where(peak > 0, peak, 1.0)
    level = max(float(np.abs(target).max()), np.finfo(np.float64).tiny)
    y = target / level
    quantile = float(t.ppf(0.975, n_rows - n_terms - 1))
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
        leverage = np.einsum("ij,ij->i", basis, basis) + part**2 / length
        if np.any((1.0 - leverage <= 1e-12) & (np.abs(part) > 1e-10 * math.sqrt(length))):
            half = math.inf
        else:
            error = (rest - estimate * part) / np.maximum(1.0 - leverage, 1e-12)
            half = quantile * math.sqrt(float(np.sum((part * error) ** 2))) / length
        unit = level / float(peak[j])
        found.append((estimate * unit, ((estimate - half) * unit, (estimate + half) * unit),
                      length**2 / float(np.sum(part**4))))
    return found


def _same_rows(model: Any, matrix: np.ndarray) -> bool:
    """Whether these are the rows of the fit: as many, with the same mean of every term to the last bit."""
    from sklearn.preprocessing import StandardScaler

    if model.scaler_ is None or len(matrix) != model.scaler_.n_samples_seen_ or not np.isfinite(matrix).all():
        return False
    return np.array_equal(StandardScaler().fit(matrix).mean_, model.scaler_.mean_)


def _retest(model: Any, matrix: np.ndarray, y: np.ndarray, regression: bool, level: float) -> list[dict[str, Any]]:
    """The new rows' evidence on each term: tests with one correction, and for regression the coefficients."""
    n_rows, n_terms = matrix.shape
    if n_rows < n_terms + 10 or (np.ptp(y) == 0 if regression else len(np.unique(y)) < 2):
        return []
    correction = getattr(model, "selection_correction", "by")
    kind = _ConditionalPermutationSelector if regression else PermutationSelector
    test = kind(target_fdr=level, correction=correction, random_state=model.random_state)
    test.problem_type = "regression" if regression else "classification"
    test.quiet = True
    result = test.select(matrix, y)
    chosen = set(int(i) for i in result.selected)
    found = [{"new_p_value": float(result.p_values[i]), "new_q_value": float(result.q_values[i]), "new_rejected": i in chosen}
             for i in range(n_terms)]
    if regression:
        for record, (estimate, interval, rows) in zip(found, _intervals(matrix, y), strict=True):
            record.update(new_coefficient=estimate, new_interval=interval, effective_rows=rows)
    return found


def _on_new_rows(model: Any, X: np.ndarray, y: np.ndarray | None, level: float) -> tuple[NewRows, list[dict[str, Any]]]:
    """Scores, flags and tests of the equation itself, before any prediction policy."""
    from sklearn.metrics import accuracy_score, log_loss, r2_score

    regression = model._problem_type == "regression"
    matrix = model._apply(X, warn=False)
    defined = np.isfinite(matrix).all(axis=1)
    if regression:
        audit = model.extrapolation_report(X)
        defined = defined & np.isfinite(audit.raw)
        flagged = int(np.count_nonzero(audit.flagged))
    else:
        flagged = None
    training = _same_rows(model, matrix)
    scores: dict[str, float] = {}
    evidence: list[dict[str, Any]] = []
    if y is not None and defined.sum() >= 2:
        truth = y[defined]
        if regression:
            raw = audit.raw[defined]
            scores = {"r2": float(r2_score(truth, raw)), "rmse": float(np.sqrt(np.mean((truth - raw) ** 2)))}
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                scores = {"accuracy": float(accuracy_score(truth, model.predict(X[defined])))}
                if set(np.unique(truth)) <= set(model.classes_):
                    scores["log_loss"] = float(log_loss(truth, model.predict_proba(X[defined]), labels=model.classes_))
        if not training and matrix.shape[1]:
            evidence = _retest(model, matrix[defined], truth, regression, level)
    return NewRows(
        n_rows=len(X), n_undefined=int(len(X) - defined.sum()), n_flagged=flagged, scores=scores,
        n_tested=int(defined.sum()) if evidence else 0, training_rows=training,
    ), evidence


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
    return X, y


def _fit_report(model: Any, X: Any, y: Any) -> FitReport:
    """The record of a fitted regressor or classifier."""
    from sklearn.utils.validation import check_is_fitted

    check_is_fitted(model, ["model_"])
    regression = model._problem_type == "regression"
    X, y = _new_data(model, X, y, regression)
    records = model.selection_report_ or []
    hypotheses: dict[str, dict[str, int]] = {}
    for record in records:
        counts = hypotheses.setdefault(record["test"], {"tested": 0, "rejected": 0})
        counts["tested"] += 1
        counts["rejected"] += bool(record["screened"])
    # A formula the search and the whole equation both hold has two records; the kept one is the term's.
    kept = {record["formula"]: record for record in records if record["kept"]}
    result = model.selection_result_
    level = None if result is None else float(result.target_fdr)
    new, evidence = (None, []) if X is None else _on_new_rows(model, X, y, 0.1 if level is None else level)
    if model.model_ is None:
        coefficients = np.zeros((1, len(model.feature_formulas_)))
    else:
        coefficients = np.atleast_2d(model.coef_) / model.scaler_.scale_
    terms = []
    for i, formula in enumerate(model.feature_formulas_):
        record = kept.get(formula, {})
        values = tuple(float(v) for v in coefficients[:, i])
        terms.append(TermReport(
            formula=formula, coefficient=values[0] if len(values) == 1 else values, test=record.get("test"),
            p_value=record.get("p_value"), q_value=record.get("q_value"), **(evidence[i] if evidence else {}),
        ))
    used = set().union(*(node.columns() for node in model.features_)) if model.features_ else set()
    names = model._input_names(None, model.n_features_in_)
    return FitReport(
        equation=model.equation(note=False) if regression else model.equation().removesuffix(model._parsimony_note()),
        terms=tuple(terms), nodes=model.equation_nodes_ if regression else None,
        inputs=tuple(name for name in names if name in used), n_inputs=len(names), rows=dict(model._stage_rows_),
        hypotheses=hypotheses, target_fdr=level, fdr_controlled=model.fdr_controlled_, fdr_scope=model.fdr_scope_,
        whole_equation=model._whole_status_ if regression else None, condition=model._condition_,
        restrictions=tuple(r.condition for r in model.domain_report().restrictions) if regression else None, new_rows=new,
    )
