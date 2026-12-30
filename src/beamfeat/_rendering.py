"""Text and LaTeX renderings of a fitted model, and the records behind them.

The regressor's and classifier's ``equation`` and ``latex`` methods, and the
equation list of :meth:`~beamfeat.estimators.BeamFeatRegressor.equations`,
format their output here, so the renderings cannot drift apart in their
arithmetic or their formatting.
"""

from __future__ import annotations

import math
import numbers
from decimal import Decimal, localcontext
from typing import Any

import numpy as np
from sklearn.utils.validation import check_is_fitted

from beamfeat.expression import Node, _import_sympy


def _label(value: Any) -> str:
    """Display a class label as the plain value, not a numpy scalar repr."""
    if isinstance(value, np.generic):
        value = value.item()
    return repr(value)


_EQUATION_STYLES = ("significant", "fixed", "scientific")


def _check_equation_format(precision: int, style: str) -> None:
    """Validate the shared formatting options of the ``equation`` methods."""
    if precision < 1:
        raise ValueError(f"precision must be a positive integer, got {precision!r}")
    if style not in _EQUATION_STYLES:
        raise ValueError(f"style must be one of {_EQUATION_STYLES}, got {style!r}")


def _format_coefficient(value: float, precision: int, style: str) -> str:
    """Format one number for equation output without ever displaying it as zero.

    ``significant`` and ``scientific`` are the plain ``g`` and ``e`` formats.
    ``fixed`` gives aligned decimal places, except that a nonzero value
    which would round to ``0.0000`` falls back to significant figures: a
    printed zero on a live coefficient misstates the model, which is worse
    than a change of notation mid-equation.
    """
    if style == "significant":
        return f"{value:.{precision}g}"
    if style == "scientific":
        return f"{value:.{precision}e}"
    text = f"{value:.{precision}f}"
    if value != 0.0 and float(text) == 0.0:
        return f"{value:.{precision}g}"
    return text


# A constant below this share of the numbers it is the difference of is their rounding error.
_CANCELLED = 8 * float(np.finfo(float).eps)
_SMALLEST_NORMAL = float(np.finfo(float).tiny)


def _slopes(values: Any, scale: float, factor: float = 1.0) -> list[Any]:
    """Each value times ``factor`` over ``scale``: floats, or Decimals for all when one is too large or small for float64."""
    values = [float(value) for value in values]
    with np.errstate(all="ignore"):
        found = [float(np.float64(value) * (np.float64(factor) / np.float64(scale))) for value in values]
    held = all(
        (math.isfinite(slope) or not math.isfinite(value)) and (abs(slope) >= _SMALLEST_NORMAL or value == 0.0)
        for slope, value in zip(found, values)
    )
    if held:
        return found
    with localcontext() as ctx:
        ctx.prec, ctx.Emax, ctx.Emin = 60, 999999, -999999
        unit = Decimal.from_float(float(factor)) / Decimal.from_float(float(scale))
        return [+(Decimal.from_float(value) * unit) for value in values]


def _linear_terms(
    coefficients: np.ndarray, intercept: float, scaler, max_terms: int | None, *, include_zeros: bool = False
) -> tuple[list[tuple[int, float]], float]:
    """The terms of a fitted standardised linear model, on raw features.

    Undoes the scaler so the coefficients apply to the raw feature values.
    Terms are ordered by standardised coefficient magnitude -- the
    scale-free measure of importance -- since raw magnitude reflects the
    feature's units: a raw coefficient of 3e-07 on a large-valued feature
    can carry the whole model. For the same reason only exactly-zero terms
    are omitted. The symbolic export keeps even those terms to preserve
    their input domains. Shared by the text and LaTeX renderings of the regressor
    and the classifier so they cannot drift in the de-standardisation
    arithmetic.

    Returns ``(index, raw coefficient)`` pairs in display order and the
    constant.
    """
    standardised = np.asarray(coefficients, dtype=np.float64)
    scale = np.where(scaler.scale_ == 0, 1.0, scaler.scale_)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        raw_coefficients = standardised / scale

    order = np.argsort(-np.abs(standardised))
    if max_terms is not None:
        order = order[:max_terms]
    # Terms left out by max_terms are held at their training mean, so the
    # constant carries their average contribution rather than dropping it:
    # a term such as 5*log(x) with mean 8 would otherwise shift every value
    # the shortened equation gives by 40.
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        shares = raw_coefficients[order] * scaler.mean_[order]
        offset = float(intercept - np.sum(shares))
        # What cancels to rounding error is zero, as is a rounded-off intercept.
        if math.isfinite(offset) and abs(offset) <= _CANCELLED * (abs(intercept) + float(np.sum(np.abs(shares)))):
            offset = 0.0
    kept = raw_coefficients[order]
    # A slope too small for float64 would print as no term at all.
    held = np.isfinite(kept) & ((np.abs(kept) >= _SMALLEST_NORMAL) | (standardised[order] == 0.0))
    if held.all() and math.isfinite(offset):
        terms = [
            (int(index), float(raw_coefficients[index]))
            for index in order
            if include_zeros or raw_coefficients[index] != 0.0
        ]
        return terms, offset
    return _exact_linear_terms(standardised, intercept, scaler.mean_, scale, order, include_zeros=include_zeros)


def _exact_linear_terms(
    standardised: np.ndarray,
    intercept: float,
    mean: np.ndarray,
    scale: np.ndarray,
    order: np.ndarray,
    *,
    include_zeros: bool,
) -> tuple[list[tuple[int, Any]], Any]:
    """De-standardise in extended Decimal precision when float64 overflows, underflows or cancels."""
    with localcontext() as ctx:
        ctx.prec = 60
        ctx.Emax = 999999
        ctx.Emin = -999999
        offset_d = Decimal.from_float(float(intercept))
        terms: list[tuple[int, Any]] = []
        for index in order:
            idx = int(index)
            raw_d = Decimal.from_float(float(standardised[idx])) / Decimal.from_float(float(scale[idx]))
            offset_d -= raw_d * Decimal.from_float(float(mean[idx]))
            raw_f = float(raw_d)
            value: Any = raw_f if math.isfinite(raw_f) and (abs(raw_f) >= _SMALLEST_NORMAL or not raw_d) else raw_d
            if include_zeros or value != 0.0:
                terms.append((idx, value))
        offset_f = float(offset_d)
        offset: Any = offset_f if math.isfinite(offset_f) else offset_d
    return terms, offset


def _render_linear_equation(
    lhs: str,
    coefficients: np.ndarray,
    intercept: float,
    scaler,
    formulas: list[str],
    precision: int,
    max_terms: int | None,
    style: str,
) -> str:
    """Render a fitted standardised linear model as an equation on raw features.

    The terms and constant are those of :func:`_linear_terms`, and no
    ``style`` displays a nonzero coefficient as zero (see
    ``_format_coefficient``). A coefficient of exactly 1 and a constant of
    exactly 0 are left out. Shared by the regressor's ``equation`` and the
    classifier's log-odds ``equation`` so the two cannot drift in
    formatting.
    """
    terms, offset = _linear_terms(coefficients, intercept, scaler, max_terms)
    parts = []
    for index, coefficient in terms:
        sign = "-" if coefficient < 0 else "+"
        factor = "" if _is_one(coefficient) else _format_coefficient(abs(coefficient), precision, style) + "*"
        parts.append(f" {sign} {factor}{formulas[index]}")

    body = "".join(parts).lstrip()
    body = body.removeprefix("+ ")
    offset_sign = "-" if offset < 0 else "+"
    constant = f" {offset_sign} {_format_coefficient(abs(offset), precision, style)}" if offset else ""
    return (
        f"{lhs} = {body}{constant}"
        if body
        else f"{lhs} = {_format_coefficient(offset, precision, style)}"
    )


def _is_one(coefficient: Any) -> bool:
    """Whether a coefficient is 1 or -1, to the rounding of undoing the scaler."""
    return abs(abs(float(coefficient)) - 1.0) <= _CANCELLED


_LATEX_TEXT_ESCAPES = str.maketrans({
    "\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "$": r"\$", "&": r"\&",
    "#": r"\#", "%": r"\%", "_": r"\_", "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
})


def _latex_text(text: str) -> str:
    """Set plain text in LaTeX math, escaping the characters LaTeX reserves."""
    return r"\text{" + text.translate(_LATEX_TEXT_ESCAPES) + "}"


def _latex_number(text: str) -> str:
    """Rewrite a number formatted by ``_format_coefficient`` as LaTeX.

    E-notation becomes a power of ten, so ``3.2e-07`` reads
    ``3.2 \\times 10^{-7}``; other numbers are already valid LaTeX.
    """
    mantissa, marker, exponent = text.partition("e")
    if not marker or not exponent.lstrip("+-").isdigit():
        return text
    return rf"{mantissa} \times 10^{{{int(exponent)}}}"


def _latex_label(value: Any) -> str:
    """A class label in LaTeX: numbers as they are, anything else as text."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, numbers.Number) and not isinstance(value, bool):
        return repr(value)
    return _latex_text(str(value))


def _latex(expression: Any) -> str:
    """``sympy.latex`` of a feature, with an indicator ``[x = c]`` written as that, not as cases.

    :func:`~beamfeat.expression.category_indicator` is ``Piecewise((1, Eq(x, c)),
    (0, True))`` in sympy, which ``sympy.latex`` sets as a two-line ``cases``
    block in brackets; an Iverson bracket says the same in one line.
    """
    sympy = _import_sympy()
    from sympy.printing.latex import LatexPrinter

    def indicator(expr: Any) -> tuple[Any, Any] | None:
        if not isinstance(expr, sympy.Piecewise) or len(expr.args) != 2:
            return None
        (value, condition), (otherwise, rest) = expr.args
        if value == 1 and otherwise == 0 and rest == sympy.true and isinstance(condition, sympy.Eq):
            return condition.args
        return None

    class _Printer(LatexPrinter):
        def _print_Piecewise(self, expr: Any) -> str:
            sides = indicator(expr)
            if sides is None:
                return super()._print_Piecewise(expr)
            return rf"\left[{self._print(sides[0])} = {self._print(sides[1])}\right]"

        def _needs_mul_brackets(self, expr: Any, first: bool = False, last: bool = False) -> bool:
            return indicator(expr) is None and super()._needs_mul_brackets(expr, first, last)

    return _Printer().doprint(expression)


def _render_linear_latex(
    coefficients: np.ndarray,
    intercept: float,
    scaler,
    expressions: list[Any],
    precision: int,
    max_terms: int | None,
    style: str,
) -> str:
    """The right-hand side of :func:`_render_linear_equation`, in LaTeX.

    The terms, their order and the formatted coefficients are the same as
    in the text equation; each feature is rendered by ``sympy.latex`` from
    its sympy form in ``expressions``, and parenthesised when it is a sum or
    starts with a sign, so the coefficient multiplies all of it.
    """
    sympy = _import_sympy()

    terms, offset = _linear_terms(coefficients, intercept, scaler, max_terms)
    parts = []
    for index, coefficient in terms:
        sign = "-" if coefficient < 0 else "+"
        feature = _latex(expressions[index])
        if isinstance(expressions[index], sympy.Add) or feature.startswith("-"):
            feature = rf"\left({feature}\right)"
        # A feature that starts with a digit would run into the coefficient.
        joiner = r" \cdot " if feature[:1].isdigit() else " "
        number = _latex_number(_format_coefficient(abs(coefficient), precision, style))
        parts.append(f" {sign} {feature}" if _is_one(coefficient) else f" {sign} {number}{joiner}{feature}")

    body = "".join(parts).lstrip()
    body = body.removeprefix("+ ")
    if not body:
        return _latex_number(_format_coefficient(offset, precision, style))
    if not offset:
        return body
    offset_sign = "-" if offset < 0 else "+"
    return f"{body} {offset_sign} {_latex_number(_format_coefficient(abs(offset), precision, style))}"


def _equation_list(
    nodes: list[Node], path: tuple[list[int], list[float], int], fitted: list[Node]
) -> list[dict]:
    """Build the records of :attr:`equations_` from a forward path.

    ``nodes`` are the screening candidates the path indexes, and ``fitted``
    the features the model was fitted on; the record whose terms are exactly
    those is marked as the model, and no record is when none matches.
    """
    order, scores, _ = path
    fitted_keys = {node.key for node in fitted}
    terms = [nodes[index] for index in order]
    names = [node.name for node in terms]
    records: list[dict] = []
    complexity = 0
    for size, (node, score) in enumerate(zip(terms, scores), start=1):
        complexity += _tree_size(node) + 1
        records.append({
            "n_terms": size,
            "complexity": complexity,
            # The path's historical size includes coefficients. Add the
            # intercept and one multiplication and addition per term.
            "equation_nodes": 1 + complexity + 2 * size,
            "r2": float(score),
            "formulas": names[:size],
            "features": tuple(terms[:size]),
            "model": size == len(fitted_keys)
            and {term.key for term in terms[:size]} == fitted_keys,
        })
    return records


def _tree_size(node: Node) -> int:
    """Number of nodes in the expression tree of ``node``.

    Operators, input columns and fitted constants each count one, and a
    subexpression counts each time it appears, as it does in the printed
    formula. Unlike :attr:`~beamfeat.expression.Node.size`, which counts a
    shared node once.
    """
    own = 1 if node.const is None else 2
    return own + sum(_tree_size(child) for child in node.children)


# The level whose stopping point the equation shows beside the default
# forward step's (see _EquationsMixin._alpha_hint).
_HINT_ALPHA = 0.05


class _EquationsMixin:
    """The equation list, and the notes the renderings of a fit share.

    Mixed into the estimators' base class, whose fitted attributes it
    reads: ``equations_``, ``selection_result_``, ``certification_result_``,
    ``fdr_controlled_``, ``fdr_scope_`` and ``n_features_out_``.
    """

    def _alpha_hint(self, of_these: bool) -> str:
        """Where ``parsimony_alpha=0.05`` would stop, when it would print fewer terms; empty otherwise.

        Set by a fit at the default forward step, without ``parsimony_alpha``
        or a re-test: the step with that level would add the same terms in
        the same order and stop at the first whose gain fails to reject the
        null of chance. For regression it gives the in-sample R^2 on the
        selection rows of both equations, from :attr:`equations_`.
        """
        stop = getattr(self, "_alpha_stop_", None)
        marked = [record for record in (getattr(self, "equations_", None) or []) if record["model"]]
        if stop is None or not marked or stop >= marked[0]["n_terms"]:
            return ""
        kept = marked[0]["n_terms"]
        text = f"parsimony_alpha={_HINT_ALPHA:g} prints {stop}" + (f" of these {kept} terms" if of_these else "")
        if self._problem_type == "classification":
            return text
        r2 = {record["n_terms"]: record["r2"] for record in self.equations_}
        return f"{text}, selection-row R^2 {r2[stop]:.3f} against {r2[kept]:.3f}"

    def _parsimony_note(self) -> str:
        """Suffix for ``equation()`` when the printed terms are a strict subset, or :meth:`_alpha_hint` would cut them.

        Without the hint, empty whenever the printed terms *are* the
        certified ones, which is what :attr:`fdr_scope_` already decides.
        """
        if getattr(self, "fdr_scope_", None) != "screened set":
            hint = self._alpha_hint(of_these=True)
            return f"   [{hint}]" if hint else ""
        screened, kept = int(self.selection_result_.n_selected), int(self.n_features_out_)
        # A subset can also arise without the parsimony step, when a screened
        # expression cannot be evaluated on the full training data; pointing
        # that caller at parsimony=None would be advice they have taken.
        dropped = int(getattr(self, "_inputs_dropped_", 0))
        # parsimony=None leaves the whole equation out, and exact_form=True refuses it.
        exact = getattr(self, "whole_equation_used_", False) or getattr(self, "exact_form", False) is True
        # Without a whole equation's terms the correction is over fewer nulls, so how many it rejects is not known here.
        beside = any(record.get("test") == "conditional" for record in self.selection_report_ or [])
        every = "every term it certifies" if beside else f"all {screened - dropped}"
        remedy = "" if self.parsimony is None or exact else f"; parsimony=None prints {every}"
        if self._penalized_forward():
            listed = len(self.equations_)
            remedy = f"; equations() lists {f'all {listed}' if listed == screened - dropped else listed}"
        if dropped:
            remedy += f"; input_test dropped {dropped}"
        hint = self._alpha_hint(of_these=False)
        if hint:
            remedy += f"; {hint}"
        return f"   [{kept} of {screened} certified terms{remedy}]"

    def _latex_parsimony_note(self) -> str:
        """:meth:`_parsimony_note` as LaTeX text, or empty when it is."""
        note = self._parsimony_note().strip()
        return rf" \quad {_latex_text(note)}" if note else ""

    def _path_lhs(self) -> str:
        """Left-hand side naming the modelled quantity in :meth:`equations`."""
        return "y"

    def equations(self, precision: int = 4, max_n_terms: int | None = None) -> str:
        """Return the forward path through the screened set, one equation per size.

        Line ``k`` holds the ``k`` terms the greedy forward step of
        ``parsimony="forward"`` would fit if it stopped there, with its
        complexity, the in-sample R^2 of a least-squares fit of those terms
        on the rows screening used, and the R^2 its last term added. The
        line holding the returned features is marked ``*``; at the default
        settings it is the first line whose successor adds less than
        ``parsimony_tol``. At the default forward step, the line where
        ``parsimony_alpha=0.05`` would stop is marked ``a`` when it holds
        fewer terms. The records behind the text are :attr:`equations_`.

        Each line is written ``y ~ a + b``: a linear model in those terms,
        without coefficients, since only the marked line has fitted ones,
        which the regressor's and classifier's ``equation()`` prints. For classification the R^2 is that of
        0/1 class indicators, one per class, the ranking heuristic the
        forward step uses, and not a classification metric.

        The FDR guarantee covers the screened set, the last line, and not an
        equation chosen from this list: every line is a subset of the
        screened set chosen on the rows screening used, as the features
        returned at the default settings are. The output says so in its last
        line.

        Args:
            precision: Decimal places for R^2, and significant figures for
                its gain.
            max_n_terms: If set, show only the equations with at most this
                many terms, and the marked lines whatever their size. The
                remaining lines are elided as ``...``.

        Returns:
            The list as text, or a one-line explanation when nothing was
            screened.
        """
        check_is_fitted(self, ["equations_"])
        _check_equation_format(precision, "significant")
        if self.equations_ is None:
            return "no equation list: no selector was configured, so no set was screened"
        if not self.equations_:
            return "no equation list: the screen rejected no null"

        # The path leaves out terms input_test dropped and, beside a whole
        # equation, the terms that are not in the equation used.
        listed, screened = len(self.equations_), int(self.selection_result_.n_selected)
        alpha_line = getattr(self, "_alpha_stop_", None) if self._alpha_hint(of_these=False) else None
        rows = [
            (
                "*" if record["model"] else "a" if record["n_terms"] == alpha_line else "",
                str(record["n_terms"]),
                str(record["complexity"]),
                f"{record['r2']:.{precision}f}",
                f"{record['r2'] - previous:.{precision}g}",
                f"{self._path_lhs()} ~ " + " + ".join(record["formulas"]),
            )
            for record, previous in zip(
                self.equations_,
                [0.0] + [record["r2"] for record in self.equations_[:-1]],
            )
            if max_n_terms is None
            or record["n_terms"] <= max_n_terms
            or record["model"]
            or record["n_terms"] == alpha_line
        ]
        header = ("", "k", "complexity", "R^2", "gain", "equation")
        widths = [max(len(row[column]) for row in [header, *rows]) for column in range(5)]
        measure = (
            "R^2 is of 0/1 class indicators, a ranking heuristic rather than a "
            "classification metric"
            if self._problem_type == "classification"
            else "R^2 is in-sample"
        )

        def line(row: tuple[str, ...]) -> str:
            cells = [cell.rjust(width) for cell, width in zip(row[1:5], widths[1:])]
            return " ".join([row[0].ljust(widths[0]), *cells, row[5]]).rstrip()

        title = f"the {screened} screened term{'' if screened == 1 else 's'}"
        if listed < screened:
            title = f"{listed} of {title}"
        lines = [
            f"Forward path through {title}. "
            f"{measure}, on the rows screening used; gain is the R^2 the line's last "
            "term adds.",
            line(header),
        ]
        elided = " " * widths[0] + " " + "...".rjust(widths[1])
        previous = 0
        for row in rows:
            if int(row[1]) > previous + 1:
                lines.append(elided)
            previous = int(row[1])
            lines.append(line(row))
        if previous < listed:
            lines.append(elided)
        lines.append(self._path_model_note())
        if alpha_line is not None:
            lines.append(
                f"a where parsimony_alpha={_HINT_ALPHA:g} stops: the next term's gain fails to reject the "
                "null that chance reaches it."
            )
        lines.append(self._path_scope_note(screened))
        return "\n".join(lines)

    def _penalized_forward(self) -> bool:
        """Whether forward selection applied a node cost."""
        return bool(getattr(self, "node_penalty", 0.0))

    def _path_model_note(self) -> str:
        """Footer line of :meth:`equations` saying which line is the model."""
        returned = "fitted model" if hasattr(self, "equation") else "returned features"
        marked = [record["n_terms"] for record in self.equations_ if record["model"]]
        retested = self.certification_result_ is not None
        if not marked:
            reason = (
                "its terms were re-tested on held-back rows (parsimony_holdout)"
                if retested
                else "some screened terms could not be evaluated on the full training data"
            )
            return f"No line is the {returned}: {reason}."
        screened, kept = int(self.selection_result_.n_selected), int(self.n_features_out_)
        some = f"the {kept} of {screened} screened terms eligible for the equation"
        if getattr(self, "whole_equation_used_", False):
            how = "a whole equation, which replaced the forward step's"
        elif self.parsimony is None:
            how = f"parsimony=None keeps {'the whole screened set' if kept == screened else some}"
        elif retested and self.certification_result_.n_selected:
            how = "the forward subset, as re-tested on held-back rows"
        elif retested:
            how = (
                "the re-test on held-back rows rejected no null, so "
                + ("the screened set is kept" if kept == screened else f"{some} {'is' if kept == 1 else 'are'} kept")
            )
        elif self._penalized_forward():
            how = "the forward step charges a penalty per equation node"
        elif marked[0] == self._forward_stop_ == len(self.equations_):
            how = "the forward step keeps every screened term" + (
                "" if len(self.equations_) == screened else " left to it"
            )
        elif marked[0] == self._forward_stop_:
            how = (
                "the forward step stops before the first gain below "
                f"parsimony_tol={self.parsimony_tol:g}"
            )
            if self.parsimony_alpha is not None:
                how += (
                    ", or the first that fails to reject the null of chance at "
                    f"parsimony_alpha={self.parsimony_alpha:g}"
                )
        else:
            how = (
                "parsimony_holdout could not split the selection rows, so "
                + ("the screened set is kept" if kept == screened else f"{some} {'is' if kept == 1 else 'are'} kept")
            )
        return f"* the {returned} ({how})."

    def _path_scope_note(self, screened: int) -> str:
        """Footer line of :meth:`equations` stating what the guarantee covers."""
        if not self.fdr_controlled_:
            return "No line carries the FDR guarantee: fdr_controlled_ is False, since " + (
                "knockoffs are heuristic for classification." if self._heuristic_screen()
                else "selection did not run on rows held out of the search."
            )
        last = f"the screened set of {screened} term{'' if screened == 1 else 's'}"
        if len(getattr(self, "equations_", None) or range(screened)) == screened:
            last += f" (line {screened})"
        if (
            self.fdr_scope_ in ("printed equation", "re-tested terms")
            and self.certification_result_ is not None
            and self.certification_result_.n_selected
        ):
            given = (
                f", each tested given the other {self.certification_result_.n_candidates - 1} re-tested"
                if self.fdr_scope_ == "re-tested terms" else ""
            )
            return (
                f"The FDR guarantee covers {last} and, after its re-test, the "
                f"{'terms of the fitted model' if given and hasattr(self, 'equation') else 'fitted model' if hasattr(self, 'equation') else 'returned features'}"
                f"{given}; it does not cover another equation chosen from this list."
            )
        return f"The FDR guarantee covers {last}, not an equation chosen from this list."
