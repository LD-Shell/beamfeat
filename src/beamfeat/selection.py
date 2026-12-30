"""False-discovery-rate controlled feature selection.

Feature construction proposes far more candidates than any dataset can
support. Each candidate carries its own null hypothesis, and the selected
features are those whose nulls a selector rejects. This module provides
selectors that control the false discovery rate — the expected proportion
of rejected nulls that are true, that is, of selected features that are
spurious — and is explicit about the assumptions under which each guarantee
holds.

:class:`PermutationSelector` (default)
    A permutation test of marginal association, corrected for
    multiplicity. The test statistic is a fixed function of the data
    (|Pearson correlation| for regression, eta-squared for classification),
    so permuting the target yields p-values valid in finite samples for the null hypothesis
    that a feature is marginally independent of the target (Phipson & Smyth,
    2010). Multiplicity is handled by Benjamini-Hochberg, valid under
    positive regression dependence, or Benjamini-Yekutieli, valid under
    arbitrary dependence (Benjamini & Yekutieli, 2001). This class defaults
    to the former; the estimators default to the latter, since engineered
    candidates share parents and positive dependence cannot be assumed.

    The marginal null composes correctly with constructed features: two
    near-duplicate expressions of one true signal are *both* genuinely
    associated with the target, so selecting both is not a false discovery
    under this null. De-duplication is the job of the redundancy pass, not
    the error-control procedure.

:class:`KnockoffSelector`
    The knockoff filter. Two constructions are provided and routed
    automatically:

    - **Fixed-X** (Barber & Candès, 2015), used when ``n > 2p``. Treats the
      design as fixed and makes *no distributional assumption about the
      features* — deterministic engineered columns are fine. The guarantee
      requires the linear model ``y = X beta + noise`` with Gaussian,
      homoskedastic noise, and a design of full column rank, and a statistic
      that sees the data only through ``[X X~]' [X X~]`` and ``[X X~]' y``;
      the lasso-path entry statistic used here is one. Columns that
      are constant or linearly dependent on earlier ones are left out of the
      construction and cannot be selected (see :class:`KnockoffSelector`).
    - **Model-X Gaussian** (Candès et al., 2018), used when ``n <= 2p``, or
      on request. Requires the features to be jointly Gaussian, which
      engineered features are not, so a warning is recorded whenever it
      runs.

The estimators' ``certify_test="conditional"`` re-tests the terms they
return with a Freedman-Lane permutation test of each term given the others.
It is not a screen and is not exported; its null and the assumptions behind
it are stated with that parameter and on the guarantees page. The
estimators' ``input_test=True`` tests, for each column a candidate reads,
the null that the column is independent of the target and of the
candidate's other columns, by permuting that column alone; it is not
exported either.

**Selective inference caveat.** Every guarantee above is for testing a
candidate set that is *fixed before seeing the data used for testing*. If
candidates were chosen by a search on the same data — chosen, in part,
because they correlate with this sample's target — the p-values are
optimistically biased and the nominal FDR is not guaranteed. The estimators
in :mod:`beamfeat.estimators` therefore hold out a split of the training
data for selection by default; see ``selection_holdout``.

References:
    Barber, R. F. & Candès, E. J. (2015). Controlling the false discovery
    rate via knockoffs. *Annals of Statistics*, 43(5), 2055-2085.

    Benjamini, Y. & Hochberg, Y. (1995). Controlling the false discovery
    rate. *JRSS-B*, 57(1), 289-300.

    Benjamini, Y. & Yekutieli, D. (2001). The control of the false discovery
    rate in multiple testing under dependency. *Annals of Statistics*,
    29(4), 1165-1188.

    Candès, E., Fan, Y., Janson, L. & Lv, J. (2018). Panning for gold:
    model-X knockoffs. *JRSS-B*, 80(3), 551-577.

    Ke, Z. T., Liu, J. S. & Ma, Y. (2024). Power of knockoff: the impact of
    ranking algorithm, augmented design, and symmetric statistic. *JMLR*,
    25, 1-67.

    Liu, J. & Rigollet, P. (2019). Power analysis of knockoff filters for
    correlated designs. *NeurIPS 32*, 15420-15429.

    Phipson, B. & Smyth, G. K. (2010). Permutation p-values should never be
    zero. *Stat. Appl. Genet. Mol. Biol.*, 9(1), Article 39.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from joblib import Parallel, delayed, effective_n_jobs

from beamfeat._compat import l1_logistic_coefficients, quiet
from beamfeat.expression import OPERATORS, Node
from beamfeat.scoring import _scaled_std
from beamfeat.scoring import _standardise as _standardise_target

__all__ = [
    "KnockoffSelector",
    "PermutationSelector",
    "SelectionResult",
    "Selector",
    "knockoff_threshold",
    "make_selector",
]

logger = logging.getLogger(__name__)

ProblemType = Literal["regression", "classification"]
Offset = Literal[0, 1]

# Smallest eigenvalue of the standardised design covariance at which knockoffs
# are still built for every column. Below it a knockoff nearly equals its
# original and the lasso's tie-breaking decides the statistic: in simulation
# the realised FDR of knockoff+ rose from below 0.05 to about 0.3 as the
# eigenvalue fell past it.
_SINGULAR_TOL = 1e-6


@dataclass(slots=True)
class SelectionResult:
    """Outcome of a selection run.

    Attributes:
        selected: Indices of the selected features, ascending.
        statistics: Importance statistic per feature. For the permutation
            selector this is ``1 - p_value`` so that larger is better; for
            knockoffs it is the antisymmetric statistic W.
        p_values: Permutation p-values, valid in finite samples, where the
            method produces them.
        q_values: The p-values adjusted by the selector's step-up correction
            (Benjamini-Hochberg or Benjamini-Yekutieli); a feature is selected
            when its q-value is at most :attr:`target_fdr`. ``None`` where the
            method computes no p-values.
        threshold: The data-dependent cut applied to :attr:`statistics`.
            ``inf`` means nothing met the criterion.
        target_fdr: The nominal FDR level requested.
        n_candidates: Number of features considered.
        method: Name of the selector used.
        warnings_raised: Assumption or configuration issues detected.
        untestable: Indices of the features the conditional test could not
            test given the others; their p-value is 1. Empty for the other
            methods.
    """

    selected: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    statistics: np.ndarray = field(default_factory=lambda: np.empty(0))
    p_values: np.ndarray | None = None
    q_values: np.ndarray | None = None
    threshold: float = float("inf")
    target_fdr: float = 0.1
    n_candidates: int = 0
    method: str = ""
    warnings_raised: list[str] = field(default_factory=list)
    untestable: tuple[int, ...] = ()

    @property
    def n_selected(self) -> int:
        """Number of features selected."""
        return int(self.selected.size)

    def mask(self) -> np.ndarray:
        """Boolean mask over the candidate features."""
        out = np.zeros(self.n_candidates, dtype=bool)
        out[self.selected] = True
        return out

    def summary(self) -> str:
        """Human-readable summary of the run."""
        lines = [
            f"{self.method}: selected {self.n_selected}/{self.n_candidates} "
            f"at target FDR {self.target_fdr:.2f}"
        ]
        lines.extend(f"  warning: {message}" for message in self.warnings_raised)
        return "\n".join(lines)

    def __len__(self) -> int:
        return self.n_selected

    def __repr__(self) -> str:  # pragma: no cover - display only
        return f"SelectionResult(n_selected={self.n_selected}/{self.n_candidates}, method={self.method!r})"


# --------------------------------------------------------------------------- #
# Base
# --------------------------------------------------------------------------- #


class Selector(ABC):
    """Base class for FDR-controlled selectors."""

    name: str = "selector"

    def __init__(
        self,
        target_fdr: float = 0.1,
        problem_type: ProblemType = "regression",
        random_state: int | None = 0,
    ) -> None:
        if not 0.0 < target_fdr < 1.0:
            raise ValueError(f"target_fdr must be in (0, 1), got {target_fdr}")
        if problem_type not in ("regression", "classification"):
            raise ValueError(f"problem_type must be 'regression' or 'classification', got {problem_type!r}")
        self.target_fdr = float(target_fdr)
        self.problem_type = problem_type
        self.random_state = random_state

    @abstractmethod
    def select(self, features: np.ndarray, target: np.ndarray) -> SelectionResult:
        """Select features controlling the FDR at :attr:`target_fdr`."""

    def _validate(self, features: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        features = np.asarray(features, dtype=np.float64)
        if features.ndim == 1:
            features = features.reshape(-1, 1)
        if features.ndim != 2:
            raise ValueError(f"features must be 2-D, got {features.ndim}-D")
        if features.shape[1] == 0:
            raise ValueError("features has no columns")
        target = np.asarray(target).ravel()
        if target.shape[0] != features.shape[0]:
            raise ValueError(f"target has {target.shape[0]} rows, features have {features.shape[0]}")
        if not np.all(np.isfinite(features)):
            raise ValueError("features contains non-finite values")
        # Unchecked, a NaN in the target would make every permutation statistic
        # NaN: no null draw would count as an exceedance and every candidate
        # would be selected at the p-value floor. As a class label it would
        # form a class of its own.
        if target.dtype.kind in "fc":
            if not np.all(np.isfinite(target)):
                raise ValueError("target contains non-finite values")
        elif target.dtype.kind == "O" and any(
            value is None or (isinstance(value, float) and not np.isfinite(value)) for value in target
        ):
            raise ValueError("target contains missing or non-finite values")
        return features, target

    def _lasso_importance(self, design: np.ndarray, target: np.ndarray) -> np.ndarray:
        """Cross-validated lasso coefficient magnitudes (knockoff statistic)."""
        from sklearn.linear_model import LassoCV

        n_samples = design.shape[0]
        n_folds = int(min(5, max(2, n_samples // 10)))
        with quiet():
            if self.problem_type == "classification":
                if len(np.unique(target)) < 2:  # pragma: no cover - defensive
                    return np.zeros(design.shape[1])
                _, counts = np.unique(target, return_counts=True)
                n_folds = int(min(n_folds, counts.min()))
                if n_folds < 2:  # pragma: no cover - defensive
                    return np.zeros(design.shape[1])
                rows = l1_logistic_coefficients(design, target, n_folds, self.random_state)
                coefficients = np.max(np.abs(rows), axis=0)
            else:
                model = LassoCV(cv=n_folds, max_iter=5000, random_state=self.random_state)
                model.fit(design, target)
                coefficients = np.abs(model.coef_)
        return np.nan_to_num(coefficients, nan=0.0, posinf=0.0, neginf=0.0)

    @staticmethod
    def _lasso_entry(design: np.ndarray, target: np.ndarray) -> np.ndarray:
        """Penalty at which each column first enters the lasso path (knockoff statistic).

        Computed from ``design' design`` and ``design' target`` alone, which
        is the sufficiency the fixed-X knockoff guarantee requires of its
        statistic (Barber & Candès, 2015). A cross-validated penalty does not
        qualify: its folds look at individual rows. The design is centred, so
        centring the target leaves ``design' target`` unchanged. A column that
        never enters scores 0.
        """
        from sklearn.linear_model import lars_path_gram

        centred = np.asarray(target, dtype=np.float64) - float(np.mean(target))
        with quiet():
            alphas, _, path = lars_path_gram(
                Xy=design.T @ centred,
                Gram=design.T @ design,
                n_samples=design.shape[0],
                max_iter=max(500, 4 * design.shape[1]),
                method="lasso",
            )
        entered = path != 0.0
        entry = np.where(entered.any(axis=1), alphas[np.argmax(entered, axis=1)], 0.0)
        return np.nan_to_num(entry, nan=0.0, posinf=0.0, neginf=0.0)

    def __repr__(self) -> str:  # pragma: no cover - display only
        return f"{type(self).__name__}(target_fdr={self.target_fdr}, problem_type={self.problem_type!r})"


def _row_spreads(centred: np.ndarray) -> np.ndarray:
    """Population SD of each row without intermediate underflow or overflow."""
    spread = np.sqrt(np.mean(centred**2, axis=1))
    bad = ~np.isfinite(spread) | (spread == 0.0)
    if bad.any():
        for i in np.flatnonzero(bad):
            spread[i] = _scaled_std(centred[i])
    return spread


def _standardise(features: np.ndarray) -> np.ndarray:
    """Centre and scale each column; constant columns become zero."""
    centred = features - features.mean(axis=0, keepdims=True)
    with np.errstate(over="ignore", under="ignore"):
        scale = np.sqrt(np.mean(centred**2, axis=0, keepdims=True))
    bad = ~np.isfinite(scale[0]) | (scale[0] == 0.0)
    if bad.any():
        for j in np.flatnonzero(bad):
            scale[0, j] = _scaled_std(centred[:, j])
    # Match scoring.is_constant independently in each column's units.
    live = scale > 1e-12 * np.mean(np.abs(features), axis=0, keepdims=True)
    return np.divide(centred, scale, out=np.zeros_like(centred), where=live)


def _standardise_terms(features: np.ndarray) -> np.ndarray:
    """:func:`_standardise`, keeping every column that varies at all.

    A column whose spread is below 1e-12 of its size, such as a time in
    seconds since 1970 over a few microseconds, is constant to the search and
    to the marginal test. A test of one term given the others cannot leave it
    out, which would change what the others are tested given, so its first
    value is subtracted before it is scaled.
    """
    standardised = _standardise(features)
    for j in np.flatnonzero(~standardised.any(axis=0)):
        standardised[:, j] = _standardise(features[:, j : j + 1] - features[0, j])[:, 0]
    return standardised


def _tie_slack(n_samples: int) -> float:
    """How far rounding can put two equal correlations apart.

    A mean of ``n`` products of standardised values is exact to within ``n``
    rounding errors. The observed statistic and the permuted ones are summed
    in different orders, so a permutation that ties exactly, as most do when
    a rare event is tested against a rare event, can come out smaller by that
    much. One this close to the observed statistic counts as reaching it,
    which can only raise a p-value.
    """
    return 4.0 * n_samples * float(np.finfo(np.float64).eps)


# --------------------------------------------------------------------------- #
# Multiple-testing corrections
# --------------------------------------------------------------------------- #


def _benjamini_hochberg(p_values: np.ndarray, target_fdr: float) -> np.ndarray:
    """Indices of the nulls the Benjamini-Hochberg (1995) step-up procedure rejects.

    Controls the FDR at ``target_fdr`` when the p-values are independent or
    positively regression dependent (PRDS; Benjamini & Yekutieli, 2001).
    """
    n_tests = p_values.size
    if n_tests == 0:  # pragma: no cover - defensive
        return np.empty(0, dtype=int)
    order = np.argsort(p_values, kind="stable")
    sorted_p = p_values[order]
    critical = target_fdr * np.arange(1, n_tests + 1) / n_tests
    below = np.flatnonzero(sorted_p <= critical)
    if below.size == 0:
        return np.empty(0, dtype=int)
    return order[: below[-1] + 1]


def _adjusted_p_values(p_values: np.ndarray, correction: str) -> np.ndarray:
    """Step-up adjusted p-values ("q-values") for BH or BY.

    ``q_i`` is the smallest level at which feature ``i`` would be selected by
    the given procedure: ``q_(i) = min_{j >= i} c(m) * m * p_(j) / j`` in rank
    order, capped at 1, with ``c(m) = 1`` for Benjamini-Hochberg and the
    harmonic number for Benjamini-Yekutieli. Reported for auditability; the
    selection decision itself uses the step-up procedures directly.
    """
    n_tests = p_values.size
    if n_tests == 0:  # pragma: no cover - defensive
        return p_values.copy()
    scale = 1.0 if correction == "bh" else float(np.sum(1.0 / np.arange(1, n_tests + 1)))
    order = np.argsort(p_values, kind="stable")
    ranked = p_values[order] * scale * n_tests / np.arange(1, n_tests + 1)
    monotone = np.minimum.accumulate(ranked[::-1])[::-1]
    adjusted = np.empty(n_tests)
    adjusted[order] = np.clip(monotone, 0.0, 1.0)
    return adjusted


def _benjamini_yekutieli(p_values: np.ndarray, target_fdr: float) -> np.ndarray:
    """Benjamini-Yekutieli (2001): FDR control under arbitrary dependence.

    Identical to Benjamini-Hochberg with the level divided by the harmonic
    number ``sum(1/i)``; strictly more conservative, but valid without any
    dependence condition on the p-values.
    """
    n_tests = p_values.size
    harmonic = float(np.sum(1.0 / np.arange(1, n_tests + 1))) if n_tests else 1.0
    return _benjamini_hochberg(p_values, target_fdr / harmonic)


# --------------------------------------------------------------------------- #
# Permutation selector
# --------------------------------------------------------------------------- #


class PermutationSelector(Selector):
    """Permutation test of marginal association, with FDR correction.

    **Statistic.** For regression, the absolute Pearson correlation between
    each feature and the target; for classification, eta-squared (the
    between-class share of each feature's variance). Both are fixed functions
    of ``(X_j, y)``, which is the condition for a permutation test to be
    valid: comparing the observed statistic to the same statistic computed on
    ``(X_j, pi(y))`` over random permutations ``pi`` yields a valid p-value
    for the null that ``X_j`` is marginally independent of ``y``, via the
    add-one estimator ``(1 + #exceedances) / (B + 1)`` (Phipson & Smyth,
    2010). Statistics that re-tune themselves on the observed target — a
    cross-validated lasso penalty, for instance — do not satisfy this
    condition unless the tuning is repeated inside every permutation.

    **What the null means for constructed features.** Marginal independence
    is the appropriate null here: an expression that genuinely co-varies with
    the target is a true discovery even if another selected expression
    carries the same information. Redundancy among true discoveries is
    resolved by the redundancy pass in the search, not by the error-control
    procedure.

    **Multiplicity.** Benjamini-Hochberg by default, which controls FDR under
    positive regression dependence; set ``correction="by"`` for the
    Benjamini-Yekutieli procedure, valid under arbitrary dependence at the
    cost of a ``log(m)``-factor in power.

    **Resolution.** The smallest attainable p-value is ``1/(B + 1)``, and the
    leading feature has to reach the threshold its correction sets:
    ``target_fdr / m`` under Benjamini-Hochberg, and
    ``target_fdr / (m c(m))`` under Benjamini-Yekutieli, where
    ``c(m) = sum_{j<=m} 1/j``. ``B`` therefore must be at least
    ``m / target_fdr - 1`` in the first case and ``c(m)`` times that in the
    second for the null of a lone leading feature to be rejectable at all,
    and one further null exceedance doubles the requirement. When ``auto_permutations`` is on
    (default), B is raised to twice the bound belonging to the configured
    correction — satisfiable with headroom for a single exceedance — capped
    at ``max_permutations``. The requirement binds hardest when few
    candidates reach the floor together: several tied true signals relax the
    threshold by their count, whereas a single one carries it alone.
    Because the statistic is a chunked matrix product, the larger counts
    remain inexpensive; raising ``B`` ninefold on a 4088-column problem left
    the fit time unchanged within noise.

    Args:
        target_fdr: Nominal false discovery rate.
        problem_type: ``"regression"`` or ``"classification"``.
        random_state: Seed for the permutation draws.
        n_permutations: Minimum number of permutations.
        auto_permutations: Raise B to the satisfiability bound when needed.
        max_permutations: Hard cap on B.
        correction: ``"bh"`` (Benjamini-Hochberg, default) or ``"by"``
            (Benjamini-Yekutieli, arbitrary dependence).
    """

    name = "permutation"

    def __init__(
        self,
        target_fdr: float = 0.1,
        problem_type: ProblemType = "regression",
        random_state: int | None = 0,
        n_permutations: int = 2000,
        auto_permutations: bool = True,
        max_permutations: int = 1_000_000,
        correction: Literal["bh", "by"] = "bh",
    ) -> None:
        super().__init__(target_fdr=target_fdr, problem_type=problem_type, random_state=random_state)
        if n_permutations < 2:
            raise ValueError(f"n_permutations must be at least 2, got {n_permutations}")
        if max_permutations < n_permutations:
            raise ValueError(
                f"max_permutations ({max_permutations}) must be at least n_permutations ({n_permutations})"
            )
        if correction not in ("bh", "by"):
            raise ValueError(f"correction must be 'bh' or 'by', got {correction!r}")
        self.n_permutations = n_permutations
        self.auto_permutations = auto_permutations
        self.max_permutations = max_permutations
        self.correction = correction

    # -- statistics --------------------------------------------------------- #

    @staticmethod
    def _classification_stat(standardised: np.ndarray, codes: np.ndarray, n_classes: int) -> np.ndarray:
        """Eta-squared per column: between-class variance over total variance.

        Computed on a standardised design, total variance is 1 per column, so
        eta-squared reduces to the class-size-weighted mean of squared class
        means.
        """
        n_samples = standardised.shape[0]
        stat = np.zeros(standardised.shape[1])
        for klass in range(n_classes):
            members = codes == klass
            n_members = int(members.sum())
            if n_members == 0:
                continue
            class_means = standardised[members].mean(axis=0)
            stat += (n_members / n_samples) * class_means**2
        return stat

    def _required_permutations(self, n_features: int) -> int:
        """Permutations for the configured correction to be satisfiable.

        Satisfiability alone needs ``1/(B+1) <= t``, where ``t`` is the
        threshold the leading p-value has to clear. Under
        Benjamini-Hochberg that threshold is ``target_fdr/m``, giving
        ``B >= m/target_fdr - 1``. Under Benjamini-Yekutieli it is
        ``target_fdr/(m c(m))`` with ``c(m) = sum_{j<=m} 1/j``, so the same
        argument requires ``c(m)`` times as many draws; at m in the hundreds
        that factor is already above five, and using the Benjamini-Hochberg
        bound under Benjamini-Yekutieli leaves the correction unsatisfiable
        whenever few candidates reach the floor together.

        At either exact bound a single null draw exceeding the top feature
        makes its p-value ``2/(B+1)`` and its null impossible to reject
        again, so twice the bound is used: enough for one exceedance.
        """
        scale = 1.0
        if self.correction == "by":
            scale = float(np.sum(1.0 / np.arange(1, n_features + 1)))
        return int(np.ceil(2.0 * scale * n_features / self.target_fdr))

    def _permutation_budget(self, n_features: int) -> tuple[int, list[str]]:
        """The number of permutations to draw for ``n_features`` tests.

        ``n_permutations``, raised to :meth:`_required_permutations` when
        ``auto_permutations`` allows and capped at ``max_permutations``,
        with a message when the configured correction stays unsatisfiable.
        """
        messages: list[str] = []
        n_permutations = self.n_permutations
        required = self._required_permutations(n_features)
        if self.auto_permutations and n_permutations < required:
            if required <= self.max_permutations:
                n_permutations = required
            else:
                n_permutations = self.max_permutations
                remedies = "Reduce the candidate count, raise target_fdr, raise max_permutations"
                if self.correction == "by":
                    remedies += (
                        ", or select with correction='bh', whose bound is smaller by the "
                        "harmonic factor at the cost of assuming positive dependence"
                    )
                messages.append(
                    f"{n_features} features at target FDR {self.target_fdr} need "
                    f"~{required} permutations for {self.correction.upper()} to be satisfiable, above "
                    f"max_permutations={self.max_permutations}; the correction may be unable to "
                    f"reject any null. {remedies}"
                )
                logger.warning("[beamfeat.selection] %s", messages[-1])
        elif not self.auto_permutations and n_permutations < required:
            messages.append(
                f"n_permutations={n_permutations} with auto_permutations=False is below the "
                f"~{required} that {self.correction.upper()} needs for {n_features} features at "
                f"target FDR {self.target_fdr}; the correction may be unable to reject any "
                "null, and an empty selection would reflect the budget rather than an absent "
                "signal. Raise "
                "n_permutations or set auto_permutations=True"
            )
            logger.warning("[beamfeat.selection] %s", messages[-1])
        return n_permutations, messages

    def select(self, features: np.ndarray, target: np.ndarray) -> SelectionResult:
        features, target = self._validate(features, target)
        n_samples, n_features = features.shape
        rng = np.random.default_rng(self.random_state)
        n_permutations, messages = self._permutation_budget(n_features)

        standardised = _standardise(features)

        if self.problem_type == "classification":
            classes, codes = np.unique(target, return_inverse=True)
            n_classes = len(classes)
            observed = self._classification_stat(standardised, codes, n_classes)

            # Eta-squared is the squared length of the class means, whose error the slack bounds.
            reached = np.maximum(np.sqrt(observed) - _tie_slack(n_samples), 0.0) ** 2 * (1.0 - 1e-12)
            null_counts = _class_exceedances(standardised, codes, reached, n_permutations, rng)
        else:
            # Observed and permuted statistics share the same target vector.
            unit = _standardise_target(target.astype(np.float64))
            observed = np.abs(standardised.T @ unit) / n_samples
            reached = observed * (1.0 - 1e-12) - _tie_slack(n_samples)
            null_counts = np.zeros(n_features)
            if not np.any(unit):
                null_counts[:] = n_permutations  # constant target: p-values 1
            else:
                for permuted in _permutation_batches(unit, n_permutations, rng, extra=n_features):
                    null_stats = np.abs(standardised.T @ permuted.T) / n_samples
                    null_counts += np.sum(null_stats >= reached[:, None], axis=1)

        # Add-one estimator: valid in finite samples, and p-values can never be zero.
        p_values = (null_counts + 1.0) / (n_permutations + 1.0)

        return self._result(p_values, messages)

    def _result(self, p_values, messages):
        n_features = len(p_values)
        correct = _benjamini_hochberg if self.correction == "bh" else _benjamini_yekutieli
        selected = correct(p_values, self.target_fdr)
        q_values = _adjusted_p_values(p_values, self.correction)

        statistics = 1.0 - p_values
        threshold = float(np.min(statistics[selected])) if selected.size else float("inf")

        return SelectionResult(
            selected=np.sort(selected),
            statistics=statistics,
            p_values=p_values,
            q_values=q_values,
            threshold=threshold,
            target_fdr=self.target_fdr,
            n_candidates=n_features,
            method=self.name,
            warnings_raised=messages,
        )


# --------------------------------------------------------------------------- #
# Conditional permutation test: the estimators' conditional re-test
# --------------------------------------------------------------------------- #

# Elements in one block of permuted residual vectors, so that a block stays
# near 32 MB however many rows are tested.
_BLOCK_ELEMENTS = 1 << 22


# A marginal draw feeds one matrix multiply. A conditional draw feeds
# several projections, so keep its larger set of temporaries in cache.
_MARGINAL_ELEMENTS = 1 << 18
_CONDITIONAL_ELEMENTS = 1 << 15


def _permutation_batches(
    vector: np.ndarray, draws: int, rng: np.random.Generator, extra: int = 0, limit: int = _MARGINAL_ELEMENTS
):
    """Independent row permutations in bounded, contiguous batches.

    For a seeded stream, permuted on rows consumes the same shuffles as a
    loop over permutation(vector). The broadcast is a view of one vector.
    """
    size = max(1, min(512, limit // (len(vector) + extra)))
    for start in range(0, draws, size):
        shape = min(size, draws - start), len(vector)
        yield rng.permuted(np.broadcast_to(vector, shape), axis=1)


def _class_exceedances(matrix, codes, threshold, draws, rng):
    """Count permuted eta-squared values, in batches over rows of labels."""
    n, p = matrix.shape
    counts = np.bincount(codes)
    exceed = np.zeros(p)
    # For a statistic near zero, summing in a different order can move
    # a tie by many relative ulps. Keep the original arithmetic there.
    if np.any((threshold > 0) & (threshold < 1e-22)) or len(counts) > 16:
        for _ in range(draws):
            stat = PermutationSelector._classification_stat(matrix, rng.permutation(codes), len(counts))
            exceed += stat >= threshold
        return exceed
    for labels in _permutation_batches(codes, draws, rng, extra=p):
        stat = np.zeros((len(labels), p))
        for klass, count in enumerate(counts):
            means = (labels == klass).astype(np.float64) @ matrix / count
            stat += (count / n) * means**2
        exceed += np.sum(stat >= threshold, axis=0)
    return exceed


def _orthonormal_basis(matrix: np.ndarray) -> np.ndarray:
    """Orthonormal columns spanning the columns of ``matrix``.

    Taken from the SVD at numpy's ``matrix_rank`` tolerance, so a column that
    is a linear combination of the others adds no direction of its own, where
    a QR factorisation would add an arbitrary one.
    """
    left, singular, _ = np.linalg.svd(matrix, full_matrices=False)
    if singular.size == 0 or singular[0] == 0.0:
        return left[:, :0]
    tolerance = singular[0] * max(matrix.shape) * np.finfo(np.float64).eps
    return left[:, singular > tolerance]


def _residual(basis: np.ndarray, values: np.ndarray) -> np.ndarray:
    """``values`` (one vector, or one per row) less its part in the span of ``basis``.

    Applied twice, which keeps the result orthogonal to the basis in floating
    point where a single pass loses it on nearly collinear columns.
    """
    for _ in range(2):
        values = values - (values @ basis) @ basis.T
    return values


# The smallest 1 - leverage the HC3 weights divide by. A row of leverage 1
# has a residual of 0 whatever the target, so its weight multiplies 0.
_LEVERAGE_FLOOR = 1e-12

# A regression whose residual is below this share of the target fits it exactly.
_EXACT_FIT = 128 * float(np.finfo(np.float64).eps)


def _few_rows_df(direction: np.ndarray, residual: int) -> float:
    """Degrees of freedom for a coefficient that rests on a few of the rows.

    ``direction`` is the feature's residual on the others. A coefficient it
    spreads evenly rests on all rows, one that a few rows determine on about
    ``sum(d**2)**2 / sum(d**4)``, whose standard error is as uncertain as
    if there were no others.
    """
    squares = np.square(direction / np.abs(direction).max())
    return max(1.0, min(float(squares.sum() ** 2 / np.sum(squares**2)) - 1.0, residual))


def _centred(target: np.ndarray) -> np.ndarray:
    """The target centred and scaled by a power of two.

    Subtracting one of its values first keeps equal values equal, and a
    constant target exactly zero, where the mean alone leaves rounding.
    """
    values = np.ldexp(target, -1) if np.abs(target).max() > np.finfo(np.float64).max / 4 else target
    values = values - values[0]
    values = np.ldexp(values, -int(np.frexp(np.abs(values).max())[1]))
    return values - values.mean()


def _hc3_weights(basis: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """``direction**2 / (1 - leverage)**2``, with the full regression's leverages.

    ``basis`` spans the intercept and the other features, and ``direction``,
    the unit residual of the tested feature on it, the rest of the full
    regression's columns, so a row's leverage is its squared norm in both.
    """
    leverage = np.einsum("ij,ij->i", basis, basis) + direction**2
    return direction**2 / np.maximum(1.0 - leverage, _LEVERAGE_FLOOR) ** 2


def _studentised(
    rows: np.ndarray, basis: np.ndarray, direction: np.ndarray, weights: np.ndarray, slack: float = 0.0
) -> np.ndarray:
    """|t| of the tested feature in the regression of each row, with an HC3 standard error.

    Each row (a target vector) is residualised on ``basis``, the intercept
    and the other features. Its part along ``direction``, the unit residual
    of the tested feature on the same basis, is the feature's coefficient
    times the norm of that residual; what is left is the residual of the
    full regression. ``weights`` is ``direction**2 / (1 - leverage)**2``,
    with the full regression's leverages, so the squared standard error is
    ``sum(weights * residual**2)`` divided by the same squared norm, which
    cancels in the ratio. A row the features fit exactly scores ``inf``, or
    0 when nothing of it lies along the feature. ``slack`` is added to the
    numerator of a permuted row, so that one which ties counts as reaching
    the observed statistic.
    """
    rows = _residual(basis, rows)
    projection = rows @ direction
    along = np.abs(projection)
    remainder = rows - projection[..., None] * direction
    spread = np.sqrt((remainder * remainder) @ weights)
    # What an exact fit leaves is rounding, which differs between rows that tie.
    exact = np.linalg.norm(remainder, axis=-1) <= _EXACT_FIT * np.linalg.norm(rows, axis=-1)
    spread = np.where(exact, 0.0, spread)
    statistic = np.where(along > 0, np.inf, 0.0)
    np.divide(along + slack, spread, out=statistic, where=spread > 0)
    return statistic


def _null_exceedances(
    rows: np.ndarray, full: np.ndarray, weights: np.ndarray, observed: float
) -> int:
    """Compute null HC3 statistics with one projection on the full design.

    The last orthonormal direction is the tested term, so its projection
    gives the numerator. Subtract all fitted directions together for the
    denominator. Re-evaluate numerical ties by the observed-statistic
    path, including its second orthogonalisation pass.
    """
    threshold = observed * (1.0 - 1e-12)
    slack = _tie_slack(rows.shape[1]) * float(np.linalg.norm(rows[0]))
    if not np.isfinite(threshold) or threshold == 0.0 or np.max(weights) > 1e8:
        return np.count_nonzero(_studentised(rows, full[:, :-1], full[:, -1], weights, slack) >= threshold)
    coef = rows @ full
    fitted = coef @ full.T
    fitted -= rows
    np.square(fitted, out=fitted)
    spread = np.sqrt(fitted @ weights)
    along = np.abs(coef[:, -1])
    with np.errstate(over="ignore", invalid="ignore"):
        cutoff = spread * threshold
        near = (spread == 0.0) | ~np.isfinite(cutoff) | (np.abs(along - cutoff) <= 1e-9 * (along + cutoff))
    count = np.count_nonzero((along + slack >= cutoff) & ~near)
    if np.any(near):
        null = _studentised(rows[near], full[:, :-1], full[:, -1], weights, slack)
        count += np.count_nonzero(null >= threshold)
    return count


def _paired_select(selector, features, test, extra, target):
    """For seeded regression, both tests use the same shuffles up to
    their respective draw limits. Consume the marginal prefix while
    running the conditional tests, retaining only one block of indices.
    """
    if (
        type(selector) is not PermutationSelector
        or selector.problem_type != "regression"
        or not isinstance(selector.random_state, (int, np.integer))
        or selector.random_state != test.random_state
    ):
        return selector.select(features, target), test.select(extra, target)
    features, target = selector._validate(features, target)
    n, p = features.shape
    unit = _standardise_target(target.astype(np.float64))
    standardised = _standardise(features)
    threshold = np.abs(standardised.T @ unit) / n * (1.0 - 1e-12) - _tie_slack(n)
    counts = np.zeros(p)
    draws, messages = selector._permutation_budget(p)
    remaining = draws
    size = max(1, _MARGINAL_ELEMENTS // (n + p))

    def marginal(order):
        nonlocal remaining
        take = min(len(order), remaining)
        for start in range(0, take, size):
            permuted = unit[order[start : min(start + size, take)]]
            stats = np.abs(standardised.T @ permuted.T) / n
            counts[:] += np.sum(stats >= threshold[:, None], axis=1)
        remaining -= take

    result = test._select_permuted(extra, target, marginal)
    if remaining:  # no testable conditional terms
        return selector.select(features, target), result
    return selector._result((counts + 1.0) / (draws + 1.0), messages), result


def _test_block(tests, n_samples, draws, seed, p_values, marginal):
    """Reuse one block of row indices across all fixed-seed conditional tests."""
    if not tests:
        return
    counts = np.zeros(len(tests), dtype=np.intp)
    rng = np.random.default_rng(seed)
    for order in _permutation_batches(np.arange(n_samples), draws, rng, limit=_CONDITIONAL_ELEMENTS):
        if marginal is not None:
            marginal(order)
        for j, (_, residual, full, weights, observed) in enumerate(tests):
            counts[j] += _null_exceedances(residual[order], full, weights, observed)
    for test, count in zip(tests, counts):
        p_values[test[0]] = (count + 1.0) / (draws + 1.0)


class _ConditionalPermutationSelector(PermutationSelector):
    """Freedman-Lane permutation test of each feature given the others.

    The test behind the estimators' ``certify_test="conditional"``, which
    re-tests a set of terms fixed before the rows it is tested on were seen.
    It is not offered as a screen: on hundreds of collinear candidates a test
    of each given all the rest would have little power, at a cost that grows
    with the cube of their number (each of m features is residualised on the
    other m - 1, over a number of permutations that grows with m).

    **Statistic.** For feature ``j``, the target and the feature are each
    residualised on an intercept and the other features by least squares.
    The statistic is the absolute value of the feature's coefficient in the
    regression of the target on all the features, divided by its HC3
    standard error (MacKinnon & White, 1985): each row's squared residual is
    weighted by ``1 / (1 - h)**2``, ``h`` the row's leverage, so the standard
    error stays consistent when the variance of the errors changes from row
    to row. Releases before 0.9.0 used the partial correlation of the
    feature with the target, whose standard error assumes a constant
    variance.

    **P-values.** The target's residuals are permuted, and the statistic is
    computed again with the permuted residuals in place of the target's
    (Freedman & Lane, 1983). The p-value is the add-one estimator of
    :class:`PermutationSelector`, over the number of permutations its budget
    rule sets, and its step-up correction is applied. With a fixed
    ``random_state`` every feature is tested against the same permutations.

    **Null and validity.** The null for feature ``j`` is that its
    coefficient is zero in the linear model of the target on all the
    features and an intercept: given the others, it adds nothing linear. A
    feature that stands in for a signal the others leave out is not null in
    this sense, so rejecting its null is not a false rejection. The p-values
    are approximate. Permuting residuals treats them as exchangeable, which
    errors whose variance depends on the features are not, and estimated
    residuals are only nearly exchangeable even when the errors are
    (Anderson & Robinson, 2001; Winkler et al., 2014). The studentised
    statistic keeps the test valid as the rows grow, whether or not the
    variance is constant (DiCiccio & Romano, 2017), where the partial
    correlation's test rejects too often when it is not. For a single
    feature the test permutes the target itself, so it is exact when the
    target is independent of the feature.

    A feature whose residual on the others vanishes (it is a linear
    combination of them on these rows), one that rests on a row of leverage
    1, whose standard error is undefined, or one left with no residual
    degrees of freedom, cannot be tested: its p-value is 1 and a message in
    ``warnings_raised`` counts it. So is every feature when the target is
    constant. Regression only.

    References:
        Anderson, M. J. & Robinson, J. (2001). Permutation tests for linear
        models. *Aust. N. Z. J. Stat.*, 43(1), 75-88.

        DiCiccio, C. J. & Romano, J. P. (2017). Robust permutation tests for
        correlation and regression coefficients. *J. Am. Stat. Assoc.*,
        112(519), 1211-1220.

        Freedman, D. & Lane, D. (1983). A nonstochastic interpretation of
        reported significance levels. *J. Bus. Econ. Stat.*, 1(4), 292-298.

        MacKinnon, J. G. & White, H. (1985). Some heteroskedasticity-consistent
        covariance matrix estimators with improved finite sample properties.
        *J. Econometrics*, 29(3), 305-325.

        Winkler, A. M., Ridgway, G. R., Webster, M. A., Smith, S. M. &
        Nichols, T. E. (2014). Permutation inference for the general linear
        model. *NeuroImage*, 92, 381-397.
    """

    name = "conditional_permutation"
    quiet = False  # whether to leave an untestable feature out of the log
    # Whether a p-value is at least Student's for the same statistic, on one degree of freedom less than
    # the rows the coefficient rests on. The permutations alone reject too often when those are few.
    student = False

    def select(self, features: np.ndarray, target: np.ndarray) -> SelectionResult:
        return self._select_permuted(features, target, None)

    def _select_permuted(self, features, target, marginal):
        features, target = self._validate(features, target)
        if self.problem_type != "regression":
            raise ValueError("the conditional permutation test needs a regression target")
        n_samples, n_features = features.shape
        n_permutations, messages = self._permutation_budget(n_features)
        numeric = _centred(target.astype(np.float64))
        standardised = _standardise_terms(features)
        intercept = np.ones((n_samples, 1))

        if self.student:
            from scipy.stats import t as student_t
        p_values, floors = np.ones(n_features), np.zeros(n_features)
        untestable: list[int] = []
        tests = []
        for index in range(n_features):
            basis = _orthonormal_basis(
                np.hstack([intercept, np.delete(standardised, index, axis=1)])
            )
            term = standardised[:, index]
            residual_term = _residual(basis, term)
            term_norm = float(np.linalg.norm(residual_term))
            # With no other feature the target itself is permuted, its ties intact.
            residual_target = _residual(basis, numeric) if basis.shape[1] > 1 else numeric
            target_norm = float(np.linalg.norm(residual_target))
            if (
                term_norm <= 1e-10 * float(np.linalg.norm(term))
                or target_norm <= 1e-10 * float(np.linalg.norm(numeric))
                or basis.shape[1] + 1 >= n_samples
            ):
                untestable.append(index)
                continue
            direction = residual_term / term_norm
            leverage = np.einsum("ij,ij->i", basis, basis) + direction**2
            if np.any((1.0 - leverage <= _LEVERAGE_FLOOR) & (np.abs(direction) > 1e-10)):
                untestable.append(index)
                continue
            weights = _hc3_weights(basis, direction)
            observed = float(_studentised(residual_target[None, :], basis, direction, weights)[0])
            if self.student:
                floors[index] = 2.0 * student_t.sf(observed, _few_rows_df(direction, n_samples - basis.shape[1] - 1))
            tests.append((index, residual_target, np.column_stack((basis, direction)), weights, observed))
            # Do not keep O(n p^2) basis entries on large re-tests.
            if (len(tests) + 1) * n_samples * (n_features + 3) > _BLOCK_ELEMENTS:
                _test_block(tests, n_samples, n_permutations, self.random_state, p_values, marginal)
                tests.clear()
        _test_block(tests, n_samples, n_permutations, self.random_state, p_values, marginal)
        p_values = np.maximum(p_values, floors)

        self.untestable_ = untestable
        if untestable:
            messages.append(
                f"{len(untestable)} of {n_features} features could not be tested given the others "
                f"on these {n_samples} rows: each is a linear combination of the others, the "
                "others leave nothing of the target, it rests on a single row, or the rows are too "
                "few for the features. "
                "Their p-value is 1"
            )
            if not self.quiet:
                logger.warning("[beamfeat.selection] %s", messages[-1])

        correct = _benjamini_hochberg if self.correction == "bh" else _benjamini_yekutieli
        selected = correct(p_values, self.target_fdr)
        q_values = _adjusted_p_values(p_values, self.correction)
        statistics = 1.0 - p_values
        threshold = float(np.min(statistics[selected])) if selected.size else float("inf")
        return SelectionResult(
            selected=np.sort(selected),
            statistics=statistics,
            p_values=p_values,
            q_values=q_values,
            threshold=threshold,
            target_fdr=self.target_fdr,
            n_candidates=n_features,
            method=self.name,
            warnings_raised=messages,
            untestable=tuple(untestable),
        )


# Exceedances at which the input test stops drawing for a pair (Besag &
# Clifford, 1991). Ten keeps the stopped p-value, 10/L, at least 10/B, and
# so out of reach of the correction's threshold except where the nulls of many
# pairs are rejected.
_STOP_EXCEEDANCES = 10


def _evaluate_stacked(node: Node, data: Mapping[str, np.ndarray]) -> np.ndarray:
    """Values of ``node`` with numpy broadcasting, without error checks.

    Every operator is elementwise, so a column given as a stack of row
    orders, one per row of a 2-D array, evaluates the expression once per
    order. Non-finite results are returned as they are, for the caller to
    count.
    """
    with np.errstate(all="ignore"):
        return _walk_stacked(node, data, {})


def _walk_stacked(current: Node, data: Mapping[str, np.ndarray], cache: dict[str, np.ndarray]) -> np.ndarray:
    """:func:`_evaluate_stacked` below ``current``, each subexpression once.

    A module-level function rather than a closure: a nested function that
    calls itself is a reference cycle, which kept every intermediate in
    ``cache`` alive until the garbage collector ran, over 7 GB in the input
    test on 7,000 selection rows.
    """
    values = cache.get(current.key)
    if values is None:
        if current.is_leaf:
            values = np.asarray(data[str(current.column)], dtype=np.float64)
        else:
            operands = [_walk_stacked(child, data, cache) for child in current.children]
            if current.const is not None:
                operands.append(current.const)
            values = np.asarray(OPERATORS[current.op].fn(*operands), dtype=np.float64)
        cache[current.key] = values
    return values


class _InputPermutationTest(PermutationSelector):
    """Permutation test of each input column inside each candidate expression.

    The test behind the estimators' ``input_test=True``. The screen asks
    whether a candidate is associated with the target; this asks, of each
    column the candidate reads, whether the candidate needs that column to
    be associated with it. It is what removes ``(x0*x1)/(x1 + x8)`` when
    ``x8`` is unrelated to everything: the expression is a genuine discovery
    under the screen's null, because ``x0*x1`` carries it, but ``x8`` is not.

    **Statistic.** The screen's: |Pearson correlation| of the candidate with
    the target for regression, eta-squared for classification.

    **Null draws.** The candidate re-evaluated with the rows of the tested
    column permuted, wherever the column occurs in it, and every other
    column as it is. Draws continue up to the number of permutations the
    budget rule of :class:`PermutationSelector` sets for the number of
    tests, and the p-value is its add-one estimator, except that a pair
    stops at its tenth exceedance, after ``L`` draws, with the p-value
    ``10 / L``: the sequential estimator of Besag & Clifford (1991), valid
    in the same sense, which spends few draws on a column that is plainly
    not needed. The step-up correction is applied across every
    (candidate, column) pair. With a fixed ``random_state`` every pair is
    tested against the same permutations. A permutation on which the
    candidate is not finite everywhere counts as an exceedance, which can
    only raise the p-value.

    **Null and validity.** The null for a column is that it is independent
    of the target and of the candidate's other columns together. Under it,
    with rows drawn independently from one distribution, permuting the
    column's rows leaves the distribution of the data unchanged, so the
    p-values are exact in finite samples, whatever the expression. A column
    correlated with another input or with the target is not null in this
    sense even where the candidate would do as well without it, so its null
    can be rejected. Candidates that read a single column are not tested:
    permuting their only column is the same test as permuting the target,
    which the screen has run.

    **Cost.** Each draw re-evaluates the expression, so the time grows with
    the number of pairs, the number of draws the needed columns take and
    the number of rows, where the screen's draws are one matrix product.
    ``n_jobs`` threads share the pairs of each block of draws; the draws
    themselves, and so every p-value, are the same for every ``n_jobs``.

    References:
        Besag, J. & Clifford, P. (1991). Sequential Monte Carlo p-values.
        *Biometrika*, 78(2), 301-304.
    """

    name = "input_permutation"

    def __init__(self, *args, n_jobs: int | None = 1, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.n_jobs = n_jobs

    def test_inputs(
        self, nodes: Sequence[Node], data: Mapping[str, np.ndarray], target: np.ndarray
    ) -> tuple[list[tuple[int, str]], SelectionResult]:
        """Test every column of every candidate that reads more than one.

        Returns the (candidate index, column) pairs in the order tested, and
        a result over those pairs: ``selected`` holds the positions of the
        pairs whose column the candidate needs at the step-up level.
        """
        target = np.asarray(target).ravel()
        pairs = [
            (index, column)
            for index, node in enumerate(nodes)
            if len(columns := sorted(node.columns())) > 1
            for column in columns
        ]
        if not pairs:
            return pairs, SelectionResult(target_fdr=self.target_fdr, method=self.name)
        n_samples = target.shape[0]
        n_permutations, messages = self._permutation_budget(len(pairs))
        if self.problem_type == "classification":
            classes, codes = np.unique(target, return_inverse=True)
        else:
            centred_target = _standardise_target(target.astype(np.float64))
            target_norm = float(np.linalg.norm(centred_target))

        def statistic(values: np.ndarray) -> np.ndarray:
            """The statistic of each row of ``values``; inf where a row is not finite."""
            finite = np.all(np.isfinite(values), axis=1)
            values = np.where(finite[:, None], values, 0.0)
            with np.errstate(all="ignore"):
                if self.problem_type == "classification":
                    stat = self._classification_stat(_standardise(values.T), codes, len(classes))
                else:
                    # |Pearson correlation| row by row, as the screen computes
                    # it, with a row of (near) zero spread scoring 0. einsum
                    # rather than a matrix product, which would start BLAS
                    # threads inside each of the n_jobs workers.
                    centred = values - values.mean(axis=1, keepdims=True)
                    spread = _row_spreads(centred)
                    norms = spread * np.sqrt(n_samples) * target_norm
                    inner = np.abs(np.einsum("ij,j->i", centred, centred_target))
                    live = spread > 1e-12 * np.mean(np.abs(values), axis=1)
                    stat = np.divide(inner, norms, out=np.zeros_like(inner), where=live & (norms > 0))
            return np.where(finite, np.nan_to_num(stat), np.inf)

        margin = max(1e-12, 2.0 * _tie_slack(n_samples))
        observed = np.array([
            statistic(_evaluate_stacked(nodes[index], data).reshape(1, -1))[0] for index, _ in pairs
        ])
        exceedances = np.zeros(len(pairs), dtype=np.int64)
        stopped_at = np.zeros(len(pairs), dtype=np.int64)

        def update(positions: np.ndarray, permuted: dict, start: int, size: int) -> None:
            """Count one block's exceedances for ``positions``; each writes only its own entries."""
            for position in positions:
                index, column = pairs[position]
                values = _evaluate_stacked(nodes[index], {**data, column: permuted[column]})
                null = statistic(np.broadcast_to(values, (size, n_samples)))
                # Ties within rounding count against the column.
                running = exceedances[position] + np.cumsum(null >= observed[position] - margin)
                if running[-1] >= _STOP_EXCEEDANCES:
                    stopped_at[position] = start + int(np.argmax(running >= _STOP_EXCEEDANCES)) + 1
                exceedances[position] = min(int(running[-1]), _STOP_EXCEEDANCES)

        # Every pair sees the same permutations, drawn once per block. Blocks
        # start small and double, so a pair that stops early costs little.
        rng = np.random.default_rng(self.random_state)
        largest = int(max(1, min(512, _BLOCK_ELEMENTS // n_samples)))
        start, size = 0, min(64, largest)
        n_workers = min(int(effective_n_jobs(self.n_jobs)), len(pairs))
        # The workers write their counts into shared arrays, which a process backend set around the fit would copy.
        with Parallel(n_jobs=n_workers, require="sharedmem") if n_workers > 1 else nullcontext() as parallel:
            while start < n_permutations and not np.all(stopped_at):
                size = min(size, n_permutations - start)
                order = rng.permuted(np.tile(np.arange(n_samples), (size, 1)), axis=1)
                active = np.flatnonzero(stopped_at == 0)
                permuted = {
                    column: np.asarray(data[column])[order] for column in {pairs[i][1] for i in active}
                }
                if parallel is None or len(active) == 1:
                    update(active, permuted, start, size)
                else:
                    parallel(
                        delayed(update)(active[worker::n_workers], permuted, start, size)
                        for worker in range(min(n_workers, len(active)))
                    )
                start += size
                size = min(2 * size, largest)
        p_values = np.where(
            stopped_at > 0,
            _STOP_EXCEEDANCES / np.maximum(stopped_at, 1),
            (exceedances + 1.0) / (n_permutations + 1.0),
        )

        correct = _benjamini_hochberg if self.correction == "bh" else _benjamini_yekutieli
        selected = correct(p_values, self.target_fdr)
        q_values = _adjusted_p_values(p_values, self.correction)
        statistics = 1.0 - p_values
        threshold = float(np.min(statistics[selected])) if selected.size else float("inf")
        return pairs, SelectionResult(
            selected=np.sort(selected),
            statistics=statistics,
            p_values=p_values,
            q_values=q_values,
            threshold=threshold,
            target_fdr=self.target_fdr,
            n_candidates=len(pairs),
            method=self.name,
            warnings_raised=messages,
        )


# Draws for one column of the equation test: the budget rule's 20 m c(m) / q,
# as in PermutationSelector, capped here, and drawn in blocks of this many.
_EQUATION_TEST_MAX_DRAWS = 20_000
_EQUATION_TEST_BLOCK = 128


def _equation_input_test(
    nodes: Sequence[Node],
    fit_matrix: np.ndarray,
    fit_target: np.ndarray,
    data: Mapping[str, np.ndarray],
    target: np.ndarray,
    target_fdr: float,
    correction: str,
    random_state: Any,
    n_tests: int | None = None,
) -> tuple[list[str], np.ndarray] | None:
    """p-values of each column of a fitted linear equation, its coefficients frozen.

    The test behind the regression estimators' ``input_test="equation"``.
    The equation is the least-squares fit of ``fit_target`` on the terms
    ``nodes``, whose values on the fit rows are the columns of
    ``fit_matrix``. Its statistic is the mean squared error on the test
    rows, ``data`` and ``target``, which the fit did not see. A column is
    tested by permuting its test rows wherever it occurs in the equation,
    with the coefficients held as fitted: the null is that the column is
    independent of the target and of the other columns, under which the
    p-values are exact. Draws stop at the tenth that fits as well as the
    observed equation, after ``L`` draws, with the p-value ``10 / L``
    (Besag & Clifford, 1991); otherwise the p-value is the add-one estimator
    over the budget. A draw on which the equation is not finite counts as
    fitting as well. ``n_tests`` sets the budget when the correction covers
    more tests than this equation's columns.

    Returns the columns, sorted, and their p-values, or ``None`` when the
    equation is not finite on the test rows.
    """
    n_rows, n_terms = len(target), len(nodes)
    with np.errstate(all="ignore"):
        terms = np.column_stack(
            [np.broadcast_to(_evaluate_stacked(node, data), (n_rows,)) for node in nodes]
        )
    if not np.all(np.isfinite(terms)):
        return None
    with np.errstate(over="ignore", under="ignore"):
        target_var = float(np.var(target))
    if not (np.isfinite(target_var) and target_var > 0.0):
        peak = float(max(np.max(np.abs(target)), np.max(np.abs(fit_target))))
        if np.isfinite(peak) and peak > 0.0:
            fit_target = fit_target / peak
            target = target / peak
            target_var = float(np.var(target))
    # Each term less its first value and its mean, over its spread: beside a column of ones, a
    # term with a large offset, such as a time in seconds since 1970, would lose its slope.
    origin = fit_matrix[0]
    centre = (fit_matrix - origin).mean(axis=0)
    centred = fit_matrix - origin - centre
    spread = np.array([_scaled_std(column) or 1.0 for column in centred.T])
    level = float(fit_target.mean())
    slopes = np.linalg.pinv(centred / spread) @ (fit_target - level)

    def part(t: int, values: np.ndarray) -> np.ndarray:
        """What term ``t`` adds to the equation where it has these values."""
        return slopes[t] * ((values - origin[t] - centre[t]) / spread[t])

    columns = sorted(set().union(*(node.columns() for node in nodes)))
    n_tests = len(columns) if n_tests is None else n_tests
    scale = float(np.sum(1.0 / np.arange(1, n_tests + 1))) if correction == "by" else 1.0
    budget = int(min(_EQUATION_TEST_MAX_DRAWS, np.ceil(20 * n_tests * scale / target_fdr)))
    rng = np.random.default_rng(random_state)
    p_values = np.empty(len(columns))
    for position, column in enumerate(columns):
        users = [t for t, node in enumerate(nodes) if column in node.columns()]
        # Only the terms that read the column change from draw to draw. The
        # observed loss is summed in the same order as the draws', so a draw
        # that leaves every row as it was ties with it exactly.
        others = [t for t in range(n_terms) if t not in users]
        remainder = target - level
        for t in others:
            remainder = remainder - part(t, terms[:, t])
        residual = remainder.copy()
        for t in users:
            residual -= part(t, terms[:, t])
        observed = float(np.mean(residual**2))
        # Squared error has the units of the squared response. Keep the tie
        # margin in those same units, including for an exact fit.
        tie_margin = max(1e-12, _tie_slack(n_rows)) * max(observed, target_var)
        exceedances, drawn, stopped = 0, 0, False
        while drawn < budget and not stopped:
            block = min(_EQUATION_TEST_BLOCK, budget - drawn)
            orders = np.argsort(rng.random((block, n_rows)), axis=1)
            stacked = dict(data)
            stacked[column] = np.asarray(data[column])[orders]
            residual = np.broadcast_to(remainder, (block, n_rows)).copy()
            with np.errstate(all="ignore"):
                for t in users:
                    residual -= part(t, _evaluate_stacked(nodes[t], stacked))
                losses = np.mean(residual**2, axis=1)
            finite = np.all(np.isfinite(residual), axis=1)
            as_good = ~finite | (losses <= observed + tie_margin)
            running = exceedances + np.cumsum(as_good)
            reached = np.flatnonzero(running >= _STOP_EXCEEDANCES)
            if reached.size:
                drawn += int(reached[0]) + 1
                stopped = True
            else:
                drawn += block
                exceedances = int(running[-1])
        p_values[position] = (
            _STOP_EXCEEDANCES / drawn if stopped else (1.0 + exceedances) / (1.0 + drawn)
        )
    return columns, p_values


# --------------------------------------------------------------------------- #
# Knockoff threshold
# --------------------------------------------------------------------------- #


def knockoff_threshold(statistics: np.ndarray, target_fdr: float, offset: Offset = 1) -> float:
    """Data-dependent threshold of the knockoff filter.

    Finds the smallest positive cut ``t`` at which
    ``(offset + #{W_j <= -t}) / #{W_j >= t} <= target_fdr``. ``offset=1``
    gives knockoff+ (finite-sample FDR control); ``offset=0`` controls a
    modified FDR.
    """
    if offset not in (0, 1):
        raise ValueError(f"offset must be 0 or 1, got {offset}")
    statistics = np.asarray(statistics, dtype=np.float64)
    positive = statistics[statistics > 0]
    if positive.size == 0:
        return float("inf")
    for cut in np.sort(np.unique(positive)):
        n_negative = int(np.sum(statistics <= -cut))
        n_positive = int(np.sum(statistics >= cut))
        if n_positive == 0:  # pragma: no cover - defensive
            continue
        if (offset + n_negative) / n_positive <= target_fdr:
            return float(cut)
    return float("inf")


# --------------------------------------------------------------------------- #
# Knockoff selector
# --------------------------------------------------------------------------- #


class KnockoffSelector(Selector):
    """Knockoff filter with automatic fixed-X / model-X routing.

    **Fixed-X** (Barber & Candès, 2015) is used when ``n > 2p``. The design
    is treated as fixed, so no assumption about the distribution of the
    features is required — deterministic engineered columns are admissible.
    The finite-sample FDR guarantee (with ``offset=1``) requires the linear
    model ``y = X beta + eps`` with i.i.d. Gaussian noise, and a design of
    full column rank.

    **Statistic.** On the fixed-X path for regression, the signed maximum
    of the lasso path: ``W_j = max(Z_j, Z~_j) * sign(Z_j - Z~_j)``, where
    ``Z_j`` is the penalty at which column ``j`` first enters the path. It
    depends on the data only through the Gram matrix of originals and
    knockoffs and their inner products with the target, as the fixed-X
    guarantee requires. Elsewhere — model-X, where any statistic that
    swaps sign with the pair is valid, and the heuristic classification
    path — it is the difference of cross-validated lasso (or L1-logistic)
    coefficient magnitudes. Versions up to 0.5.0 used that difference on
    the fixed-X path too, where cross-validation looks at individual rows
    and the guarantee did not strictly cover it.

    **How far each knockoff is from its original.** Both constructions set
    the correlation of column ``j`` with its knockoff to ``1 - s_j``; the
    larger ``s_j``, the easier the lasso tells them apart. ``s_method``
    chooses ``s``. ``"equicorrelated"`` (default) uses one value,
    ``s_j = min(1, 2 lambda_min)``, so a single tight pair of columns
    shrinks ``s`` for every column. ``"ci"`` (conditional independence;
    Liu & Rigollet, 2019) uses ``s_j = c / (Sigma^-1)_jj``, i.e. ``c``
    times the share of column ``j`` that the other columns do not explain,
    with the largest ``c <= 1`` the construction allows. Constructed
    candidates come in groups of near-copies (``x``, ``x^2``, ``log x``),
    and there ``"ci"`` keeps ``s`` large for the columns outside the
    tightest group. Ke et al. (2024) found it more powerful than
    equicorrelated knockoffs on block and factor designs; in
    ``benchmarks/knockoff_s_method.py`` the gain was on constructed columns,
    while Gaussian block and factor designs came out about equal. Both
    satisfy the exchangeability identities, so the guarantee is the same.

    **Rank-deficient designs.** When the design covariance has an eigenvalue
    below 1e-6 — a constant column, a duplicate, or a column that is a linear
    combination of others, all common among constructed candidates — every
    valid knockoff of the columns involved equals the column itself, and the
    equicorrelated ``s`` makes every knockoff nearly equal its original. The
    lasso statistic is then decided by its tie-breaking between identical
    columns, which favours the originals, so knockoff+ selects nulls. The
    model-X construction fails the same way. Columns are therefore dropped,
    latest first, until the remaining covariance is well conditioned; the
    dropped columns get the statistic ``W = 0``, so they cannot be selected,
    and the warning lists them. The guarantee then covers the retained
    columns, and the fixed-X / model-X routing uses their count.

    **Model-X Gaussian** (Candès et al., 2018) is used when ``n <= 2p``, where
    the fixed-X construction does not exist, or when ``construction`` is
    ``"gaussian"``. It requires the features to be jointly Gaussian, an
    assumption engineered features violate, and a warning is recorded
    whenever it runs. Prefer :class:`PermutationSelector` in that regime.

    **Power and the offset.** ``offset=1`` requires
    ``(1 + #negatives)/#positives <= target_fdr``, unsatisfiable with fewer
    than ``1/target_fdr`` features regardless of signal; measured on a
    25-feature Gaussian design at level 0.1, ``offset=1`` recovered almost
    nothing while ``offset=0`` recovered everything. ``offset=1`` remains the
    default because it is the stated finite-sample guarantee; a warning fires
    when the design is too narrow for it.

    Args:
        target_fdr: Nominal false discovery rate.
        problem_type: ``"regression"`` or ``"classification"``. The fixed-X
            guarantee is stated for regression; classification uses the same
            machinery heuristically and records a warning.
        random_state: Seed (used by the model-X sampler and the orthogonal
            complement basis).
        offset: ``1`` for knockoff+ (default), ``0`` for the modified-FDR
            filter.
        shrinkage: Ridge term added to the covariance diagonal for numerical
            stability in the model-X construction. The fixed-X one uses the
            design's own Gram matrix, since a ridge, however small, breaks the
            identities its guarantee rests on.
        construction: ``"auto"`` (default), ``"fixed"``, or ``"gaussian"``.
        s_method: ``"equicorrelated"`` (default) or ``"ci"``; see above.
        warn_on_violation: Whether to check assumptions and record findings.
    """

    name = "knockoff"

    def __init__(
        self,
        target_fdr: float = 0.1,
        problem_type: ProblemType = "regression",
        random_state: int | None = 0,
        offset: Offset = 1,
        shrinkage: float = 1e-6,
        construction: Literal["auto", "fixed", "gaussian"] = "auto",
        s_method: Literal["equicorrelated", "ci"] = "equicorrelated",
        warn_on_violation: bool = True,
    ) -> None:
        super().__init__(target_fdr=target_fdr, problem_type=problem_type, random_state=random_state)
        if offset not in (0, 1):
            raise ValueError(f"offset must be 0 or 1, got {offset}")
        if shrinkage < 0:
            raise ValueError(f"shrinkage must be non-negative, got {shrinkage}")
        if construction not in ("auto", "fixed", "gaussian"):
            raise ValueError(f"construction must be 'auto', 'fixed', or 'gaussian', got {construction!r}")
        if s_method not in ("equicorrelated", "ci"):
            raise ValueError(f"s_method must be 'equicorrelated' or 'ci', got {s_method!r}")
        self.offset = offset
        self.shrinkage = shrinkage
        self.construction = construction
        self.s_method = s_method
        self.warn_on_violation = warn_on_violation

    # -- shared pieces ------------------------------------------------------ #

    def _covariance(self, standardised: np.ndarray, shrinkage: float = 0.0) -> tuple[np.ndarray, float, np.ndarray]:
        """The covariance, its smallest eigenvalue, and the inverse of the covariance plus ``shrinkage`` on its diagonal."""
        n_samples, n_features = standardised.shape
        raw_covariance = standardised.T @ standardised / n_samples
        # The reported eigenvalue is the raw one: folding the shrinkage into the
        # diagnostic would make the near-singularity check unsatisfiable (min
        # eigenvalue could never drop below the shrinkage itself).
        smallest = max(float(np.min(np.linalg.eigvalsh(raw_covariance))), 0.0)
        covariance = raw_covariance + shrinkage * np.eye(n_features)
        try:
            precision = np.linalg.inv(covariance)
        except np.linalg.LinAlgError:  # pragma: no cover - defensive
            precision = np.linalg.pinv(covariance)
        return raw_covariance, smallest, (precision + precision.T) / 2.0

    def _s_diagonal(
        self, covariance: np.ndarray, smallest: float, precision: np.ndarray, floor: float = 0.0
    ) -> np.ndarray:
        """Diagonal of ``S``: the largest multiple ``c <= 1`` of a base with ``S <= 2 Sigma``.

        The base ``d`` is all ones (equicorrelated) or ``1 / (Sigma^-1)_jj``
        (CI), and the bound is ``c <= 2 lambda_min(D^-1/2 Sigma D^-1/2)``.
        ``covariance`` and its eigenvalue ``smallest`` are without shrinkage,
        and ``floor`` bounds the eigenvalue from below.
        """
        n_features = covariance.shape[0]
        if self.s_method == "equicorrelated":
            base = np.ones(n_features)
            eigenvalue = smallest
        else:
            base = 1.0 / np.diag(precision)
            scaled = covariance / np.sqrt(np.outer(base, base))
            eigenvalue = max(float(np.min(np.linalg.eigvalsh(scaled))), 0.0)
        return min(2.0 * max(eigenvalue, floor), 1.0) * base

    @staticmethod
    def _matrix_sqrt(matrix: np.ndarray) -> np.ndarray:
        """Symmetric PSD square root via eigendecomposition, clipping noise."""
        symmetric = (matrix + matrix.T) / 2.0
        values, vectors = np.linalg.eigh(symmetric)
        return vectors @ np.diag(np.sqrt(np.clip(values, 0.0, None))) @ vectors.T

    @staticmethod
    def _independent_columns(standardised: np.ndarray) -> np.ndarray:
        """Indices of the columns knockoffs are built for.

        While the covariance of the retained columns has an eigenvalue below
        ``_SINGULAR_TOL``, the latest column carrying a substantial share of
        its eigenvector is dropped. Each drop removes one direction of the
        (near) null space, so earlier columns are kept in preference to later
        ones, and a constant column, whose standardised form is zero, is
        always dropped.
        """
        n_samples = standardised.shape[0]
        gram = standardised.T @ standardised / n_samples
        keep = np.arange(standardised.shape[1])
        while keep.size:
            values, vectors = np.linalg.eigh(gram[np.ix_(keep, keep)])
            if values[0] >= _SINGULAR_TOL:
                break
            weights = np.abs(vectors[:, 0])
            keep = np.delete(keep, np.flatnonzero(weights >= 0.5 * weights.max())[-1])
        return keep

    def _check_common(self, n_features: int) -> list[str]:
        messages: list[str] = []
        if self.problem_type == "classification":
            messages.append(
                "knockoff FDR guarantees are stated for the Gaussian linear model; "
                "the classification path is heuristic"
            )
        # knockoff+ needs (1 + #negatives) / #positives <= q, so at least
        # ceil(1/q) positive statistics; the tolerance keeps 1/0.1 at 10.
        minimum = int(np.ceil(1.0 / self.target_fdr - 1e-9))
        if self.offset == 1 and n_features < minimum:
            messages.append(
                f"offset=1 (knockoff+) with {n_features} features at target FDR "
                f"{self.target_fdr}: selection requires at least {minimum} features "
                "to be satisfiable; consider offset=0 or a higher target_fdr"
            )
        return messages

    # -- constructions ------------------------------------------------------ #

    def _fixed_x_knockoffs(self, standardised: np.ndarray) -> np.ndarray:
        """Fixed-X knockoffs (Barber & Candès, 2015).

        Requires ``n >= 2p + 1``. Constructs ``X~ = X (I - Sigma^-1 S) + U C``
        where ``S = diag(s)`` from :meth:`_s_diagonal`, ``U`` is an
        orthonormal basis of a p-dimensional subspace orthogonal to the
        column span of ``X`` and to the constant vector, and
        ``C' C = 2 S - S Sigma^-1 S``. The result satisfies ``X~' X~ = X' X``
        and ``X' X~ = X' X - S``, which is the exchangeability property the
        filter's guarantee rests on.

        ``U`` is kept orthogonal to the constant vector so the knockoffs are
        centred like the standardised design. The lasso that computes the
        statistic fits an intercept, which centres every column; knockoffs
        with non-zero means would lose part of their norm to that centring
        and the identities above would no longer hold for what the lasso
        sees. That extra direction is why one more row than ``2p`` is needed.
        """
        n_samples, n_features = standardised.shape
        # Without shrinkage, which the identities above do not survive.
        covariance, smallest, precision = self._covariance(standardised)
        s_matrix = np.diag(self._s_diagonal(covariance, smallest, precision))

        part_parallel = standardised - standardised @ precision @ s_matrix

        gram_c = 2.0 * s_matrix - s_matrix @ precision @ s_matrix
        c_factor = self._matrix_sqrt(gram_c)

        # Orthonormal basis of a p-dimensional subspace orthogonal to col(X)
        # and to the constant vector (see the docstring).
        # Any valid basis yields a valid knockoff copy; the seed only fixes
        # which one. Two robustness measures matter here:
        #
        # 1. The Gaussian draw uses a seed sequence spawned from random_state
        #    rather than random_state itself, so it cannot collide with a data
        #    matrix generated from the same seed elsewhere. A draw that is
        #    (nearly) a linear image of X projects to a rank-deficient
        #    residual, and QR of a rank-deficient matrix pads the missing
        #    directions arbitrarily — including back inside col(X).
        # 2. After QR, orthogonality to col(X) is re-imposed by a second
        #    projection and re-orthonormalisation, then verified. This turns a
        #    silent geometry failure into an explicit error.
        rng = np.random.default_rng(np.random.SeedSequence(self.random_state).spawn(1)[0])
        q_x, _ = np.linalg.qr(np.column_stack([np.ones(n_samples), standardised]))
        raw = rng.standard_normal((n_samples, n_features))
        raw -= q_x @ (q_x.T @ raw)
        u_basis, _ = np.linalg.qr(raw)
        u_basis -= q_x @ (q_x.T @ u_basis)
        u_basis, _ = np.linalg.qr(u_basis)
        residual = float(np.abs(q_x.T @ u_basis).max())
        if residual > 1e-8:  # pragma: no cover - requires adversarial input
            raise np.linalg.LinAlgError(
                f"could not construct a complement basis orthogonal to the design "
                f"(residual {residual:.2e}); the design may be numerically rank-deficient"
            )

        # Scaling: the Gram identities are stated at the Sigma = X'X/n
        # convention. With U orthonormal, (aU C)'(aU C)/n = (a^2/n) C'C, so
        # a = sqrt(n) makes the complement term contribute exactly C'C,
        # giving X~'X~/n = Sigma and X'X~/n = Sigma - S.
        return part_parallel + np.sqrt(n_samples) * (u_basis @ c_factor)

    def _model_x_knockoffs(self, standardised: np.ndarray) -> np.ndarray:
        """Gaussian model-X knockoffs by conditional sampling."""
        n_samples, n_features = standardised.shape
        covariance, smallest, precision = self._covariance(standardised, self.shrinkage)
        s_diag = self._s_diagonal(covariance, smallest, precision, floor=1e-10)

        conditional_mean = standardised - standardised @ precision @ np.diag(s_diag)
        conditional_cov = 2.0 * np.diag(s_diag) - np.diag(s_diag) @ precision @ np.diag(s_diag)
        factor = self._matrix_sqrt(conditional_cov)

        # A seed spawned from random_state, as for the fixed-X basis: drawn from
        # random_state itself, the noise would equal a data matrix generated
        # from the same seed and shape, and the knockoffs would be a fixed
        # linear image of the features instead of an independent copy.
        rng = np.random.default_rng(np.random.SeedSequence(self.random_state).spawn(1)[0])
        noise = rng.standard_normal((n_samples, n_features))
        return conditional_mean + noise @ factor.T

    # -- selection ---------------------------------------------------------- #

    def select(self, features: np.ndarray, target: np.ndarray) -> SelectionResult:
        features, target = self._validate(features, target)
        n_samples, n_features = features.shape
        standardised = _standardise(features)

        smallest = max(float(np.min(np.linalg.eigvalsh(standardised.T @ standardised / n_samples))), 0.0)
        keep = np.arange(n_features)
        if smallest < _SINGULAR_TOL:
            keep = self._independent_columns(standardised)
        dropped = np.setdiff1d(np.arange(n_features), keep)
        n_kept = keep.size

        use_fixed = self.construction == "fixed" or (
            self.construction == "auto" and n_samples > 2 * n_kept
        )
        if self.construction == "fixed" and n_samples <= 2 * n_kept:
            before = f" ({n_features} before dropping dependent columns)" if dropped.size else ""
            raise ValueError(
                f"fixed-X knockoffs require n >= 2p + 1 (a complement orthogonal to the "
                f"p columns and the intercept); got n={n_samples}, p={n_kept}{before}"
            )

        messages = self._check_common(n_kept) if self.warn_on_violation else []
        if dropped.size and self.warn_on_violation:
            listed = ", ".join(map(str, dropped[:10])) + (", ..." if dropped.size > 10 else "")
            messages.append(
                f"design covariance is near-singular (min eigenvalue {smallest:.2e}): "
                f"{dropped.size} column(s) are constant or linearly dependent on earlier ones. "
                "Their knockoffs would equal the originals and the lasso's tie-breaking would "
                "decide the statistics, so they were left out of the knockoff construction "
                f"and cannot be selected (columns {listed})"
            )
        if not use_fixed and self.warn_on_violation:
            reason = (
                "n <= 2p: falling back to model-X Gaussian knockoffs"
                if self.construction == "auto"
                else "model-X Gaussian knockoffs (construction='gaussian')"
            )
            messages.append(
                f"{reason}, which assume jointly Gaussian features — an assumption "
                "engineered features violate; prefer the permutation selector"
            )
        for message in messages:
            logger.warning("[beamfeat.selection] %s", message)

        statistics = np.zeros(n_features)
        if n_kept:
            retained = standardised[:, keep]
            knockoffs = self._fixed_x_knockoffs(retained) if use_fixed else self._model_x_knockoffs(retained)
            design = np.column_stack([retained, knockoffs])
            if use_fixed and self.problem_type == "regression":
                # Signed max: the larger entry penalty of the pair, signed by
                # which of the two entered first.
                entry = self._lasso_entry(design, target)
                original, knockoff = entry[:n_kept], entry[n_kept:]
                statistics[keep] = np.maximum(original, knockoff) * np.sign(original - knockoff)
            else:
                importance = self._lasso_importance(design, target)
                statistics[keep] = importance[:n_kept] - importance[n_kept:]

        threshold = knockoff_threshold(statistics, self.target_fdr, self.offset)
        selected = np.flatnonzero(statistics >= threshold) if np.isfinite(threshold) else np.empty(0, dtype=int)

        if self.offset == 1 and selected.size == 0 and self.warn_on_violation:
            # Distinguish "no evidence" from "the knockoff+ threshold could not
            # have selected at this configuration": report what offset=0 (the
            # modified-FDR filter) would have done, without applying it.
            alternative = knockoff_threshold(statistics, self.target_fdr, offset=0)
            if np.isfinite(alternative):
                n_alternative = int(np.sum(statistics >= alternative))
                messages.append(
                    f"knockoff+ (offset=1) selected nothing at target FDR {self.target_fdr}, "
                    f"but offset=0 — which controls only a modified FDR — would have "
                    f"selected {n_alternative} feature(s). If that trade-off is acceptable, "
                    "pass KnockoffSelector(offset=0) as the selector; the permutation "
                    "selector is the recommended default for engineered candidates"
                )
                logger.warning("[beamfeat.selection] %s", messages[-1])

        return SelectionResult(
            selected=np.sort(selected),
            statistics=statistics,
            p_values=None,
            threshold=threshold,
            target_fdr=self.target_fdr,
            n_candidates=n_features,
            method=self.name,
            warnings_raised=messages,
        )


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #


_SELECTORS: dict[str, type[Selector]] = {
    "knockoff": KnockoffSelector,
    "permutation": PermutationSelector,
}

_ALIASES = {"knockoffs": "knockoff", "model_x": "knockoff", "fixed_x": "knockoff", "perm": "permutation"}
# Aliases that name a knockoff construction select it, unless one is passed explicitly.
_ALIAS_KWARGS = {"model_x": {"construction": "gaussian"}, "fixed_x": {"construction": "fixed"}}


def make_selector(
    selector: str | Selector,
    target_fdr: float = 0.1,
    problem_type: ProblemType = "regression",
    random_state: int | None = 0,
    **kwargs,
) -> Selector:
    """Resolve a selector name or instance into a :class:`Selector`.

    An instance is returned as it is: its own settings (``target_fdr``
    among them) apply, and the other arguments here are not used.
    """
    if isinstance(selector, Selector):
        return selector
    if not isinstance(selector, str):
        raise TypeError(f"selector must be a string or Selector, got {type(selector).__name__}")
    key = _ALIASES.get(selector.lower(), selector.lower())
    kwargs = {**_ALIAS_KWARGS.get(selector.lower(), {}), **kwargs}
    selector_class = _SELECTORS.get(key)
    if selector_class is None:
        known = sorted(set(_SELECTORS) | set(_ALIASES))
        raise ValueError(f"unknown selector {selector!r}; choose from {known}")
    return selector_class(target_fdr=target_fdr, problem_type=problem_type, random_state=random_state, **kwargs)
