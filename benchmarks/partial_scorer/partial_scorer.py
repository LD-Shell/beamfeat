"""A search scorer that residualises the candidate as well as the target.

beamfeat's ``CorrelationScorer`` scores ``|corr(c, r)|``, where ``r`` is the
target's residual on the incumbent features. ``r`` is orthogonal to the
incumbents, so that score equals the partial correlation of ``c`` and the
target given the incumbents, times ``sqrt(1 - R^2)`` of ``c`` on them.
``PartialCorrelationScorer`` divides the factor out and scores the partial
correlation itself. With no incumbents the two give the same scores. For
classification it scores as the base class.

Written against beamfeat 0.10.0; it uses private helpers of
``beamfeat.scoring``.
"""

from __future__ import annotations

import numpy as np

from beamfeat.scoring import _BLOCK_BYTES, CorrelationScorer, _as_matrix, _standardise_block, column_stats

# A candidate whose share of variance outside the incumbents' span is below
# this counts as a copy of them, and scores zero against the residual.
FLOOR = 1e-6


class PartialCorrelationScorer(CorrelationScorer):
    """Absolute partial correlation with the target, given the incumbents."""

    name = "partial_correlation"
    separable = True

    def score_batch(self, candidates, target, incumbent=None):
        candidates, target, incumbent = self._validate(candidates, target, incumbent)
        return self.score_prepared(candidates, self._prepare_validated(target, incumbent))

    def prepare(self, target, incumbent=None):
        return self._prepare_validated(*self._validate_reference(target, incumbent))

    def _prepare_validated(self, target, incumbent):
        residual = super()._prepare_validated(target, incumbent)
        if residual is None or incumbent is None or self.problem_type == "classification":
            return residual
        # An orthonormal basis of the intercept and the standardised incumbents.
        centred = incumbent - incumbent.mean(axis=0)
        spread = centred.std(axis=0)
        columns = centred[:, spread > 0] / spread[spread > 0]
        design = np.column_stack([np.ones(len(target)), columns])
        basis, singular, _ = np.linalg.svd(design, full_matrices=False)
        keep = singular > singular[0] * max(design.shape) * np.finfo(float).eps
        return residual, basis[:, keep]

    def score_prepared(self, candidates, prepared, stats=None):
        candidates = _as_matrix(candidates)
        if prepared is None:
            return np.zeros(candidates.shape[1])
        if not isinstance(prepared, tuple):
            return super().score_prepared(candidates, prepared, stats)
        residual, basis = prepared
        n_rows, n_candidates = candidates.shape
        scores = np.empty(n_candidates)
        step = max(1, _BLOCK_BYTES // max(1, 8 * n_rows))
        for start in range(0, n_candidates, step):
            block = candidates[:, start : start + step]
            block_stats = column_stats(block) if stats is None else stats.take(slice(start, start + step))
            standardised = _standardise_block(block, block_stats)
            # The residual is orthogonal to the basis, so a candidate and its
            # residual on the basis have the same inner product with it.
            products = np.array([float(column @ residual) / n_rows for column in standardised.T])
            unique = 1.0 - ((basis.T @ standardised) ** 2).sum(axis=0) / n_rows
            usable = unique > FLOOR
            ratio = np.abs(products) / np.sqrt(np.where(usable, unique, 1.0))
            scores[start : start + step] = np.where(usable, ratio, 0.0)
        return np.clip(np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.0)
