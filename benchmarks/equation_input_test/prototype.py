"""The equation input test as it was measured, for both problem types, outside beamfeat.

The records in results/ were made with this code. For regression it is what beamfeat's
input_test="equation" does: check_identity.py fits both on 21 items and finds the same terms
and coefficients. For classification, which beamfeat does not offer, the frozen equation is
the logistic model as beamfeat prints it (terms standardised on the fit rows,
logistic_regression(C=self.C)) and the statistic is the log-loss on the test rows
(probabilities clipped at 1e-6); the Brier score gave the same fits on every item tried.

The forward step, run over every candidate on the search rows, chooses an equation, fitted
there. Each column it reads is tested on the selection rows by permuting its rows everywhere
it occurs, with the coefficients frozen; Besag-Clifford sequential p-values; BY (or BH) over
the columns. The screen and forward step then run as usual over the screened terms whose
columns all had their null rejected.
"""
from __future__ import annotations

import math

import numpy as np

from beamfeat import BeamFeatClassifier, BeamFeatRegressor
from beamfeat._compat import logistic_regression
from beamfeat.expression import Evaluator
from beamfeat.selection import _benjamini_hochberg, _evaluate_stacked

MAX_BUDGET = 20_000
BLOCK = 128
CLIP = 1e-6


def _terms(nodes, data, n):
    return np.column_stack([np.broadcast_to(_evaluate_stacked(node, data), (n,)) for node in nodes])


class _FrozenRegression:
    def __init__(self, F, y):
        coef = np.linalg.pinv(np.hstack([np.ones((len(y), 1)), F])) @ y
        self.b0, self.beta = coef[0], coef[1:]

    def loss(self, T, y):  # T (..., n, k)
        return np.mean((y - self.b0 - T @ self.beta) ** 2, axis=-1)


class _FrozenLogistic:
    def __init__(self, F, y, C, kind, random_state):
        self.mean, sd = F.mean(axis=0), F.std(axis=0)
        self.sd = np.where(sd > 0, sd, 1.0)
        self.model = logistic_regression(C=C, max_iter=2000, random_state=random_state).fit(
            (F - self.mean) / self.sd, y)
        self.classes = self.model.classes_
        self.W, self.b = self.model.coef_, self.model.intercept_
        self.kind = kind

    def proba(self, T):
        Z = (T - self.mean) / self.sd
        logits = Z @ self.W.T + self.b  # (..., n, 1) binary or (..., n, K)
        if logits.shape[-1] == 1:
            p1 = 1.0 / (1.0 + np.exp(-np.clip(logits[..., 0], -500, 500)))
            return np.stack([1.0 - p1, p1], axis=-1)
        logits = logits - logits.max(axis=-1, keepdims=True)
        e = np.exp(logits)
        return e / e.sum(axis=-1, keepdims=True)

    def loss(self, T, y):
        P = self.proba(T)
        index = np.searchsorted(self.classes, y)
        known = (index < len(self.classes)) & (self.classes[np.minimum(index, len(self.classes) - 1)] == y)
        index = np.minimum(index, len(self.classes) - 1)
        p_true = np.take_along_axis(P, np.broadcast_to(index[:, None], P.shape[:-1] + (1,)), axis=-1)[..., 0]
        p_true = np.where(known, p_true, 0.0)
        if self.kind == "brier":
            onehot = np.zeros(P.shape[-2:])
            onehot[np.arange(len(y))[known], index[known]] = 1.0
            return np.mean(np.sum((P - onehot) ** 2, axis=-1), axis=-1)
        return np.mean(-np.log(np.clip(p_true, CLIP, 1.0)), axis=-1)


def equation_input_test(nodes, data, y, frozen, q, correction, seed):
    """(status, p_values {input: p}) for the frozen model on the test rows."""
    n, k = len(y), len(nodes)
    T = _terms(nodes, data, n)
    if not np.all(np.isfinite(T)):
        return "not_finite", {}
    observed = float(frozen.loss(T, y))
    inputs = sorted(set().union(*(node.columns() for node in nodes)))
    m = len(inputs)
    scale = sum(1.0 / i for i in range(1, m + 1)) if correction == "by" else 1.0
    budget = int(min(MAX_BUDGET, math.ceil(20 * m * scale / q)))
    rng = np.random.default_rng(seed)
    p_values = {}
    for u in inputs:
        users = [t for t, node in enumerate(nodes) if u in node.columns()]
        exceed, drawn, stopped = 0, 0, False
        while drawn < budget and not stopped:
            b = min(BLOCK, budget - drawn)
            perms = np.argsort(rng.random((b, n)), axis=1)
            stacked = dict(data)
            stacked[u] = np.asarray(data[u])[perms]
            Tp = np.broadcast_to(T, (b, n, k)).copy()
            for t in users:
                Tp[:, :, t] = np.broadcast_to(_evaluate_stacked(nodes[t], stacked), (b, n))
            finite = np.all(np.isfinite(Tp), axis=(1, 2))
            hit = ~finite
            if finite.any():
                hit[finite] = frozen.loss(Tp[finite], y) <= observed + 1e-12
            cum = exceed + np.cumsum(hit)
            reach = np.flatnonzero(cum >= 10)
            if reach.size:
                drawn += int(reach[0]) + 1
                stopped = True
            else:
                drawn += b
                exceed = int(cum[-1])
        p_values[u] = 10.0 / drawn if stopped else (1.0 + exceed) / (1.0 + drawn)
    return "tested", p_values


class _EquationTestMixin:
    _clf_loss = "logloss"

    def _choose_terms(self, X, y, rows, feature_names, units, matrix, selection_data, selection_target,
                      candidate_nodes, screened):
        self.equation_test_status_, self.equation_test_dropped_inputs_, self.equation_test_p_values_ = None, [], {}
        allowed = self._allowed_terms(X, y, rows, feature_names, candidate_nodes, selection_data, selection_target)
        kept = set(screened)
        if allowed is not None:
            restricted = kept & allowed
            if restricted:
                kept = restricted
            else:
                self.equation_test_status_ = "none_survived"
        return super()._choose_terms(X, y, rows, feature_names, units, matrix, selection_data,
                                     selection_target, candidate_nodes, kept)

    def _allowed_terms(self, X, y, rows, feature_names, candidates, selection_data, selection_target):
        """Indices of candidates whose inputs all had their null rejected, or None if untested."""
        if not rows.use_holdout:
            self.equation_test_status_ = "no_holdout"
            return None
        search_data = {name: X[rows.search, j] for j, name in enumerate(feature_names)}
        ys = y[rows.search]
        columns, index = [], []
        ev = Evaluator(search_data)
        for i, node in enumerate(candidates):
            v = ev.transform_values(node)
            if v is not None and np.ptp(v) > 0:
                columns.append(v)
                index.append(i)
        if not columns:
            self.equation_test_status_ = "no_candidates"
            return None
        M = np.column_stack(columns)
        path = self._forward_path(M, ys, list(range(M.shape[1])))
        chosen = self._parsimonious_subset(M, ys, list(range(M.shape[1])), path)
        nodes = [candidates[index[j]] for j in chosen]
        F = M[:, chosen]
        if self._problem_type == "classification":
            if len(np.unique(ys)) < 2:
                self.equation_test_status_ = "one_class"
                return None
            frozen = _FrozenLogistic(F, ys, self.C, self._clf_loss, self.random_state)
        else:
            frozen = _FrozenRegression(F, ys)
        status, p_values = equation_input_test(nodes, selection_data, np.asarray(selection_target), frozen,
                                               self.target_fdr, self.selection_correction,
                                               0 if self.random_state is None else self.random_state)
        self.equation_test_status_, self.equation_test_p_values_ = status, p_values
        self.equation_test_formulas_ = [n.name for n in nodes]
        if status != "tested":
            return None
        inputs = sorted(p_values)
        level = self.target_fdr / (sum(1.0 / i for i in range(1, len(inputs) + 1))
                                   if self.selection_correction == "by" else 1.0)
        rejected = {inputs[i] for i in _benjamini_hochberg(np.array([p_values[u] for u in inputs]), level)}
        self.equation_test_dropped_inputs_ = sorted(set(inputs) - rejected)
        return {i for i, node in enumerate(candidates) if node.columns() <= rejected}


class EquationTestRegressor(_EquationTestMixin, BeamFeatRegressor):
    pass


class EquationTestClassifier(_EquationTestMixin, BeamFeatClassifier):
    pass
