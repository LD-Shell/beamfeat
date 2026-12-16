"""Compare refits of nested subsets with the original, locked regression."""

from __future__ import annotations

from time import process_time

import numpy as np
from growth import LIMIT, alarms, divisors, evaluate, nested_ratio, stress
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler

from beamfeat._prediction import _regression_output

POLICIES = ("original", "structural", "stress", "protected", "switch", "backup", "cap")
STATIC = POLICIES[:4]
LOSS = 0.005


class Equation:
    """A subset of the original columns. No candidate generation or testing."""

    def __init__(self, source, Z, y, drop):
        self.keep = [i for i in range(Z.shape[1]) if i not in drop]
        self.features_ = [source.features_[i] for i in self.keep]
        if not self.keep:
            self.model_, self.scaler_ = None, None
            self.intercept_, self.coef_ = float(np.mean(y)), np.empty(0)
        elif not drop:
            self.model_, self.scaler_ = source.model_, source.scaler_
            self.intercept_, self.coef_ = source.intercept_, source.coef_
        else:
            matrix = Z[:, self.keep]
            self.scaler_ = StandardScaler().fit(matrix)
            self.model_ = clone(source.model_).fit(self.scaler_.transform(matrix), y)
            self.intercept_, self.coef_ = self.model_.intercept_, self.model_.coef_

    def predict(self, Z):
        if not self.keep:
            return np.full(len(Z), self.intercept_)
        design = Z if len(self.keep) == Z.shape[1] else Z[:, self.keep]
        defined = np.isfinite(design).all(axis=1)
        if defined.all():
            return _regression_output(design, self.scaler_, self.model_)
        pred = np.full(len(Z), np.nan)
        if defined.any():
            pred[defined] = _regression_output(design[defined], self.scaler_, self.model_)
        return pred

    def to_sympy(self):
        return [node.to_sympy() for node in self.features_]


def groups(nodes):
    seen = [set(divisors(node)) for node in nodes]
    return [
        tuple(j for j, other in enumerate(seen) if i == j or current & other)
        for i, current in enumerate(seen)
    ]


class Trial:
    def __init__(self, model, X, y):
        self.model = model
        self.lo, self.hi, self.sd = float(y.min()), float(y.max()), float(y.std())
        if not 0 < self.sd < np.inf:
            raise ValueError("A nonconstant training response with finite scale is required")
        begin = process_time()
        matrix = evaluate(model, X)
        self.equations = {(): Equation(model, matrix, y, ())}
        base = self.equations[()].predict(matrix)
        base_err = np.mean(((base - y) / self.sd) ** 2)
        setup = process_time() - begin

        begin = process_time()
        self.structural = tuple(i for i, term in enumerate(model.features_) if nested_ratio(term))
        structural = process_time() - begin
        begin = process_time()
        self.stress_sd = stress(model, X, self.sd)
        self.stressed = tuple(map(int, np.flatnonzero(self.stress_sd > LIMIT)))
        probing = process_time() - begin
        begin = process_time()
        self.groups = groups(model.features_)
        group_cpu = process_time() - begin
        fit_cost, check_cost, self.loss = {(): 0.0}, {(): 0.0}, {(): 0.0}
        for drop in sorted({self.structural, self.stressed, *self.groups} - {()}):
            begin = process_time()
            eq = self.equations[drop] = Equation(model, matrix, y, drop)
            fit_cost[drop] = process_time() - begin
            begin = process_time()
            err = np.mean(((eq.predict(matrix) - y) / self.sd) ** 2)
            self.loss[drop] = float(err - base_err)
            check_cost[drop] = process_time() - begin
        protected = self.stressed if self.loss[self.stressed] <= LOSS else ()
        self.drop = dict(original=(), structural=self.structural, stress=self.stressed, protected=protected)
        probe_fit = setup + probing + fit_cost[self.stressed]
        checked = probe_fit + check_cost[self.stressed]
        self.extra = dict(
            original=0.0,
            structural=setup + structural + fit_cost[self.structural],
            stress=probe_fit,
            protected=checked,
            switch=checked,
            cap=0.0,
            backup=setup + group_cpu + sum(fit_cost[g] + check_cost[g] for g in set(self.groups)),
        )

    def route(self, Z, pred, alarm, growth):
        """All alternatives already exist. Route independently for each row."""
        result = pred.copy()
        applied = np.zeros(len(Z), dtype=bool)
        if not Z.shape[1]:
            return result, applied
        rows = np.flatnonzero(alarm & (np.max(growth, axis=1) > 0))
        ranks = np.argmax(growth[rows], axis=1)
        for j in np.unique(ranks):
            group = self.groups[j]
            if self.loss[group] <= LOSS:
                ids = rows[ranks == j]
                result[ids] = self.equations[group].predict(Z[ids])
                applied[ids] = True
        return result, applied

    def predict(self, X):
        begin = process_time()
        Z = evaluate(self.model, X)
        transform_cpu = process_time() - begin
        predictions, times, routes = {}, {}, {}
        for policy in STATIC:
            begin = process_time()
            predictions[policy] = self.equations[self.drop[policy]].predict(Z)
            times[policy] = transform_cpu + process_time() - begin
            routes[policy] = np.full(len(X), bool(self.drop[policy]))
        base = predictions["original"]
        begin = process_time()
        warn, alarm, growth = alarms(self.model, Z, base, self.lo, self.hi, self.sd)
        measured = times["original"] + process_time() - begin
        begin = process_time()
        routes["switch"] = alarm & bool(self.drop["protected"])
        predictions["switch"] = np.where(routes["switch"], predictions["protected"], base)
        times["switch"] = measured + times["protected"] - transform_cpu + process_time() - begin
        begin = process_time()
        predictions["backup"], routes["backup"] = self.route(Z, base, alarm, growth)
        times["backup"] = measured + process_time() - begin
        begin = process_time()
        routes["cap"] = alarm
        predictions["cap"] = np.clip(base, self.lo - LIMIT * self.sd, self.hi + LIMIT * self.sd)
        times["cap"] = times["original"] + process_time() - begin
        return predictions, times, routes, warn, alarm
