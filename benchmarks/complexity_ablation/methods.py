"""Study interventions. No data generators, test outcomes or symbolic references enter here."""

from __future__ import annotations

from time import process_time

import numpy as np
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from beamfeat import BeamFeatRegressor
from beamfeat._prediction import _evaluate_by_row
from beamfeat.expression import Evaluator

ARMS = "A B C D E F G H R S T J K L AD SE PF NP XF".split()
CONTROLS = {"B", "R", "S", "T"}
CAPS = (*range(1, 11), None)


def settings(arm, n):
    params = {}
    if arm in CONTROLS | {"C", "SE", "PF"}:
        params["equation_selection"] = "path"
    if arm in {"D", "K", "L", "H"}:
        params["equation_selection"] = "backward"
    if arm in {"E", "J", "K", "H"}:
        params["node_penalty"] = 0.0001
    if arm == "F":
        params["node_penalty"] = 0.0005
    if arm == "NP":
        # Supply the unweighted term costs to _forward_path.
        params["node_penalty"] = 1.0
    if arm in {"G", "J", "L", "H"}:
        params["beam_penalty"] = 0.002
    if arm == "AD" and n >= 200:
        params.update(equation_selection="backward", validation_fraction=min(0.2, max(0.05, 64 / n)))
    return params


def _predict_prefixes(model, X, y, valid):
    """Rerun the final coefficient fit for each distinct cap on a fold's own training data."""
    train = {f"x{i}": col for i, col in enumerate(X.T)}
    test = {f"x{i}": col for i, col in enumerate(valid.T)}
    mean = np.full(len(valid), np.mean(y))
    if not model.features_:
        return np.tile(mean[:, None], (1, len(CAPS)))
    order = model.equations_[-1]["features"]
    ranks = {node: i for i, node in enumerate(order)}
    evaluator = Evaluator(train)
    matrix = np.column_stack([evaluator.transform_values(node) for node in model.features_])
    values = np.column_stack([_evaluate_by_row(node, test, None, len(valid)) for node in model.features_])
    fits = {}
    predictions = []
    for cap in CAPS:
        cols = tuple(i for i, node in enumerate(model.features_) if cap is None or ranks[node] < cap)
        if cols not in fits:
            pred = mean.copy()
            if cols:
                scaler = StandardScaler().fit(matrix[:, cols])
                ridge = RidgeCV(alphas=np.logspace(-4, 4, 41)).fit(scaler.transform(matrix[:, cols]), y)
                good = np.isfinite(values[:, cols]).all(axis=1)
                if good.any():
                    pred[good] = ridge.predict(scaler.transform(values[good][:, cols]))
            fits[cols] = pred
        predictions.append(fits[cols])
    return np.column_stack(predictions)


def cross_fit_cap(X, y, seed):
    if len(y) < 30 or not np.var(y):
        return None
    squared = np.empty((len(y), len(CAPS)))
    for train, valid in KFold(3, shuffle=True, random_state=seed).split(X):
        model = BeamFeatRegressor(random_state=seed).fit(X[train], y[train])
        pred = _predict_prefixes(model, X[train], y[train], X[valid])
        squared[valid] = (pred - y[valid, None]) ** 2
    loss = squared.mean(axis=0)
    return CAPS[np.flatnonzero(loss <= loss.min() + 0.005 * np.var(y))[0]]


def _one_se(X, y, rows, names, nodes, order, alpha, best):
    train = np.concatenate((rows.search, rows.selection))
    indices = np.concatenate((train, rows.validation))
    evaluator = Evaluator({name: X[indices, i] for i, name in enumerate(names)})
    matrix = np.column_stack([evaluator.transform_values(nodes[order[j]]) for j in best["positions"]])
    scaler = StandardScaler().fit(matrix[: len(train)])
    ridge = Ridge(alpha=alpha).fit(scaler.transform(matrix[: len(train)]), y[train])
    pred = ridge.predict(scaler.transform(matrix[len(train) :]))
    actual = y[rows.validation]
    return np.std((actual - pred) ** 2, ddof=1) / (np.var(actual) * np.sqrt(len(actual)))


class StudyRegressor(BeamFeatRegressor):
    """Use the package implementation except at the named intervention."""

    arm = "A"
    cache = None
    cap = None
    saved_cpu = 0.0

    def _split_rows(self, n_samples):
        rows = super()._split_rows(n_samples)
        if self.arm in CONTROLS and rows.validation is not None:
            # Allocate the reserve independently of X and y. R restores both
            # halves, S restores only the screen, T restores only search.
            spare = np.random.default_rng(self.random_state).permutation(rows.validation)
            need = round(n_samples * self.selection_holdout) - len(rows.selection)
            selection = rows.selection
            search = rows.search
            if self.arm in {"R", "S"}:
                selection = np.sort(np.r_[selection, spare[:need]])
            if self.arm in {"R", "T"}:
                search = np.sort(np.r_[search, spare[need:]])
            self._holdout_rows_ = selection
            self.validation_indices_ = np.setdiff1d(np.arange(n_samples), np.r_[search, selection])
            rows = rows._replace(search=search, selection=selection, validation=None)
        self.partition = rows
        return rows

    def _search(self, X, y, rows, feature_names, units):
        # Each cache lives inside exactly one outer split, with fixed data,
        # seed and operator menu. Screening and all later stages always run.
        key = (self.beam_penalty, rows.search.tobytes())
        self.saved_cpu = 0.0
        if self.cache is not None and key in self.cache:
            nodes, self.search_result_, self.saved_cpu = self.cache[key]
            return list(nodes)
        start = process_time()
        nodes = super()._search(X, y, rows, feature_names, units)
        if self.cache is not None:
            self.cache[key] = (tuple(nodes), self.search_result_, process_time() - start)
        return nodes

    def _forward_path(self, matrix, target, screened, penalties=None):
        if self.arm == "NP":
            _, scores, stop = super()._forward_path(matrix, target, screened)
            m = len(target)
            residual = np.clip((1 - scores[stop - 1]) * (m - 1) / max(1, m - 1 - stop), 0, 1)
            self.estimated_cost = residual * np.log(m) / (8 * m)
            penalties = penalties * self.estimated_cost
        return super()._forward_path(matrix, target, screened, penalties)

    def _parsimonious_subset(self, matrix, target, screened, path=None):
        if self.arm == "XF" and self.cap is not None:
            return sorted(path[0][: min(path[2], self.cap)])
        return super()._parsimonious_subset(matrix, target, screened, path)

    def _choose_terms(
        self,
        X,
        y,
        rows,
        feature_names,
        units,
        matrix,
        selection_data,
        selection_target,
        candidate_nodes,
        screened,
    ):
        keep, retest, path = super()._choose_terms(
            X,
            y,
            rows,
            feature_names,
            units,
            matrix,
            selection_data,
            selection_target,
            candidate_nodes,
            screened,
        )
        report = self.equation_validation_
        if self.arm in {"SE", "PF"} and report:
            prefixes = [r for r in report["prefixes"] if np.isfinite(r["r2"])]
            if self.arm == "SE":
                best = max(prefixes, key=lambda r: r["r2"])
                width = _one_se(X, y, rows, feature_names, candidate_nodes, path[0], report["alpha"], best)
                choice = next(r for r in prefixes if r["r2"] >= best["r2"] - width)
            else:
                # Positive cost and increasing prefix sizes rule out dominated points.
                span = max(1, prefixes[-1]["nodes"] - prefixes[0]["nodes"])
                choice = max(prefixes, key=lambda r: r["r2"] - 0.005 * r["nodes"] / span)
            report["choice"] = choice
            keep = sorted(path[0][i] for i in choice["positions"])
        return keep, retest, path


def fit_arm(arm, X, y, seed, cache=None):
    model = StudyRegressor(random_state=seed, **settings(arm, len(y)))
    model.arm = arm
    model.cache = cache
    if arm == "XF":
        model.cap = cross_fit_cap(X, y, seed)
    model.fit(X, y)
    model.cache = None
    return model
