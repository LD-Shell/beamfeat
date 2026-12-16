"""Compare smaller screened equations on a disjoint validation sample."""

from __future__ import annotations

import math

import numpy as np

from beamfeat._rendering import _tree_size
from beamfeat.expression import Evaluator, Node
from beamfeat.scoring import is_constant


def term_cost(node: Node) -> int:
    """Occurrences in the unsimplified equation after adding one weighted term.

    The running sum starts with an intercept. Each term adds an addition,
    a multiplication, a coefficient and the entire expression tree.
    """
    return 3 + _tree_size(node)


def choose_equation(matrix, target, validation, response, costs, *, alpha, tolerance, backward):
    """Compare refitted prefixes, then try deleting any one remaining term.

    The training scaler and, for auto, the ridge strength are fitted once
    without the validation sample. Every trial re-solves the ridge system
    for its own columns. The tolerance is relative to the best score seen
    anywhere on this path, so a sequence of small losses cannot accumulate.
    """
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler

    if is_constant(response) or not matrix.shape[1]:
        return None
    scaler = StandardScaler().fit(matrix)
    train = scaler.transform(matrix)
    valid = scaler.transform(validation)
    offset = float(target.mean())
    centered = target - offset
    resp_centered = response - response.mean()
    with np.errstate(over="ignore", under="ignore"):
        target_var = float(np.mean(centered**2))
        baseline = float(np.mean(resp_centered**2))
    y_scale = 1.0
    if not (math.isfinite(target_var) and target_var > 0.0 and math.isfinite(baseline) and baseline > 0.0):
        y_scale = float(max(np.max(np.abs(centered)), np.max(np.abs(resp_centered))))
        if not math.isfinite(y_scale) or y_scale == 0.0:
            return None
        centered = centered / y_scale
        baseline = float(np.mean((resp_centered / y_scale) ** 2))
    if alpha == "auto":
        ridge_target = target if y_scale == 1.0 else centered
        alpha = float(RidgeCV(alphas=np.logspace(-4, 4, 41)).fit(train, ridge_target).alpha_)
    trials = {}

    def assess(indices):
        if indices not in trials:
            cols = list(indices)
            u, s, vt = np.linalg.svd(train[:, cols], full_matrices=False)
            if alpha:
                factors = s / (s**2 + alpha)
            else:
                cutoff = max(train.shape[0], len(cols)) * np.finfo(float).eps * (s[0] if s.size else 0.0)
                safe = np.where(s > cutoff, s, 1.0)
                factors = np.where(s > cutoff, 1.0 / safe, 0.0)
            coefficients = vt.T @ (factors * (u.T @ centered))
            with np.errstate(all="ignore"):
                if y_scale == 1.0:
                    residual = response - (offset + valid[:, cols] @ coefficients)
                else:
                    residual = (response - offset) / y_scale - valid[:, cols] @ coefficients
                score = 1.0 - float(np.mean(residual**2)) / baseline
            trials[indices] = {
                "positions": indices,
                "nodes": 1 + sum(costs[i] for i in indices),
                "r2": score if np.isfinite(score) else -np.inf,
            }
        return trials[indices]

    def compact(candidate):
        return candidate["nodes"], -candidate["r2"], candidate["positions"]

    prefixes = [assess(tuple(range(k))) for k in range(1, len(costs) + 1)]
    best = max(prefixes, key=lambda row: row["r2"])
    if not np.isfinite(best["r2"]):
        return None
    high = best["r2"]
    current = best["positions"]
    if backward:
        while len(current) > 1:
            options = [assess(current[:i] + current[i + 1 :]) for i in range(len(current))]
            high = max(high, max(row["r2"] for row in options))
            acceptable = [row for row in options if row["r2"] >= high - tolerance]
            if not acceptable:
                break
            current = min(acceptable, key=compact)["positions"]
    choice = min((row for row in trials.values() if row["r2"] >= high - tolerance), key=compact)
    return {
        "choice": choice,
        "best_r2": high,
        "alpha": float(alpha),
        "prefixes": prefixes,
        "trials": list(trials.values()),
    }


def validate_path(X, y, rows, names, units, nodes, order, *, selection, alpha, tolerance):
    """Evaluate only screened terms. Never read the certification sample."""
    train = np.concatenate((rows.search, rows.selection))
    indices = np.concatenate((train, rows.validation))
    evaluator = Evaluator({name: X[indices, j] for j, name in enumerate(names)}, units=units)
    columns = []
    for i in order:
        values = evaluator.transform_values(nodes[i])
        if values is None:
            # Every subsequent prefix contains this undefined term.
            break
        columns.append(values)
    if not columns:
        return None
    values = np.column_stack(columns)
    return choose_equation(
        values[: len(train)],
        y[train],
        values[len(train) :],
        y[rows.validation],
        [term_cost(nodes[i]) for i in order[: len(columns)]],
        alpha=alpha,
        tolerance=tolerance,
        backward=selection == "backward",
    )
