"""Experimental frequency fits on inputs and their products."""

import numpy as np

from beamfeat import BeamSearch
from beamfeat.expression import OPERATORS, NodeError, transform
from beamfeat.parametric import fit_constants
from beamfeat.scoring import CorrelationScorer

OPS = ("sin_scaled", "cos_scaled")


class ResidualProbe(BeamSearch):
    """Fit frequencies on an input or pair product after removing other main effects."""

    def run(self, data, target, **kwargs):
        # _search passes only the search partition, before screening.
        self.names = list(data)
        self.y = np.asarray(target, dtype=float)
        x = np.column_stack(list(data.values())).astype(float)
        x -= x.mean(axis=0)
        std = x.std(axis=0)
        x /= np.where(std > 0, std, 1.0)
        x2 = x**2
        x2 -= x2.mean(axis=0)
        # A ridge-stabilized additive trend. Keep contributions grouped by input.
        design = np.hstack((x, x2))
        gram = design.T @ design
        gram.flat[:: len(gram) + 1] += 1.0
        linear, quadratic = np.split(np.linalg.solve(gram, design.T @ (self.y - self.y.mean())), 2)
        self.main = x * linear + x2 * quadratic
        self.resid = self.y - self.main.sum(axis=1)
        return super().run(data, target, **kwargs)

    def _fit(self, parents, values, prepared, seen, n_partners=None):
        proposals, rejected = super()._fit(parents, values, prepared, seen, n_partners)
        if prepared is None:
            return proposals, rejected
        for i, node in enumerate(parents):
            if not (node.is_leaf or (node.op == "mul" and all(c.is_leaf for c in node.children))):
                continue
            keep = [self.names.index(col) for col in sorted(node.columns())]
            response = CorrelationScorer().prepare(self.resid + self.main[:, keep].sum(axis=1))
            if response is None:
                continue
            for op in OPS:
                for fitted in fit_constants(OPERATORS[op], values[:, i], response):
                    try:
                        candidate = transform(op, node, const=fitted.value)
                    except NodeError:
                        continue
                    if candidate not in seen and candidate.depth <= self.max_depth:
                        proposals.append(candidate)
                        seen.add(candidate)
        return proposals, rejected
