"""Check the identity partial_scorer.py rests on, on random data.

The default score equals the partial correlation times sqrt(1 - R^2) of the
candidate on the incumbents; PartialCorrelationScorer gives the partial
correlation; with no incumbents the two scorers agree exactly.

Usage: python -I check_identity.py
"""

import sys
from pathlib import Path

import numpy as np

from beamfeat.scoring import CorrelationScorer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from partial_scorer import PartialCorrelationScorer  # noqa: E402


def residual(values, incumbents):
    design = np.column_stack([np.ones(len(values)), incumbents])
    return values - design @ np.linalg.lstsq(design, values, rcond=None)[0]


def main():
    rng = np.random.default_rng(0)
    n = 400
    incumbents = rng.normal(size=(n, 5))
    candidates = np.column_stack([
        incumbents[:, 0] + 0.3 * rng.normal(size=n),  # overlaps an incumbent
        incumbents[:, 0] ** 2,  # curves one
        rng.normal(size=n),  # unrelated
        incumbents[:, 1] * incumbents[:, 2],  # a product of two
        incumbents[:, 3] + 0.05 * rng.normal(size=n),  # a near copy
    ])
    target = incumbents[:, 0] - candidates[:, 0] + candidates[:, 1] + 0.5 * candidates[:, 3] + rng.normal(size=n)

    left = residual(target, incumbents)
    partial = np.array([abs(np.corrcoef(residual(c, incumbents), left)[0, 1]) for c in candidates.T])
    share = np.array([residual(c, incumbents).var() / c.var() for c in candidates.T])
    default = CorrelationScorer().score_batch(candidates, target, incumbents)
    scored = PartialCorrelationScorer().score_batch(candidates, target, incumbents)

    print("partial correlation        ", np.round(partial, 4))
    print("default score              ", np.round(default, 4))
    print("partial * sqrt(1 - R^2)    ", np.round(partial * np.sqrt(share), 4))
    print("PartialCorrelationScorer   ", np.round(scored, 4))
    assert np.allclose(default, partial * np.sqrt(share), rtol=0, atol=1e-10)
    assert np.allclose(scored, partial, rtol=0, atol=1e-10)
    assert np.array_equal(CorrelationScorer().score_batch(candidates, target),
                          PartialCorrelationScorer().score_batch(candidates, target))
    print("identity holds; without incumbents the two scorers agree exactly")


if __name__ == "__main__":
    main()
