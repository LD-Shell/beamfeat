"""The relativistic velocity law that the partial scorer lost: each depth's beam under both scorers.

The release comparison's Feynman item relativistic_velocity:0, with its
settings (max_depth=3, beam_width=40, random_state=0). The default search
builds (x0 + x1) * 1/((x0 * x1) + 1) at depth 3; this prints, for each
scorer, the beam each depth keeps and whether the law was built.

Usage: python -I lost_law.py
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "release_comparison")]

import harness  # noqa: E402
from partial_scorer import PartialCorrelationScorer  # noqa: E402

from beamfeat import BeamFeatRegressor  # noqa: E402
from beamfeat import search as search_module  # noqa: E402

LAW = "((x0 + x1) * 1/((x0 * x1) + 1))"
BEAMS = []
_run_depth = search_module.BeamSearch._run_depth


def recording(self, depth, state, *args, **kwargs):
    kept = _run_depth(self, depth, state, *args, **kwargs)
    BEAMS.append((depth, [str(node) for node in state.beam]))
    return kept


def main():
    search_module.BeamSearch._run_depth = recording
    X, y, X_test, y_test, _ = harness.feynman_data("relativistic_velocity", 0)
    beams = {}
    for scorer, kwargs in (("default", {}), ("partial", {"scorer": PartialCorrelationScorer()})):
        BEAMS.clear()
        model = BeamFeatRegressor(max_depth=3, beam_width=40, random_state=0, **kwargs).fit(X, y)
        beams[scorer] = dict(BEAMS)
        print(f"{scorer}: held-out R2 {model.score(X_test, y_test):.6f}, printed {model.formulas()}")
        for depth, names in BEAMS:
            print(f"  depth {depth}: {len(names)} kept")
        print(f"  depth-1 beam: {', '.join(beams[scorer][1])}")
        print(f"  law built: {any(LAW in names for names in beams[scorer].values())}")
    default, partial = set(beams["default"][1]), set(beams["partial"][1])
    print(f"depth 1, default only: {sorted(default - partial)}; partial only: {sorted(partial - default)}")


if __name__ == "__main__":
    main()
