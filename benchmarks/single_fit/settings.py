"""Fixed training procedures, shared by the new and historical panels."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "refit_size"))

# Depth, beam width, fitted frequencies, regression preset.
SETTINGS = {
    "balanced": (2, 50, False, "default"),
    "A": (3, 50, False, "default"),
    "B": (2, 50, True, "default"),
    "C": (3, 50, True, "default"),
    "D": (3, 25, True, "compact"),
    "E": (2, 100, True, "default"),
    "F": (3, 100, False, "default"),
    "wide2": (2, 100, False, "default"),
    "compact": (2, 25, False, "compact"),
    "compact3": (3, 25, False, "compact"),
    "compact2t": (2, 25, True, "compact"),
    "minimal": (2, 50, False, "minimal"),
    "minimal3": (3, 50, False, "minimal"),
    "minimal2t": (2, 50, True, "minimal"),
    "minimal3t": (3, 50, True, "minimal"),
}
# Equivalent nominal settings in the old training grid.
OLD_IDS = {
    0: "A",
    1: "F",
    5: "balanced",
    6: "compact",
    7: "compact3",
    8: "minimal",
    9: "minimal3",
    10: "B",
    11: "C",
}


def params(label):
    from beamfeat.search import DEFAULT_FITTED

    depth, width, trig, preset = SETTINGS[label]
    result = dict(preset=preset, max_depth=depth, beam_width=width)
    if trig:
        result["fitted_ops"] = DEFAULT_FITTED + ("sin_scaled", "cos_scaled")
    return result
