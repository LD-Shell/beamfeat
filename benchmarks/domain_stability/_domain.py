"""Interval code shared with the package. Only the pilot expands the box."""

from beamfeat._interval import CLEAR, POSSIBLE, TRIG, VIOLATION
from beamfeat._interval import Domain as _Domain

__all__ = ["CLEAR", "POSSIBLE", "TRIG", "VIOLATION", "Domain", "expanded"]


class Domain(_Domain):
    """Keep the original pilot's search-time power rule for every exponent."""

    @staticmethod
    def power_rule(exponent):
        return "positive"


def expanded(box):
    return {k: (lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo)) for k, (lo, hi) in box.items()}
