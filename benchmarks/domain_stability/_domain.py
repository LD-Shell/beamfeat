"""Interval code shared with the package. Only the pilot expands the box."""

from beamfeat._interval import CLEAR, POSSIBLE, TRIG, VIOLATION, Domain

__all__ = ["CLEAR", "POSSIBLE", "TRIG", "VIOLATION", "Domain", "expanded"]


def expanded(box):
    return {k: (lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo)) for k, (lo, hi) in box.items()}
