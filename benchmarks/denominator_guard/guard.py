"""Run-time variants of beamfeat 0.8.2's denominator guard, for measuring the change 0.8.3 made.

beamfeat 0.7.0 added a guard that rules out a reciprocal or a quotient whose denominator comes
within the pole margin of zero on the search rows (``beamfeat._operators._clear_of_pole``):
twice the spread of the ten values nearest zero, and at least 1% of the range. This module
replaces the domain predicates of the ``reciprocal`` and ``div`` operators with dispatchers
whose behaviour depends on the arm:

- ``default``: beamfeat's own predicates, unchanged.
- ``fix``: a denominator that is an input column on one side of zero needs only the floor
  margin, 1% of its range; any other denominator keeps beamfeat's margin.
- ``none``: the rules before the guard (0.6.x): the reciprocal needs a non-zero operand, and
  division has no predicate, a zero denominator failing as a floating-point error instead.

An input column is recognised by identity. The evaluator passes a leaf's own array, the
read-only view it keeps in ``Evaluator._leaves``, to the predicates, so every leaf array is
registered when an evaluator is built. beamfeat's installed files are not modified. The switch
reaches into 0.8.2's internals, so it requires that release: from 0.8.3, ``fix`` is the default
and is decided from the expression's nodes.
"""
from __future__ import annotations

import contextlib
import dataclasses
import weakref

import numpy as np

import beamfeat
import beamfeat._operators as _ops
import beamfeat.expression as _expr

if beamfeat.__version__ != "0.8.2":
    raise ImportError(f"guard.py switches beamfeat 0.8.2's rule; this is beamfeat {beamfeat.__version__}")

ARMS = ("default", "fix", "none")

_CLEAR_OF_POLE = _ops._clear_of_pole
_ORIGINAL = {name: _expr.OPERATORS[name].domain for name in ("reciprocal", "div")}
_LEAVES: dict[int, weakref.ref] = {}
_mode = "default"
calls = {"leaf": 0, "other": 0}  # predicate calls outside the default arm, by kind of denominator


def current() -> str:
    """The rule in force. It acts inside the beam search, so a memo of searches must key on it."""
    return _mode


def is_input_column(values: np.ndarray) -> bool:
    ref = _LEAVES.get(id(values))
    return ref is not None and ref() is values


def floor_only(denominator: np.ndarray) -> bool:
    """Whether 0 lies outside the denominator's values by at least the floor margin."""
    low, high = float(np.min(denominator)), float(np.max(denominator))
    if low <= 0.0 <= high:
        return False
    distance = low if low > 0.0 else -high
    return distance >= _expr.POLE_MARGIN_FLOOR * _expr._span(denominator)


def fixed(denominator: np.ndarray) -> bool:
    if is_input_column(denominator):
        calls["leaf"] += 1
        return floor_only(denominator)
    calls["other"] += 1
    return _CLEAR_OF_POLE(denominator)


def _reciprocal_domain(x: np.ndarray) -> bool:
    if _mode == "fix":
        return fixed(x)
    if _mode == "none":
        return bool(np.all(x != 0))
    return _ORIGINAL["reciprocal"](x)


def _div_domain(x: np.ndarray, y: np.ndarray) -> bool:
    if _mode == "fix":
        return fixed(y)
    if _mode == "none":
        return True
    return _ORIGINAL["div"](x, y)


def _install() -> None:
    _expr.OPERATORS["reciprocal"] = dataclasses.replace(_expr.OPERATORS["reciprocal"], domain=_reciprocal_domain)
    _expr.OPERATORS["div"] = dataclasses.replace(_expr.OPERATORS["div"], domain=_div_domain)
    original_init = _expr.Evaluator.__init__

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        for values in self._leaves.values():
            _LEAVES[id(values)] = weakref.ref(values)

    _expr.Evaluator.__init__ = init


@contextlib.contextmanager
def arm(name: str):
    """Run the enclosed fits under one arm's denominator rule."""
    global _mode
    if name not in ARMS:
        raise ValueError(f"unknown arm {name!r}")
    previous, _mode = _mode, name
    try:
        yield
    finally:
        _mode = previous


_install()
