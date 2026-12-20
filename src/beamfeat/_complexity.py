"""Equation tree size accounting for penalized regression."""

from __future__ import annotations

from beamfeat._rendering import _tree_size
from beamfeat.expression import Node


def term_cost(node: Node) -> int:
    """Occurrences in the unsimplified equation after adding one weighted term.

    The running sum starts with an intercept. Each term adds an addition,
    a multiplication, a coefficient and the entire expression tree.
    """
    return 3 + _tree_size(node)
