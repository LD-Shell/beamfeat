"""Conservative checks on a finite, continuous input box for a fitted equation."""

from __future__ import annotations

import math
from itertools import product

from beamfeat.domain import _power_rule

try:
    from mpmath import iv
except ImportError:
    raise ImportError(
        "Checking bounds in domain_report() needs mpmath. Install it with pip install 'beamfeat[display]'."
    ) from None

CLEAR, POSSIBLE, VIOLATION = "clear", "possible", "violation"
TRIG = {"cos", "cos_scaled", "sin", "sin_scaled"}


def contains_root(op, phases):
    """Find a sine or cosine root between two attained argument values.

    A rounded index only proposes a root. Compare its entire interval
    against inner bounds on the attained range before using it.
    """
    left = min(x.b for x in phases)
    right = max(x.a for x in phases)
    if left > right:
        return False
    offset = 0.5 if op.startswith("cos") else 0.0
    start = float(left)
    if not math.isfinite(start) or abs(start) > 1e14:
        return False
    k = math.floor(start / math.pi - offset)
    for n in (k, k + 1, k + 2):
        root = (n + offset) * iv.pi
        if left <= root.a and root.b <= right:
            return True
    return False


class Domain:
    """Cache ranges within a single box, treating every coordinate as continuous."""

    power_rule = staticmethod(_power_rule)

    def __init__(self, box, *, point=False):
        self.box = {}
        for name, (lo, hi) in box.items():
            lo, hi = float(lo), float(hi)
            if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
                raise ValueError(f"Invalid bounds on {name}")
            self.box[name] = (lo, hi)
        self.point = point
        self.cache = {}
        self.vertices = {}

    def check(self, node, *, rule=None, shift=0.0, refine=True):
        """Check a node or a restriction on its value without inspecting unrelated operands."""
        if not set(node.columns()).issubset(self.box):
            return POSSIBLE
        status, _ = self.range(node)
        if rule is not None and status == CLEAR:
            status = self._condition(node, rule, shift)
        if status != POSSIBLE or not refine:
            return status
        return self._refine(node, rule, shift)[0]

    def enclose(self, node):
        """Return an enclosure only if every subbox was resolved."""
        if not node.columns().issubset(self.box):
            return POSSIBLE, None
        status, span = self.range(node)
        if status == POSSIBLE:
            return self._refine(node, None, 0.0)
        return status, span

    def _refine(self, node, rule, shift):
        # Spend the subdivision budget on unresolved pieces only. A
        # witnessed violation suffices, but every piece must pass for clear.
        names = sorted(k for k in node.columns() if self.box[k][0] < self.box[k][1])
        if not names:
            return POSSIBLE, None
        pending = [(self, 0)]
        clear = []
        unresolved = False
        splits = 0
        while pending:
            part, depth = pending.pop(0)
            status = part.check(node, rule=rule, shift=shift, refine=False)
            if status == VIOLATION:
                return VIOLATION, None
            if status == CLEAR:
                clear.append(part.range(node)[1])
                continue
            name = names[depth % len(names)]
            lo, hi = part.box[name]
            mid = lo * 0.5 + hi * 0.5
            if splits >= 31 or not lo < mid < hi:
                unresolved = True
                continue
            splits += 1
            for span in ((lo, mid), (mid, hi)):
                pending.append((type(self)({**part.box, name: span}), depth + 1))
        if unresolved:
            return POSSIBLE, None
        return CLEAR, iv.mpf([min(x.a for x in clear), max(x.b for x in clear)])

    def range(self, node):
        if node not in self.cache:
            try:
                result = self._evaluate(node)
            except (ArithmeticError, ValueError, TypeError):
                result = POSSIBLE, None
            self.cache[node] = result
        return self.cache[node]

    def _points(self, node):
        names = tuple(sorted(node.columns()))
        if len(names) > 5:
            return []
        if names not in self.vertices:
            self.vertices[names] = [
                type(self)({k: (x, x) for k, x in zip(names, corner)}, point=True)
                for corner in product(*(self.box[k] for k in names))
            ]
        return self.vertices[names]

    def _condition(self, node, rule, shift=0.0):
        value = self.range(node)[1] + shift
        if rule == "nonzero" and 0 not in value:
            return CLEAR
        if rule == "positive" and value.a > 0:
            return CLEAR
        if rule == "nonnegative" and value.a >= 0:
            return CLEAR
        if self.point:
            return POSSIBLE
        # A range that includes zero is only an enclosure. Seek a witness.
        points = self._points(node)
        attained = [p.range(node)[1] for p in points]
        values = [v + shift for v in attained if v is not None]
        if rule == "positive":
            proven = any(x.b <= 0 for x in values)
        elif rule == "nonnegative":
            proven = any(x.b < 0 for x in values)
        else:
            # All supported operations are continuous on a clear child box.
            proven = any(x == 0 for x in values) or (
                any(x.b < 0 for x in values) and any(x.a > 0 for x in values)
            )
            if not proven and node.op in TRIG and shift == 0:
                scale = 1.0 if node.const is None else node.const
                args = [p.range(node.children[0])[1] for p in points]
                phases = [x * scale for x in args if x is not None]
                proven = bool(phases) and contains_root(node.op, phases)
        return VIOLATION if proven else POSSIBLE

    def _evaluate(self, node):
        op = node.op
        if op == "leaf":
            return CLEAR, iv.mpf(list(self.box[node.column]))
        parts = [self.range(child) for child in node.children]
        if any(status == VIOLATION for status, _ in parts):
            return VIOLATION, None
        if any(status != CLEAR for status, _ in parts):
            return POSSIBLE, None
        c = node.const
        if op in ("div", "reciprocal", "inv_shift", "log", "log_shift", "sqrt", "pow"):
            rule = "nonzero"
            if op == "pow":
                rule = self.power_rule(c)
            elif op in ("log", "log_shift"):
                rule = "positive"
            elif op == "sqrt":
                rule = "nonnegative"
            shift = c if op in ("inv_shift", "log_shift") else 0.0
            if rule is not None:
                status = self._condition(node.children[-1], rule, shift)
                if status != CLEAR:
                    return status, None

        return self._compute(node, parts)

    @staticmethod
    def _compute(node, parts):
        op, c, x = node.op, node.const, parts[0][1]
        if len(parts) == 2:
            y = parts[1][1]
            same = node.children[0] == node.children[1]
            if op == "add":
                return CLEAR, x + y
            if op == "sub":
                return CLEAR, iv.mpf(0) if same else x - y
            if op == "mul":
                return CLEAR, x**2 if same else x * y
            if op == "div":
                return CLEAR, x / y
        if op in TRIG:
            argument = x if c is None else x * c
            return CLEAR, iv.cos(argument) if op.startswith("cos") else iv.sin(argument)
        if op in ("log", "log_shift"):
            return CLEAR, iv.log(x if c is None else x + c)
        if op == "sqrt":
            return CLEAR, iv.sqrt(x)
        if op == "abs":
            return CLEAR, abs(x)
        if op in ("square", "cube", "pow"):
            return CLEAR, x ** {"square": 2, "cube": 3, "pow": c}[op]
        if op in ("reciprocal", "inv_shift"):
            return CLEAR, 1 / (x if c is None else x + c)
        if op in ("exp", "exp_scaled"):
            arg = x if c is None else x * c
            if arg.a < -700 or arg.b > 700:
                return POSSIBLE, None
            return CLEAR, iv.exp(arg)
        # No continuity assumption for custom operators, switches or categories.
        return POSSIBLE, None
