"""Conservative checks on a finite, continuous input box for a fitted equation."""

from __future__ import annotations

import math
import sys
from itertools import product

from beamfeat.domain import _power_rule

try:
    from mpmath import iv as _global_iv
except ImportError:
    raise ImportError(
        "Checking bounds in domain_report() needs mpmath. Install it with pip install 'beamfeat[display]'."
    ) from None

# Keep a private 53-bit context so external changes to mpmath.iv.dps/prec never leak in.
iv = type(_global_iv)()
iv.prec = 53

CLEAR, POSSIBLE, VIOLATION = "clear", "possible", "violation"
TRIG = {"cos", "cos_scaled", "sin", "sin_scaled"}
_NONMONOTONE = TRIG | {"square", "abs"}
_EXP_MAX = math.log(sys.float_info.max)
_EXP_MIN = math.log(sys.float_info.min)


def _float_representable(val):
    lo, hi = float(val.a), float(val.b)
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return False
    # A strictly nonzero mathematical enclosure that underflows to 0.0 in
    # float64 can fail in downstream logs or divisions.
    return not (0 not in val and (lo == 0.0 or hi == 0.0))


def _priority_columns(node, active):
    counts = {}
    nonmonotone = set()
    stack = [(node, False)]
    while stack:
        cur, inside = stack.pop()
        if cur.is_leaf:
            counts[cur.column] = counts.get(cur.column, 0) + 1
            if inside:
                nonmonotone.add(cur.column)
        else:
            even_pow = (
                cur.op == "pow"
                and cur.const is not None
                and cur.const.is_integer()
                and int(cur.const) % 2 == 0
            )
            child_inside = inside or cur.op in _NONMONOTONE or even_pow
            for child in cur.children:
                stack.append((child, child_inside))
    return [k for k in active if counts.get(k, 0) > 1 or k in nonmonotone]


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
    for n in (k - 1, k, k + 1, k + 2):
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
        active = sorted(k for k in node.columns() if self.box[k][0] < self.box[k][1])
        if not active:
            return POSSIBLE, None
        names = _priority_columns(node, active) or active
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
        if names not in self.vertices:
            if len(names) <= 5:
                corners = product(*(self.box[k] for k in names))
            else:
                lo = tuple(self.box[k][0] for k in names)
                hi = tuple(self.box[k][1] for k in names)
                mid = tuple(self.box[k][0] * 0.5 + self.box[k][1] * 0.5 for k in names)
                samples = {lo, hi, mid}
                for j, k in enumerate(names):
                    for end in self.box[k]:
                        samples.add(mid[:j] + (end,) + mid[j + 1 :])
                corners = sorted(samples)
            self.vertices[names] = [
                type(self)({k: (x, x) for k, x in zip(names, corner)}, point=True)
                for corner in corners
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
            if (
                (rule == "positive" and value.b <= 0)
                or (rule == "nonnegative" and value.b < 0)
                or (rule == "nonzero" and value == 0)
            ):
                return VIOLATION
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
        out = None
        if len(parts) == 2:
            y = parts[1][1]
            same = node.children[0] == node.children[1]
            if op == "add":
                out = x + y
            elif op == "sub":
                out = iv.mpf(0) if same else x - y
            elif op == "mul":
                out = x**2 if same else x * y
            elif op == "div":
                out = iv.mpf(1) if same else x / y
        elif op in TRIG:
            argument = x if c is None else x * c
            out = iv.cos(argument) if op.startswith("cos") else iv.sin(argument)
        elif op in ("log", "log_shift"):
            out = iv.log(x if c is None else x + c)
        elif op == "sqrt":
            out = iv.sqrt(x)
        elif op == "abs":
            out = abs(x)
        elif op in ("square", "cube", "pow"):
            out = x ** {"square": 2, "cube": 3, "pow": c}[op]
        elif op in ("reciprocal", "inv_shift"):
            out = 1 / (x if c is None else x + c)
        elif op in ("exp", "exp_scaled"):
            arg = x if c is None else x * c
            if arg.a < _EXP_MIN or arg.b > _EXP_MAX:
                return POSSIBLE, None
            out = iv.exp(arg)
        # No continuity assumption for custom operators, switches or categories.
        if out is None or not _float_representable(out):
            return POSSIBLE, None
        return CLEAR, out
