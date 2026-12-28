"""The study's scoring, on formulas whose answer is known: `python check.py` prints nothing when all agree."""
import numpy as np
import run
import sympy as sp

POINTS = np.random.default_rng(0).uniform(1, 3, (400, 2))
EXACT = [  # law, model, whether the model is the law
    ("3*x0-x0**2-2*x0*x1", "2.9999*x0-1.0001*x0**2-2*x0*x1+0.0001", True),
    ("3*x0-x0**2-2*x0*x1", "2.99*x0-x0**2-2*x0*x1", False),
    ("(0.7-x0/1.2)/2.31", "0.30303-0.360750*x0", True),
    ("9.81-0.0021175*x0**2", "9.81-0.00211749*x0**2", True),
    ("9.81-0.0021175*x0**2", "9.81-0.0022*x0**2", False),
    ("9.81-0.0021175*x0**2", "9.81", False),
    ("sqrt(x0)", "1.0000001*x0**0.5", True),
    ("pow(x0,1/3)", "x0**0.3333", True),
    ("0.3*x0*sin(2*pi*x0)", "0.3*x0*sin(6.2832*x0)", True),
    ("x0+x1", "x0+x1+0.7", True),
    ("x0*x1", "x0*x1+0.02*x0", False),
    ("div(x0,x1)", "2.0*x0/x1", True),
    ("exp(50*x0*x1)", "5.1701839751397246e+62", False),
    ("exp(50*x0*x1)", "5.1701839751397246e+62*x0/x0", False),
    ("exp(50*x0*x1)", "exp(50*x0*x1)+3.0*x0", True),
    ("exp(200*x0)", "x1", False),
]
TERMS = [  # printed terms, whether they are 3*x0 - x0**2 - 2*x0*x1's
    (("x0", "x0**2", "x0*x1"), True),
    (("x0", "x0**2", "x0*x1", "x1"), False),
    (("x0", "x0*x1"), False),
    (("x0*(3-x0-2*x1)",), True),
    ((), False),
]

if __name__ == "__main__":
    for law, model, expected in EXACT:
        assert run.exact(law, sp.sympify(model), POINTS) == expected, (law, model)
    run.terms = lambda printed: [sp.sympify(term) for term in printed]
    target = 3 * POINTS[:, 0] - POINTS[:, 0] ** 2 - 2 * POINTS[:, 0] * POINTS[:, 1]
    for printed, expected in TERMS:
        assert run.right_terms(printed, POINTS, target) == expected, printed
