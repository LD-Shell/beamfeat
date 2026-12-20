# Factoring fitted equations

The regressor's `sympy_equation(simplify=True)` groups repeated factors
without dropping terms, recomputing coefficients or cancelling poles.
This changes the display only. The original expression trees still
determine screening, refitting and prediction.

## Two-pass factoring

The second pass looks inside sums and products and can collect exactly
equal coefficients and higher powers shared by a subset of terms.
On the same 875 saved expressions, the two passes shortened 518 and
reduced the total node count from 50,070 to 43,999. Compared with the
[original factorizations](panel.csv), 340 were shorter and none grew.
The default black-box median fell from 108 to 98 nodes. This comparison
uses saved expressions and checks algebraic identities, without refitting.

## Original refit results

We repeated the [1,515 paired splits](../backward_elimination/README.md)
and compared the two exports of each fitted model on 2,525,420 test rows
per method. Factoring reduced the total from 147,984 to 131,174 nodes
(11.4%). It shortened 987 of 3,030 equations. Most of the savings came
from the planted-signal and proxy designs. The [table](summary.csv)
reports the median of dataset medians separately for each study.

| Study | Setting | Original | Factored | Fits shortened |
| --- | --- | ---: | ---: | ---: |
| Nine high-dimensional datasets | Default | 152 | 124 | 26/45 |
| Nine high-dimensional datasets | Backward | 42 | 42 | 12/45 |
| Five high-dimensional datasets | Default | 148 | 126 | 16/25 |
| Independent suite | Default | 78 | 78 | 15/45 |
| Calibration designs | Default | 62.5 | 52.75 | 631/1,000 |
| Known laws | Default | 10 | 10 | 2/60 |

Both exports start with the full raw-scale regression equation and
unevaluated SymPy operators. Eager algebra can remove poles and distribute
coefficients across sums, so counts can differ from the earlier benchmark.
For example, an unevaluated product of a variable and its reciprocal
retains both factors. The display algorithm groups repeated factors by
occurrence, including positive integer powers of a variable. It leaves
nonlinear subtrees intact and accepts only strict reductions in tree size.

The [identity check](checks.py) treats each distinct function, denominator,
root and floating-point coefficient as an independent symbol. It verifies
the polynomial identity after substituting these placeholders. In this
check a variable and its reciprocal have no algebraic relation. The
[runner](live.py) also compares selected formulas with the original fits,
checks deterministic output, checks that predictions before and after
export are identical and evaluates both exports with NumPy.

All finite-row masks agreed, including one undefined prediction. The
largest absolute discrepancy divided by one plus the absolute reference
value was 1.36 × 10⁻¹³ or less against the fitted prediction and below
5.52 × 10⁻¹⁴ between exports. The median CPU cost of the second, factored
export was 0.23 ms. It benefited from already initialized SymPy caches.
These checks do not establish identical floating-point behavior at
arbitrary inputs. Subsequent SymPy operations can change domains.

## Original replay on SRBench expressions

[Replaying](panel.py) the same rewrite on the 875 existing automatically
evaluated expressions shortened 401 and reduced total nodes from 50,070
to 45,864. The earlier polynomial-only pass reached 49,677. The new
rewrite can collect repeated functions and reciprocal factors. It leaves
numeric coefficients alone, so the earlier pass sometimes saved more on
sums with equal weights. Default black-box median size fell from 116 to
108. The first-principles median fell from 22 to 21. With backward
selection these medians changed from 52 to 51 and 16 to 16.
The [per-split table](panel.csv) uses the original expressions as supplied.
This replay cannot recover domain restrictions already lost during export.

## Reproduce

The [archive](exports.jsonl.gz) holds the sizes, timings and maximum errors
for each original fit. The original refits and replay used the simplifier
at `78c7898`. From the repository root, `report.py` reads those saved
refits and `panel.py` runs the current simplifier, replacing `panel.csv`.

```bash
export PYTHONPATH="$PWD/src" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
d=benchmarks/symbolic_simplification
python "$d/report.py"
python "$d/panel.py"
python -m pytest -q tests/test_symbolic.py
```

For a fresh paired refit (including the historical `backward` arm),
extract the source at `78c7898` with the same caches and Python
dependencies as the paired study and an empty `raw/` directory. Pass
`--default-only` to audit only the default arm on the current source.

```bash
work=$(mktemp -d)
git archive 78c7898 src | tar -x -C "$work"
PYTHONPATH="$work/src" python "$d/live.py" wide independent suite highdim designs stress junk feynman
python "$d/report.py" --pack
```
