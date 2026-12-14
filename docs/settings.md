---
description: "Choose between beamfeat's default, a short equation (parsimony_alpha) and every column tested (input_test), and when to use the options for tall data, switches, weak terms and angles: what each prints, what it costs, what was measured."
---

# Choosing a setting

Every fit runs the same search and the same screen, and the screen's FDR
guarantee covers the same certified set whatever the setting. What changes is
which certified formulas the printed equation uses. The default and these
options cover what most fits need:

| you want | write | the printed equation | the cost |
| :-- | :-- | :-- | :-- |
| the best prediction | `BeamFeatRegressor()` | the formulas that predict best; on a noisy target, some extra terms | none |
| a short equation | `BeamFeatRegressor(parsimony_alpha=0.05)` | usually one to three terms | some accuracy where the target is not one compact formula |
| every column tested | `BeamFeatRegressor(input_test=True)` | no formula with a column whose null the test fails to reject | 2 to 7 times the fit time, and some accuracy on real data |
| every column tested in the whole equation | `BeamFeatRegressor(input_test="equation")` | as above, each column tested given the whole equation; regression only | about 2 times the fit time, and a little accuracy on some real data |

The same parameters work on `BeamFeatClassifier` and `BeamFeatTransformer`,
except `input_test="equation"`, which is for regression, and the options
combine.

## The three on one dataset

The target is `x0 * x1` with 25% noise, among ten columns that play no part
in it:

```python
import numpy as np
from beamfeat import BeamFeatRegressor

rng = np.random.default_rng(11)
X = rng.uniform(1, 6, (500, 12))
signal = X[:, 0] * X[:, 1]
y = signal + rng.normal(0, 0.25 * np.std(signal), 500)

for options in ({}, {"parsimony_alpha": 0.05}, {"input_test": True}):
    print(BeamFeatRegressor(random_state=0, **options).fit(X, y).equation())
```

```text
y = 1.052*(x0 * x1) - 0.4088*((x0 * x1) / (x0 + x6)) - 0.1452*((x3 / x0) - x1) + 0.1295*((x5 / x0) - x1) + 0.04642   [4 of 50 certified terms; parsimony=None prints all 50; parsimony_alpha=0.05 prints 1, selection-row R^2 0.935 against 0.939]
y = 1.013*(x0 * x1) - 0.1608   [1 of 50 certified terms; parsimony=None prints all 50]
y = 1.013*(x0 * x1) - 0.1608   [1 of 50 certified terms; parsimony=None prints all 8; input_test dropped 42]
```

The default adds three terms to the product, and each brings in a column the
target does not use: `x6`, `x3` or `x5`. Each adds a little to R² on the rows the
equation was chosen on, by fitting noise. The note at the end of the line
says how much: `parsimony_alpha=0.05` would print one term, for an R² of 0.935
against 0.939 on the selection rows, and it does stop before them.
`input_test` drops 42 of the 50 certified formulas, those with a column
whose null the test fails to reject, and the forward step then stops at the
product.

## The default: the best prediction

`BeamFeatRegressor()` adds certified formulas to the equation while each adds
at least 0.001 to R² (`parsimony_tol`). That is the right rule for prediction,
and on a target with little noise the equation is short anyway. On a noisy
target, though, the best of the many remaining formulas clears 0.001 by
fitting noise alone, so the equation grows terms that each add a little.
On `y = x0/x1` among ten unrelated columns, with noise as large as the signal,
the default printed a median of 9.5 terms, and 78 of its 92 terms over ten
fits read an unrelated column.

Keep the default when prediction comes first, and read its equation with
[`equations()`](guide/reading-a-fit.md#the-equation-at-every-size), which
shows how much each term adds. When `parsimony_alpha=0.05` would print fewer
terms, `equation()` ends with a note saying how many, and the R² of both
equations on the selection rows; `equations()` marks that line `a`.

## A short equation: `parsimony_alpha=0.05`

The forward step also stops at the first term whose gain fails to reject the
null that chance reaches it: the null distribution is the best gain the
remaining formulas reach against noise. On the noisy `x0/x1` above it printed
the one true term in every fit, and its predictions were closer to the true
function than the default's (R² 0.998 against 0.981).

Use it for an equation to read or report, or to look for a law. Real targets
tend to carry many modest effects, each adding little, so the step stops
after a few terms (one to five on 10 of 12 real datasets) and costs some
accuracy: held-out score fell on 9 of the 12, by 0.01 to 0.07, and rose a
little on eyedata, where the default fits 31 terms to 84 training rows. It
is a stopping rule, not a guarantee on the terms it keeps. [A short equation](guide/printed-equation.md#a-short-equation-parsimony_alpha)
has the details.

## Every column tested: `input_test=True`

The screen tests each formula as a whole, so a formula that attaches an
unrelated column to a true one, such as `(x0 * x1) / (x0 + x6)` when
`y = x0 * x1`, is a true discovery. `input_test=True` tests each column
inside each formula that reads more than one, by permuting that column's
rows, and drops a certified formula when the test fails to reject the null
that the column is independent of the target and of the formula's other
columns.

Use it when every column in the equation must be shown to matter. It takes
2.5 to 7 times as long as the default (3.7 times on the real datasets), more
on more rows, and `n_jobs` threads share the tests. Held-out score stayed
within 0.005 of the default's on 5 of 12 real datasets and fell on 7, by
0.04 at most. It does not remove riders built only from the target's own
columns, as `parsimony_alpha` does, and a junk column correlated with a real
one is not null in its sense.
[Every column tested](guide/printed-equation.md#every-column-tested-input_test)
has the details.

## The whole equation tested: `input_test="equation"`

For regression, `input_test="equation"` tests each column given the whole
equation rather than inside one formula: the forward step chooses an
equation on the search rows, and each column it reads is tested on the
selection rows by permuting its rows wherever it occurs, with the
coefficients frozen. A certified formula is dropped when the test fails to
reject the null for one of its columns. A column that helps only together
with the other terms is kept, which `input_test=True` can miss.

On the release comparison's data it removed more terms with a column outside
the law than `input_test=True` (at signal-to-noise 1, 0.03 of the printed
terms against 0.08, and 0.69 at the default), took about 2 times the
default's fit time against 4, and kept held-out score within 0.005 of the
default's on 7 of 11 real regression datasets, raising it on 1 and lowering
it on 3, by 0.011 at most. It needs `parsimony="forward"` and selection rows
the search did not see.
[`benchmarks/equation_input_test/`](https://github.com/LD-Shell/beamfeat/tree/main/benchmarks/equation_input_test)
has the tables.

It costs most on small data and takes longest on large data. On 138 PMLB
regression datasets it lowered the held-out R² by more than 0.02 on 20, 16
of them with under 200 training rows, and raised it by more than 0.02 on
12; on 10,000 rows a fit took up to 24 times as long, with no gain in
score. It found every Feynman and Strogatz law the default found
([`benchmarks/equation_default/`](https://github.com/LD-Shell/beamfeat/tree/main/benchmarks/equation_default)).

## Both

`BeamFeatRegressor(parsimony_alpha=0.05, input_test=True)` gives a short
equation whose every column was tested. It is no more accurate than
`parsimony_alpha` alone and takes as long as `input_test`.

## Tall data: `max_search_rows`

The search's time and memory grow with its rows. On a tall table,
`BeamFeatRegressor(max_search_rows=10_000)` runs the search on 10,000 of its
rows, drawn at random, and the screen on every selection row as before, so the
guarantee is unchanged. On 200,000 rows, a search on 10,000 of its 100,000
rows cut the median fit from 110 to 33 seconds. A product carrying 2% of the
signal's variance, `x4*x5`, came out as `x4` and `x5` terms in every fit, as
with the full search, and R² against the signal was 0.002 lower
(`benchmarks/search_rows/`). Memory fell by a sixth only, since the screen and
the final fit still see every row. A term weak enough to need every row to
stand out can be lost.

## A target that switches: `sign` and `sign_shift`

A target that follows one formula on one side of a threshold and another on
the other side is outside what products, quotients and smooth transforms
build. The `sign_shift` operator, off by default, fits `sign(x + a)` with its
threshold `a`, so that a term such as `x2*sign(x0 - 0.7)` can be built:

```python
# The default fitted operators and sign_shift.
BeamFeatRegressor(fitted_ops=("exp_scaled", "pow", "inv_shift", "log_shift", "sign_shift"))
```

On `y = s(x0)*x2 + x1`, where `s` is 2 above a threshold on `x0` and -1
below it, it printed the switch term in all 20 fits and predicted the
target to R² 0.997 to 0.999, against 0.76 to 0.88 for the default and 0.983
to 0.996 for gradient-boosted trees; on the main suite's `threshold_step` it
raised held-out score from 0.841 to 0.999. Where the target does not switch
it changes little, though it lowered the classifier's accuracy on
breast_cancer by 0.022. `sign`, listed in `unary_ops`, builds a switch at
zero only, which `sign_shift` also finds.
[Switches at a threshold](guide/search.md#switches-at-a-threshold) has the
details.

## A law with a weak term: `residual_slots=10`

The search ranks its candidates against the target, so a term much weaker
than the leading one can be left out of the ranking, as `log(x3)` is from
`x0*x1/x2 + 0.5*log(x3)`. `BeamFeatRegressor(residual_slots=10,
parsimony_alpha=0.05)` adds to the ranking the terms that explain what the
leading ones leave, and stops the riders they would otherwise bring. On that
law it printed the exact equation in 33 of 60 fits, the default in none. On
the comparison's 11 real regression datasets its held-out score was within
0.005 of `parsimony_alpha` alone on 10, and 0.012 lower on California
housing.
[A weak term beside a dominant one](guide/search.md#a-weak-term-beside-a-dominant-one)
has the details.

## A law with an angle: `angle_columns`

`sin` and `cos` are off by default. `BeamFeatRegressor(angle_columns=[2])`
names column 2 as an angle, in radians, and the search tries `sin` and `cos`
of it and of no other column, so that a law such as `x0*x1*sin(x2)` can be
built. On 12 laws of the AI Feynman database with an angle, it printed the
exact law in 27 of 60 fits, where the default printed none; with nothing
named, every fit is the default's. Listing `sin` and `cos` in `unary_ops`
applies them to every expression instead, which on real data put them
around columns that are not angles in radians and lowered held-out score.
Convert degrees to radians first: a named column with a value beyond 2π
draws a warning that it is likely in degrees.
[Angles](guide/search.md#angles) has the details.

## Category codes: `categorical_columns`

`BeamFeatRegressor(categorical_columns=["subject", "rater"])` names
columns whose values are category codes. Each also enters the search as one
indicator `[x = c]` per value, beside the column itself, so a law that jumps
between groups can be built; `to_sympy` writes an indicator as
`Piecewise((1, Eq(x, c)), (0, True))`. On the 20 PMLB regression datasets
with a column PMLB types as categorical, naming exactly those columns raised
the held-out R² on 7, left it within 0.005 on 9 and lowered it on 4 (10
splits each): on two sleep-apnea tables of category codes it rose from 0.0
to 0.86 and 0.88, the default printing no term. On 51 classification
datasets accuracy rose on 13 and fell on 12, by at most 0.033. The losses
are on columns PMLB calls categorical that are numeric codes or ratings.
On a target of pure noise, fits printed a term no more often than the
default's. The fit takes about 1.8 times as long in regression and 1.25
times in classification; with nothing named, every fit is the default's.
[`benchmarks/categorical_columns/`](https://github.com/LD-Shell/beamfeat/tree/main/benchmarks/categorical_columns)
has the records.

## What was measured

[`benchmarks/three_settings/`](https://github.com/LD-Shell/beamfeat/tree/main/benchmarks/three_settings)
fits the default, `parsimony_alpha=0.05`, `input_test=True` and both
together on the same data with the same seeds:

| | default | `parsimony_alpha=0.05` | `input_test=True` | both |
| :-- | --: | --: | --: | --: |
| **Noise sweep**, noise as large as the signal | | | | |
| median terms | 9.5 | 1 | 2 | 1 |
| terms reading an unrelated column | 78 of 92 | 0 of 10 | 3 of 21 | 0 of 10 |
| R² against the true function | 0.981 | 0.998 | 0.995 | 0.998 |
| **12 real datasets** | | | | |
| mean held-out score | 0.692 | 0.672 | 0.678 | 0.667 |
| mean terms | 13.6 | 3.5 | 10.4 | 3.3 |
| better / same / worse than the default | — | 1 / 2 / 9 | 0 / 5 / 7 | 1 / 1 / 10 |
| **18 synthetic datasets**: within 0.005 of the default | — | 15 | 17 | 16 |
| **Fit time**, × the default's | 1 | 1.0 | 3.7 | 3.6 |
| **The paper's comparison study**: mean R² (paper 0.803) | 0.804 | 0.783 | 0.802 | 0.784 |

The noise sweep is ten fits of `y = x0/x1` among ten unrelated columns; the
real and synthetic datasets are those of the release comparison, five splits
each. At the paper's own settings all four recover the same formulas, solve
the same Feynman laws and print no formula built only from distractors, as
the paper reports; the benchmark's report has every table.

Whatever the setting, a single fit shows one equation from one random split
of the rows. [`stability_report`](guide/reading-a-fit.md#one-equation-or-one-of-many)
refits on many splits and shows whether that equation is the only good one or
one of many; run it before reading much into which formula was picked.

## Other options that change the equation

Two more options trade length against the guarantee:

- `parsimony=None` prints every certified formula, so the guarantee covers
  the printed equation itself; on wide data that is dozens of terms.
- `parsimony_holdout` re-tests the printed terms on rows held back for it,
  so the equation is short and the guarantee covers it; it costs those rows.

[The printed equation](guide/printed-equation.md) describes both.

## When beamfeat is the wrong tool

If a tree model beats beamfeat by a wide margin, your signal is likely
piecewise, not algebraic. A single switch is within reach of `sign_shift`
(above); for anything more piecewise, use the tree. `fitted_ops` covers one constant
per operator, fitted one operator at a time; if your law needs several
constants fitted jointly (`exp(-a·x)·cos(b·x + c)`), constants inside sums
or products (`a·x0 + b·x1` under a logarithm), or deeper nesting than the
beam reaches, use a symbolic regressor such as PySR. The
[guarantees page](guarantees.md) states every boundary with the measurement
behind it.
