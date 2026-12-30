---
description: "Choose regression size costs, forward stopping rules, column tests and advanced search settings."
---

# Choosing a setting

The [Comparing settings](notebooks/05_choosing_a_setting.ipynb) tutorial
runs the main settings on one problem with a known answer, in a notebook.
This page measures them on real data, with the options the tutorial leaves
out.

## Shorter equations with size costs

Start with `BeamFeatRegressor()` for prediction. To shorten the display
of an existing fit without changing predictions, use
`model.sympy_equation(simplify=True)` with the `display` extra.

When fewer fitted terms matter without reserving extra rows for another
split, set `node_penalty` (R² cost per equation node in forward selection)
and `beam_penalty` (score cost per expression node during beam admission).
Both default to `0.0`. Compare them against the default on training folds
and score the chosen setting once on a separate test set.

| Setting | `node_penalty` | `beam_penalty` | Measured size reduction | Measured mean ΔR² |
| :-- | --: | --: | :-- | :-- |
| Default | 0 | 0 | — | — |
| Light (`benchmarks/complexity_ablation/`) | 0.0001 | 0.002 | 69 → 46.5 median nodes (−32.1% total, 6 laws) | −0.00081 (6 laws) |
| Stronger (`benchmarks/presets/`) | 0.0003 | 0.005 | 82 → 34 nodes (8 laws), 76 → 35 (8 real) | −0.0036 (laws), −0.033 (real) |

```python
from beamfeat import BeamFeatRegressor

model = BeamFeatRegressor(node_penalty=0.0001, beam_penalty=0.002)
model.fit(X_train, y_train)
print(model.equation_nodes_, model.equation())
```

On the eight real datasets in `benchmarks/presets/`, one topography split
lost 1.94 R² under the stronger costs; omitting that split reverses the
sign of the mean real change, while median paired ΔR² was −0.0039.

`node_penalty > 0` requires a selector and `parsimony="forward"`.
`beam_penalty` changes which candidates reach the screen; `node_penalty`
changes forward ranking and stopping afterward. The
[FDR guarantee](guarantees.md) still applies to the screened set under its
assumptions. Check `fdr_scope_` before interpreting a shorter equation.

## Stopping rules and column tests

These options work with the default search or with size costs.

| you want | write | the printed equation | the cost |
| :-- | :-- | :-- | :-- |
| the best prediction | `BeamFeatRegressor()` | the formulas that predict best, or a compact law [printed exactly](#exact-formulas-exact_form) where it finds one; on a noisy target, some extra terms | none |
| a short equation | `BeamFeatRegressor(parsimony_alpha=0.05)` | usually one to three terms | some accuracy where the target is not one compact formula |
| every column tested | `BeamFeatRegressor(input_test=True)` | no formula with a column whose null the test fails to reject, unless that would leave none | a median of 5 times the fit time, and some accuracy on real data |
| every column tested in the whole equation | `BeamFeatRegressor(input_test="equation")` | as above, each column tested given the whole equation; regression only | about 1.9 times the fit time, 6 to 8 times on tables of thousands of rows, and a little accuracy on some real data |

The stopping rules and column tests also work on `BeamFeatClassifier`
and `BeamFeatTransformer`, except for `input_test="equation"`.
Only `BeamFeatRegressor` takes `node_penalty`, `beam_penalty`,
`exact_form` and `extrapolation`.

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
y = 1.052*(x0 * x1) - 0.4088*((x0 * x1) / (x0 + x6)) - 0.1452*((x3 / x0) - x1) + 0.1295*((x5 / x0) - x1) + 0.04642   [4 of 51 certified terms; parsimony=None prints every term it certifies; parsimony_alpha=0.05 prints 1, selection-row R^2 0.935 against 0.939]
y = (x0 * x1)   [1 of 51 certified terms; parsimony=None prints every term it certifies]
y = 1.013*(x0 * x1) - 0.1608   [1 of 50 certified terms; parsimony=None prints all 8; input_test dropped 42]
```

The same equations, typeset from `latex(note=False)`:

$$
y = 1.052 x_{0} x_{1} - 0.4088 \frac{x_{0} x_{1}}{x_{0} + x_{6}} - 0.1452 \left(- x_{1} + \frac{x_{3}}{x_{0}}\right) + 0.1295 \left(- x_{1} + \frac{x_{5}}{x_{0}}\right) + 0.04642
$$

$$
y = x_{0} x_{1}
$$

$$
y = 1.013 x_{0} x_{1} - 0.1608
$$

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
at least 0.001 to R² (`parsimony_tol`), and prints a whole equation from its
fixed lists instead when that one is better
([Exact formulas](#exact-formulas-exact_form)). That is the right rule for
prediction, and on a target with little noise the equation is short anyway.
On a noisy target, though, the next formula can clear 0.001 by fitting noise,
so the equation grows extra terms: on `y = x0/x1` among ten unrelated
columns, with noise as large as the signal, the default printed a median of
9.5 terms.

Keep it when prediction comes first, and read its equation with
[`equations()`](guide/reading-a-fit.md#the-equation-at-every-size), which
shows how much each term adds. When `parsimony_alpha=0.05` would print fewer
terms, `equation()` ends with a note saying so.

## A short equation: `parsimony_alpha=0.05`

The forward step also stops at the first term whose gain fails to reject the
null that chance reaches it. On the noisy `x0/x1` above it printed the one
true term in every fit.

- **Use it** for an equation to read or report, or to look for a law.
- **Cost:** some accuracy on real data, whose targets carry many small
  effects; held-out score fell by more than 0.005 on 9 of 12 real datasets.
- It is a stopping rule, not a guarantee on the terms it keeps.
  [A short equation](guide/printed-equation.md#a-short-equation-parsimony_alpha)
  has the details.

## Every column tested: `input_test=True`

The screen tests each formula as a whole, so `(x0 * x1) / (x0 + x6)` is a
true discovery when `y = x0 * x1`, however unrelated `x6` is.
`input_test=True` tests each column inside each formula and drops a formula
when the test fails to reject the null for one of its columns.

- **Use it** when every column in the equation should have evidence of its own.
  Formulas of one column are left to the screen, which tests them already.
- **Cost:** a median of 5 times the fit time over 30 datasets, and at most 23
  times, on 3,500 rows of 81 columns (`n_jobs` threads share the tests);
  held-out score fell by more than 0.005 on 7 of 12 real datasets, by up to
  0.044. The [exact formulas](#exact-formulas-exact_form) are off with it.
- When no formula would be left, the filter is not applied and the fit warns:
  [When it is not applied](guarantees.md#columns-inside-a-term-input_test).
- A junk column correlated with a real one is not null in its sense, and it
  does not remove riders built only from the target's own columns.
  [Every column tested](guide/printed-equation.md#every-column-tested-input_test)
  has the details.

## The whole equation tested: `input_test="equation"`

For regression, `input_test="equation"` tests each column given the whole
equation the forward step chooses, rather than inside one formula, so a
column that helps only together with the other terms is kept. It needs
`parsimony="forward"` and selection rows the search did not see.

- **Use it** as `input_test=True` above, on regression data with more than
  a few hundred rows.
- **Cost:** about 1.9 times the fit time, 6.3 times on a table of 3,500
  training rows and 8.3 times on one of 14,448; on small data it can lower the
  score. On 138 PMLB regression datasets it lowered held-out R² by more than
  0.02 on 20, mostly ones with under 200 training rows.
- [`benchmarks/equation_input_test/`](https://github.com/LD-Shell/beamfeat/tree/main/benchmarks/equation_input_test)
  and [`benchmarks/equation_default/`](https://github.com/LD-Shell/beamfeat/tree/main/benchmarks/equation_default)
  have the tables.

## Both

`BeamFeatRegressor(parsimony_alpha=0.05, input_test=True)` gives a short
equation whose every column was tested. It is no more accurate than
`parsimony_alpha` alone and takes as long as `input_test`.

## Exact formulas: `exact_form`

For a compact law of a few inputs, `BeamFeatRegressor()` aims to print the law
itself. `exact_form="auto"`, the default, adds two steps to the fit:

- **Whole equations** are also fitted, from short fixed lists of terms. This
  finds laws whose terms matter only together, which the search, scoring one
  formula at a time, can pass over, and fractions such as
  `(x0 + x1)/(1 + x0*x1)`.
- **The constants are rounded.** Each coefficient, and the intercept, takes
  the simplest value the data do not rule out, when the data fix every
  coefficient to within a tenth.

```python
import numpy as np
from beamfeat import BeamFeatRegressor

rng = np.random.default_rng(0)
X = rng.uniform(1, 3, size=(600, 5))
y = 3*X[:, 0] - X[:, 0]**2 - 2*X[:, 0]*X[:, 1] + 0.1*rng.standard_normal(600)
for exact_form in (False, "auto"):
    print(BeamFeatRegressor(exact_form=exact_form, random_state=0).fit(X, y).equation())
```

```text
y = - 1.404*(x1 * (x0)^1.316) - 0.9379*((x1 / x0) + x0) + 3.689   [2 of 50 certified terms; parsimony=None prints all 50]
y = - 2*(x0 * x1) - (x0)^2 + 3*x0   [3 of 53 certified terms]
```

The forms it tries, in equations of at most seven terms:

| form | relevant inputs, at most | example |
| :-- | --: | :-- |
| inputs, squares and products of two | 7 | `3*x - x**2 - 2*x*y` |
| cubes and products of three as well | 3 | `x**3 - 2*x*y**2 + y` |
| fractions over one sum or difference | 4 | `(x + y)/(1 + x*y)` |
| the root of a sum of squares, or one over it | 4 | `sqrt(x**2 + y**2)` |
| sines and cosines of an input, or of the sum or difference of two, alone or times inputs | 3, or 4 with `angle_columns` | `x*sin(a) + y` |
| any of these times powers of other inputs | | `m*v**2*(1 - cos(a))` |

- **Not in the lists:** exponentials, logarithms, and a sine or cosine of a
  multiple, such as `sin(2*x)`. Only the search builds those, with
  [`fitted_ops`](guide/search.md#constants-inside-expressions) and
  [fitted frequencies](guide/search.md#fitted-frequencies).
- **Which inputs count.** Only the relevant ones, so a wide table can still
  hold a small law. Among more than 12 columns, the 12 that follow the target
  most closely one at a time are taken first; a quick smooth fit then picks
  those the target depends on given the others, and of more than three or
  four the most useful are also tried on their own. An input that matters only
  together with others can be missed at the first step. With fewer than 50
  selection rows the search's formulas are kept and only their constants are
  rounded.
- **Gain:** on 246 published laws that played no part in choosing the lists,
  1,000 rows each, exact formulas rose from 8.8% to 18.1% without noise and
  from 0.3% to 6.4% at 10% noise. On the 130 ground-truth problems of SRBench
  2021, with which the lists were chosen, they rose from 43.3% to 60.5% and
  from 20.3% to 49.9%, over ten seeds with a search of `max_depth=3` and fitted
  sines and cosines. On 43 PMLB tables with at most seven inputs, mean held-out
  R² over 20 splits rose by more than 0.005 on 14 and fell by as much on none;
  on 78 tables with more inputs it rose on 42 and fell on none. At least 50 of
  those 56 are simulated data, 47 of them one series of Friedman simulations.
- **Cost:** a median of 1.4 times the fit time on the 246 laws, most of few
  inputs: about 0.1 seconds on several hundred rows. On 78 PMLB tables of
  eight inputs or more it was a median of 1.2 times, about 0.2 seconds on
  up to 1,000 rows, and at most 2.3 times above 5,000 rows. The
  test of a whole equation's terms is approximate where the screen's is exact:
  [Whole equations](guarantees.md#whole-equations-exact_form).
- **Turn it off** with `exact_form=False` to print the fitted ridge
  coefficients without rounding, to use the search's formulas only, or to keep
  the finite-sample guarantee for the whole screened set.
- **With columns that may be irrelevant,** add `input_test="equation"`,
  which then tests the columns of both equations. On the SRBench laws with
  three junk columns added and 10% noise, 0.8% of the equations read a junk
  column, against 33.8% with neither option, and 46.2% were exact, against
  10.8%. On small tables the input test can cost accuracy: on the 43 above,
  held-out R² fell by more than 0.005 on 7 and rose on 21 against
  `exact_form=False`, and fell on 9 and rose on 7 against the default. One of
  the falls was 17.6, from a single test row outside the training range.
- **To look for a short law in very noisy data,** use
  `BeamFeatRegressor(input_test="equation", parsimony_alpha=0.05)`. On the
  same laws at 100% noise, 4.1% of the equations read a junk column, against
  95.4% with neither option and `exact_form=False`, and 3.8% were exact,
  against none. It is a setting for finding a law, not for prediction: on the
  43 tables held-out R² fell by more than 0.005 on 14, once by 0.80, and rose
  on 19, against `exact_form=False`.
- `whole_equation_used_` says whether the whole equation was the one kept:
  every one of its terms must have its null rejected, and it must be the
  better equation by BIC. `constants_rounded_` says whether a constant was
  given a simpler value.
- `"auto"` leaves both steps out where another setting has no place for them:
  a selector other than the permutation test, `selection_holdout=None`,
  `parsimony=None`, `parsimony_holdout` or `input_test=True`. It also does so
  when the search is asked for less than the default's operators or a
  `max_depth` below 2, since the lists have their own. `exact_form=True` raises
  in the first case and runs in the second.
- [`benchmarks/exact_form/`](https://github.com/LD-Shell/beamfeat/tree/main/benchmarks/exact_form)
  has the tables.

## Tall data: `max_search_rows`

`BeamFeatRegressor(max_search_rows=10_000)` runs the search on 10,000 rows
drawn at random, and the screen on every selection row as before, so the
guarantee is unchanged.

- **Use it** on tables of many thousands of rows, where the search's time
  and memory grow with its rows.
- **Gain:** on 200,000 rows the median fit fell from 110 to 33 seconds, and
  R² against the signal was 0.002 lower; memory fell by a sixth only.
- **Cost:** a term weak enough to need every row to stand out can be lost
  (`benchmarks/search_rows/`).

## A target that switches: `sign` and `sign_shift`

The `sign_shift` operator, off by default, fits `sign(x + a)` with its
threshold `a`, so a target that follows one formula on each side of a
threshold, such as `x2*sign(x0 - 0.7)`, can be built:

```python
# The default fitted operators and sign_shift.
BeamFeatRegressor(fitted_ops=("exp_scaled", "pow", "inv_shift", "log_shift", "sign_shift"))
```

On such a target it predicted to R² 0.997 to 0.999, against 0.76 to 0.88 for
the default. Elsewhere it changes little, though it lowered the
classifier's accuracy on breast_cancer by 0.022. `sign`, in `unary_ops`, builds a
switch at zero only.
[Switches at a threshold](guide/search.md#switches-at-a-threshold) has the
details.

## A law with a weak term: `residual_slots=10`

The search ranks candidates against the target, so a term much weaker than
the leading one can be left out, as `log(x3)` is from
`x0*x1/x2 + 0.5*log(x3)`. `BeamFeatRegressor(residual_slots=10,
parsimony_alpha=0.05)` also ranks the terms that explain what the leading
ones leave: on that law it printed the exact equation in 33 of 60 fits, the
default in none. On 10 of 11 real datasets its held-out score was within
0.005 of `parsimony_alpha` alone.
[A weak term beside a dominant one](guide/search.md#a-weak-term-beside-a-dominant-one)
has the details.

## A law with an angle: `angle_columns`

`BeamFeatRegressor(angle_columns=[2])` names column 2 as an angle, in
radians, and the search tries `sin` and `cos` of it and of no other column,
so a law such as `x0*x1*sin(x2)` can be built. On 12 AI Feynman laws with an
angle the search printed the exact law in 27 of 60 fits with it, and in none
without. [Whole equations](#exact-formulas-exact_form) try sines and cosines
of up to three inputs unasked, and find those laws too (29 of 60, and 30 with
the angles named), so name an angle when the law has more inputs than that.
They then take sines and cosines of the named columns only. A named
column with values beyond 2π draws a warning that it is likely in
degrees. [Angles](guide/search.md#angles) has the details.

## An unknown frequency

Add `"sin_scaled"` and `"cos_scaled"` to the default `fitted_ops` to try
`sin(a·x)` and `cos(a·x)`, including on products. On 20 Friedman #1
splits, median test R² rose from 0.796 to 0.911 and median equation
length rose from 11 to 15 terms. Use this option when a periodic term
is plausible. [Fitted frequencies](guide/search.md#fitted-frequencies)
gives an example and the grid limits.
[Study and records](https://github.com/LD-Shell/beamfeat/tree/main/benchmarks/fitted_frequency)

## Category codes: `categorical_columns`

`BeamFeatRegressor(categorical_columns=["subject", "rater"])` names columns
whose values are category codes. Each also enters the search as one
indicator `[x = c]` per value, for 3 to 100 values on the rows the search
sees, so a law that jumps between groups can be
built.

- **Use it** for columns whose numbers are labels: a subject, a site, a
  rater. Leave ratings and counts as numbers.
- **Gain:** on two sleep-apnea tables of PMLB, held-out R² rose from 0.0 to
  0.86 and 0.88, on new rows of the same subjects; over 20 PMLB regression
  datasets it rose by more than 0.005 on 7 and fell by as much on 4.
- **Cost:** about 1.8 times the fit time in regression, 1.25 in
  classification.
- [`benchmarks/categorical_columns/`](https://github.com/LD-Shell/beamfeat/tree/main/benchmarks/categorical_columns)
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
| R² against the true function | 0.981 | 1.000 | 0.995 | 0.998 |
| **12 real datasets** | | | | |
| mean held-out score | 0.692 | 0.673 | 0.678 | 0.667 |
| mean terms | 13.5 | 3.6 | 10.4 | 3.3 |
| better / same / worse than the default | — | 1 / 2 / 9 | 0 / 5 / 7 | 1 / 1 / 10 |
| **18 synthetic datasets**: within 0.005 of the default | — | 17 | 16 | 16 |
| **Fit time** on the real ones, × the default's | 1 | 0.9 | 3.5 | 3.7 |
| **The paper's comparison study**: mean R² (paper 0.803) | 0.813 | 0.796 | 0.802 | 0.784 |

The noise sweep is ten fits of `y = x0/x1` among ten unrelated columns; the
real and synthetic datasets are those of the release comparison, five splits
each. At the paper's own settings all four recover the generating columns on 10 of
10 problems and print no formula built only from distractors, as the paper
reports. The default and
`parsimony_alpha` solve all 12 Feynman laws; with `input_test` it is 10, the
paper's number. The benchmark's report has every table.

Whatever the setting, a single fit shows one equation from one random split
of the rows. [`stability_report`](guide/reading-a-fit.md#one-equation-or-one-of-many)
refits on many splits and shows whether that equation is the only good one or
one of many; run it before reading much into which formula was picked.

## Other options that change the equation

Two more options trade length against the guarantee:

- `parsimony=None` prints every certified formula, so the guarantee covers
  the printed equation itself; on wide data that is dozens of terms.
- `parsimony_holdout` re-tests the printed terms on rows held back for it,
  so the equation is short and the guarantee covers it; it costs those rows,
  and the screened set is printed when the re-test rejects no null.

With `input_test` as well, some certified terms can be left out of either:
`fdr_scope_` says which set the guarantee covers.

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
