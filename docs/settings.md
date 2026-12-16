---
description: "Choose a regression preset and learn when to use forward stopping rules, column tests and advanced search settings."
---

# Choosing a setting

## Regression presets

Start with `BeamFeatRegressor()` for prediction. If you need a shorter
equation, compare the presets on the same training folds. Score the
chosen setting once on separate test rows.

| Preset | Beam width | Forward cost per node | Beam cost per node |
| :-- | --: | --: | --: |
| `"default"` | 50 | 0 | 0 |
| `"compact"` | 25 | 0 | 0 |
| `"minimal"` | 50 | 0.0003 | 0.005 |

`compact` considers fewer candidates at each depth. Unless you set
`max_features`, it also lowers the cap on candidates ranked by score
before screening from 50 to 25. Additional residual slots still apply.
`minimal` charges for expression size during search and for
the extra equation nodes in a forward step. Both are experimental.
Neither reserves extra rows, runs a tuning loop or imposes a term limit.

On 576 held-out synthetic splits, `minimal` reduced median size from
82 to 34 nodes, with a mean R² loss of 0.0036. On 40 splits of eight
real datasets it reduced median size from 76 to 35 nodes, with a mean
loss of 0.033. On one topography split, R² fell by 1.94. Omitting
that split reverses the sign of the mean change.
`compact` used less CPU time, but produced larger equations than the
default on 11 of the 40 real splits. See `benchmarks/presets/` for
the individual comparisons.

```python
from beamfeat import BeamFeatRegressor

model = BeamFeatRegressor(preset="minimal", beam_width=100)
model.fit(X_train, y_train)
print(model.beam_width_, model.node_penalty_, model.beam_penalty_)
print(model.equation())
```

The first line of output is `100 0.0003 0.005`. The constructor stores
`"auto"` for each of these three parameters you leave unspecified.
The attributes ending in `_` show the values used by the last fit.
An explicit number, including a zero penalty, takes precedence. This
also works with `set_params` and scikit-learn grid searches. Set an
override back to `"auto"` to follow the preset again. Specifying the
width on `compact` replaces its only change.

The forward penalty needs `parsimony="forward"` and a selector.
Set `node_penalty=0` to use just the beam cost with `minimal`.
All three presets use the same screening procedure. Different search
results can change which hypotheses it tests. The [FDR guarantee](guarantees.md)
applies to the screened set under its assumptions. Check `fdr_scope_`
before interpreting the terms in a shorter equation.

To shorten the display of a fitted equation without changing predictions,
try `model.sympy_equation(simplify=True)` with the `display` extra.

## Stopping rules and column tests

These options work with the default search or a regression preset.

| you want | write | the printed equation | the cost |
| :-- | :-- | :-- | :-- |
| the best prediction | `BeamFeatRegressor()` | the formulas that predict best; on a noisy target, some extra terms | none |
| a short equation | `BeamFeatRegressor(parsimony_alpha=0.05)` | usually one to three terms | some accuracy where the target is not one compact formula |
| every column tested | `BeamFeatRegressor(input_test=True)` | no formula with a column whose null the test fails to reject | 2 to 7 times the fit time, and some accuracy on real data |
| every column tested in the whole equation | `BeamFeatRegressor(input_test="equation")` | as above, each column tested given the whole equation; regression only | about 2 times the fit time, and a little accuracy on some real data |

The stopping rules and column tests also work on `BeamFeatClassifier`
and `BeamFeatTransformer`, except for `input_test="equation"`.
Only `BeamFeatRegressor` takes `preset`.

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
at least 0.001 to R² (`parsimony_tol`). That is the right rule for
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
  effects; held-out score fell on 9 of 12 real datasets.
- It is a stopping rule, not a guarantee on the terms it keeps.
  [A short equation](guide/printed-equation.md#a-short-equation-parsimony_alpha)
  has the details.

## Every column tested: `input_test=True`

The screen tests each formula as a whole, so `(x0 * x1) / (x0 + x6)` is a
true discovery when `y = x0 * x1`, however unrelated `x6` is.
`input_test=True` tests each column inside each formula and drops a formula
when the test fails to reject the null for one of its columns.

- **Use it** when every column in the equation must be shown to matter.
- **Cost:** 2.5 to 7 times the fit time, more on more rows (`n_jobs` threads
  share the tests); held-out score fell on 7 of 12 real datasets, by 0.04 at
  most.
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
- **Cost:** about twice the fit time; on small data it can lower the score.
  On 138 PMLB regression datasets it lowered held-out R² by more than 0.02
  on 20, mostly ones with under 200 training rows, and on 10,000 rows a fit
  took up to 24 times as long.
- [`benchmarks/equation_input_test/`](https://github.com/LD-Shell/beamfeat/tree/main/benchmarks/equation_input_test)
  and [`benchmarks/equation_default/`](https://github.com/LD-Shell/beamfeat/tree/main/benchmarks/equation_default)
  have the tables.

## Both

`BeamFeatRegressor(parsimony_alpha=0.05, input_test=True)` gives a short
equation whose every column was tested. It is no more accurate than
`parsimony_alpha` alone and takes as long as `input_test`.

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
angle it printed the exact law in 27 of 60 fits, the default in none. A
named column with values beyond 2π draws a warning that it is likely in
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
indicator `[x = c]` per value, so a law that jumps between groups can be
built.

- **Use it** for columns whose numbers are labels: a subject, a site, a
  rater. Leave ratings and counts as numbers.
- **Gain:** on two sleep-apnea tables of PMLB, held-out R² rose from 0.0 to
  0.86 and 0.88; over 20 PMLB regression datasets it rose on 7 and fell on 4.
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
