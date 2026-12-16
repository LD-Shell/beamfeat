---
description: "What beamfeat expects of a table, and how a fitted model handles constant columns, missing values, undefined rows and new rows beyond the training range."
---

# Data and prediction

What beamfeat expects of a table, and how a fitted model behaves on new rows.
The examples start from:

```python
import numpy as np
from beamfeat import BeamFeatRegressor

rng = np.random.default_rng(0)
X = rng.uniform(1, 6, (400, 4))
y = X[:, 0] * X[:, 1] + rng.normal(0, 0.05, 400)
model = BeamFeatRegressor(max_depth=2, beam_width=25, random_state=0).fit(X, y)
```

## Input names and refitting

`get_feature_names_out()` returns the selected formulas. For an array,
`model.get_feature_names_out(["mass", "speed"])` labels the two inputs
by position. For a DataFrame with string column names, the names and
their order must match the fitted columns.

If fitting raises an exception, the estimator restores its previous
fitted attributes. A failed first fit leaves it unfitted.

## Columns that carry no data

A column with no variation cannot be selected: it standardises to zeros, so
its association with the target is zero wherever it appears. That costs
nothing, but it looks the same as a column that does not matter, so it is
reported. Real tables have such columns more often than one would think: in
the UJIIndoorLoc Wi-Fi fingerprints, dozens of access points never register.

```python
stuck = np.full((400, 1), 9.81)               # a sensor stuck at one reading
BeamFeatRegressor(random_state=0).fit(np.hstack([X, stuck]), y)
```

```text
UserWarning: beamfeat: 1 of 5 columns are constant (x4) and cannot be selected.
They are ignored and cost nothing, but check whether they are meant to carry
data.
```

The search, permutation screen and forward step assess variation relative
to magnitude. A target ranging from 0 to 1e-13 still varies. A sensor
that always reads 9.81 is constant. Use `is_constant` to apply the same
test before fitting.

A constant with a genuine unit is a different matter: gravity is m/s² whether
or not it varies, and expressions built from it are unit-checked, so label it.
Its absence from a recovered formula is not a miss — a multiplicative constant
is absorbed into the fitted coefficient rather than returned as a symbol.

## Real data with missing values or categoricals

beamfeat never imputes or encodes silently — compose explicitly:

```python
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer

pipe = make_pipeline(SimpleImputer(strategy="median"),
                     BeamFeatRegressor(random_state=0))
```

A column whose numbers are labels, such as a subject, a site or a rater's
choice, means nothing as a quantity, and no smooth formula of it can say
"high in group 3 only". Name it in `categorical_columns` and the search
also gets one indicator `[x = c]` per value it takes, 1 in that group and
0 elsewhere, beside the column itself:

```python
model = BeamFeatRegressor(categorical_columns=["subject", "rater"])
```

The equation then reads, for instance, `[rater = 3] * [subject = 7]`. A
text column needs codes first (scikit-learn's `OrdinalEncoder`). Ratings
and counts are better left as numbers.
[Category codes](../settings.md#category-codes-categorical_columns) has
the measurements.

## Rows in time order

beamfeat's tests, in the fit and in `screen_equation`, assume the rows are
independent of one another. The permutation test, for one, compares each
candidate's correlation with the target against its correlation with
shuffled copies of the target, a fair comparison only when the order of the
rows carries no information. Rows recorded one after another, such as a
plant's sensor log, rarely qualify: neighbouring rows move together, and two
unrelated series that both drift slowly often correlate strongly by chance.
The tests then reject true nulls more often than their level allows, so the
FDR guarantee does not apply to such a record
([assumptions](../guarantees.md)). For the same reason a random split, and
`stability_report`, score the model on rows next to ones it was fitted on,
which flatters it.

On such data, sort the rows by time, hold out the latest ones and score the
model on them:

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, shuffle=False
)
```

Read the formulas as candidates, to keep only if they still predict the
held-out rows. [Build your script](../build-your-script.md) writes this when
**Rows in time order** is ticked, and sorts the rows by a time column if one
is named.

## Rows outside a formula's domain

A fitted formula can be undefined on new data that the training data never
reached: `log(x0)` at a negative `x0`, or `1/(x0)` at zero. Such a row is NaN
in that formula's column of `transform`, and `predict` returns NaN for it; every
other row gets exactly the value it would get on its own, whatever else is in
the batch. A `UserWarning` names the formula and counts the rows. The
classifier's `predict` cannot return NaN as a label, so it assigns those rows
the most frequent training class, while `predict_proba` and
`decision_function` return NaN for them, which is how to find them. The
regressor's `score` raises rather than scoring the remaining rows.

Fitted constants do not change this. `(x0)^1.5` is NaN for a negative
`x0`, as `sqrt(x0)` is. A fitted pole keeps a
[margin](search.md#constants-inside-expressions) from the training rows, but a row
far enough outside them can still reach it: `(x1)^(-0.5)`, fitted where
`x1` lies between 1 and 3, is infinite at `x1 = 0`, as `1/(x1)` would be.

An expression can be finite even when standardizing its value or
multiplying by a regression coefficient overflows. For example,
`exp(709)` fits in a float64, but dividing it by a training standard
deviation of 0.01 does not. On those rows the regressor retries the
linear calculation using exact fractions of the stored numbers and
rounds the final result once. If the result still exceeds the float64
range, it warns and returns NaN on those rows. This retry cannot recover
a feature that already overflowed during expression evaluation.

## Checking the domain of a regression equation

Call `model.domain_report()` to list the conditions on a fitted
equation, including operations inside larger terms. Pass the original
training inputs to measure the gaps to their boundaries. The report
uses the stored constants and leaves the fit and predictions unchanged.
The estimator does not save a copy of the inputs for this check.

Suppose a future value of the divisor in a ratio could be zero.
Install `beamfeat[display]` to check a continuous range with `bounds`.
Listing conditions and measuring gaps need only the base installation.

```python
X_train = np.random.default_rng(19).uniform(1, 4, (250, 2))
ratio = BeamFeatRegressor(max_depth=1, random_state=2).fit(
    X_train, X_train[:, 0] / X_train[:, 1]
)
report = ratio.domain_report(X_train, bounds={"x1": (0, 6)})
print(report)
print(report.restrictions[0].n_violations)  # 0 training rows
print(report.status)                       # violation at x1 = 0
```

The smallest observed `x1` is 1.021. All 250 ratios are defined.
The proposed interval includes zero. Restricting it to [1, 6]
gives `clear`. The two numbers in each pair are **inclusive**.
Use the fitted column names for a DataFrame or `x0`, `x1`, … for an array.

| `report.status` | What the check established |
| :-- | :-- |
| `None` | No bounds supplied. |
| `"clear"` | The conditions checked hold throughout the box. |
| `"possible"` | Some inputs lack bounds or the interval check could not settle a condition. |
| `"violation"` | At least one condition fails somewhere in the box. |

Choose bounds from the intended use. The box includes **every**
combination of values in the intervals. For `1/(x0-x1)`, overlapping
intervals admit `x0 = x1` even if the two measurements always differ
in practice. A clear check still allows very large values, numerical
overflow and poor predictions.

### How close is a pole?

For a divisor `cos(0.72*x1)`, the nearest zeros to [−2, 2] are at
approximately ±2.18166. Extending both ends to ±2.2 includes both
zeros, even though the cosine has the same sign at the two ends.
Multiplying by the cosine introduces no such restriction.

Each entry in `report.restrictions` gives the boundary values in
`boundaries`, the gap from the observed range in `distance` and the
same gap divided by the operand's population standard deviation in
`distance_sd`. For a uniform input on [−2, 2] the gap is 0.18166,
about 0.157 standard deviations. For `x0-x1` the report uses the
observed differences. The standardized gap is unavailable for a
constant operand. It does not estimate a probability of failure.

A zero gap can mean that a boundary falls between observations.
`n_violations` counts reference rows that break the condition in
floating-point evaluation. If an inner calculation fails on any
row, measurements that depend on that calculation are unavailable.

The conditions follow the operations used by `predict`. For example,
search fits a power on positive bases. At prediction time a positive
fractional power allows zero, a negative power excludes zero and an
integer power allows negative bases. A fitted exponent of one third
uses NumPy's real power operation, which returns NaN for a negative
base.

### How large can a defined expression become?

A positive denominator can make an exponential very large without
ever reaching zero. For example, if `x0` ranges from 0.5 to 1.5 and
`x1` from 0.014 to 1.5, the argument of `exp(0.5*x0/x1)` can reach
53.57. With the opposite sign the exponential stays below one.

Pass the reference rows and a continuous operating range to the
regressor. The earlier ratio example also works with the following
smaller positive lower limit.

```python
box = {"x0": (1, 4), "x1": (0.05, 6)}
growth = ratio.domain_report(X_train, bounds=box).growth
print(growth.prediction_bounds)
for term in growth.terms:
    print(term.feature, term.patterns, term.excursion_sd)
    for arg in term.exponents:
        print(arg.training_max, arg.reference_box, arg.bounds)
        print(arg.upper_by_input, arg.largest_extension)
for slope in growth.sensitivities:
    print(slope.variable, slope.observed_sd, slope.boundary_sd)
```

- `training_max` is the largest signed argument of that exponential
  on actual fitting rows. The estimator keeps one number per exponential.
  `observed_max` refers to the rows supplied to the report.
- `reference_box` encloses the independent combinations of the reference
  ranges. `bounds` encloses the proposed operating box. `increase`
  subtracts the training maximum from the proposed upper limit. When
  supplied together, the boxes also allow changing one input range at
  a time. `largest_extension` identifies a unique largest increase
  in the upper enclosure where available. Several inputs can act jointly.
- Each term's ranges include its fitted weight, center and scale.
  `excursion_sd` measures the largest extension past the observed
  contribution range in training response standard deviations.
  `prediction_bounds` sums the enclosures with the intercept.
  These are bounds on the raw equation. Dependencies and cancellation
  can make the enclosure much wider than the attained range.
- The local sensitivities differentiate the original expression trees.
  The full equation adds the signed derivatives before taking absolute
  values. The SD figures multiply each absolute slope by the reference
  input SD and divide by the training response SD. A zero or missing
  scale leaves that figure unavailable.

The report checks reference observations and samples the corners of
each box through five active inputs. With more inputs it samples one
axis at a time at the midpoint of the other ranges. The reported
derivative maxima cover these finite samples only. They can miss
interior peaks. Counts give the number of usable slopes. Derivatives
at unsupported operators or kinks may be unavailable.

The interval check bisects unresolved pieces, up to 31 splits per
check. An enclosure that merely contains zero is insufficient evidence
of a pole. Missing bounds, unsupported operations and numerical limits
can leave a range unavailable. In particular, the interval evaluator
can still report an exponent's argument when the resulting exponential
is too large to enclose. Never treat `None` as a finite guarantee.

## Choosing how to handle extrapolation

The default `extrapolation="warn"` keeps every finite value, however
large. It checks the [range of each fitted feature](#new-rows-beyond-the-training-data).
It issues one `ExtrapolationWarning` per affected batch, counting a
row once even if several features cross their thresholds. Undefined
expressions cause a separate warning and give NaN on the affected rows.
To locate the rows, inspect `extrapolation_report(X)`. Each array
follows the input order.

```python
from beamfeat import ExtrapolationPolicy

future = np.array([[2.0, 1.5], [2.0, 0.02]])
ratio.set_params(extrapolation=ExtrapolationPolicy("mask", input_bounds=box))
audit = ratio.extrapolation_report(future)
print(audit.raw, audit.outside_input, audit.flagged)
print(ratio.predict(future))  # the second entry is NaN
ratio.set_params(extrapolation="warn")
```

| Setting | Result |
| :-- | :-- |
| `"warn"` | Warn for an extrapolating feature and retain large finite values |
| `"raise"` | Raise `ValueError` if any row is flagged |
| `"mask"` | Return NaN on the flagged rows |
| `ExtrapolationPolicy("clip", output_bounds=(0, 1))` | Restrict finite predictions to a known physical interval |

With no explicit limits the trigger is the existing feature warning.
For warn, raise or mask, supplying limits replaces that trigger. A row
is flagged if it exceeds **any** supplied limit. The report still shows
`feature_warning` independently. Input and output endpoints are inclusive.
For example, `ExtrapolationPolicy("raise", max_exponent_shift=5)`
rejects a batch if any signed argument exceeds its own training maximum
by more than five. That corresponds to a factor of about 148 in that
exponential alone. Such growth can be correct. Choose a limit from
the application. Older saved fits require refitting for this check.

### Counting clipped predictions

Use clipping only when the application supplies physical limits.
For example, a fraction must lie between zero and one. A linear fit
on a narrow input range can predict values outside that interval.

```python
x = np.linspace(0, 1, 128)[:, None]
fraction = BeamFeatRegressor(max_depth=1, random_state=0).fit(x, 0.25 + 0.5 * x[:, 0])
fraction.set_params(extrapolation=ExtrapolationPolicy("clip", output_bounds=(0, 1)))
new = np.array([[-1.0], [0.5], [2.0]])
audit = fraction.extrapolation_report(new)
print(fraction.equation())
print(audit.raw.round(2), fraction.predict(new))
print(audit.clipped, audit.n_clipped, f"{audit.clipped_fraction:.1%}")
```

```text
y = 0.5*x0 + 0.25   (predict() clips finite outputs to [0.0, 1.0])
[-0.25  0.5   1.25] [0.  0.5 1. ]
[ True False  True] 2 66.7%
```

Both outer rows reach exactly one width beyond the training range of
`x0`. Neither crosses the warning threshold. Both predictions exceed
the physical limits. Beamfeat never infers those limits from training
extrema.

`clipped_fraction` divides the number of changed finite predictions by
all input rows. Values on a bound stay unchanged. Undefined predictions
stay NaN and count only toward the denominator. Outside clip mode the
clipping count is zero, even when `outside_output` flags a row.

`score` uses the configured predictions and raises if any are missing.
Use `audit.raw` to evaluate the fitted equation separately. The text and
LaTeX displays describe the prediction policy alongside the raw equation.
`equation(note=False)` and `latex(note=False)` omit the notes.
`sympy_equation()` always exports the raw expression.

### Experimental forward costs

```python
from beamfeat import BeamFeatRegressor, GrowthPenalty

model = BeamFeatRegressor(
    growth_penalty=GrowthPenalty(composition=0.002, interval=0.002, bounds=box)
)
```

The values illustrate the experiment. The default is no cost.
`composition` charges a term once for a nested exponential of a
ratio, inverse power or trigonometric expression, or for a trigonometric
divisor. The sign of the exponent can make such a term harmless.
The interval cost requires the display extra and operating bounds for
every input fixed before training. Use the feature's range on the
selection rows as the reference. For width `w` and maximum excursion
`g` outside that range, the cost is `interval * g / (w + g)` if
`g > 0`. A proven domain violation costs the full amount. An unresolved
enclosure has no interval cost and its fraction is `None`.

These costs enter forward ranking and stopping after screening.
They leave the search, screening tests and any independent re-test
in place. Inspect `growth_penalties_` and `fdr_scope_` on the fitted
regressor. Neither cost prevents an invalid or inaccurate extrapolation.
Across the operating bounds study the combined rule shortened equations
but also harmed shifted accuracy. Keep both costs off unless a separate
validation on the intended operating range supports their use.

## Predicting with the original columns as well

The regressor predicts from the certified features alone, so the fitted model
is the equation it prints. When accuracy matters more than a readable model,
fit the final model on the original columns plus the certified features:

```python
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import StandardScaler

from beamfeat import BeamFeatTransformer

model = make_pipeline(
    make_union("passthrough", BeamFeatTransformer(random_state=0)),
    SimpleImputer(strategy="median"),  # rows outside a formula's domain
    StandardScaler(),
    RidgeCV(),
).fit(X, y)
```

This helps when the signal is spread thinly over many columns, which a few
certified features cannot capture but a penalised fit on every column can,
and when the certified features add structure a linear model on the raw
columns misses. Two things change:

- **The model is no longer interpretable.** It has a coefficient for every
  input column, so it reads like ridge regression, not like an equation.
- **The guarantee is unchanged but narrower in scope.** The FDR guarantee
  covers which constructed features are reported, and those are the same as
  without the original columns. It says nothing about the coefficients the
  final model puts on the raw columns.

If the combined model scores no better than ridge on the original columns
alone, the certified features are adding nothing to prediction on that data.

## New rows beyond the training data

A formula is fitted where the training rows lie, and beyond them it can
behave unlike anything the fit saw. A ratio is the usual case: its
denominator can stay clear of zero on the training rows and reach it a little
beyond them, where the quotient takes any size and either sign. Two things
guard against it.

The search rules out a quotient whose denominator crosses zero on the
search rows, or comes closer to it than a margin. A computed denominator,
such as a difference of two columns, needs twice the spread of its ten
values nearest zero, and at least 1% of its range. On the 172 training
samples of tecator's own split, the denominator of
`(x41 - x43) / (x41 - x54)` runs from -0.75 to -0.10, its ten values nearest
zero spread over more than half their distance from it; on 986 of 1,000
random halves of those samples, the search rules the formula out.

An input column used as a denominator needs a smaller margin: twice the
mean gap between its ten values nearest zero, and at least 1% of its range.
A column measured on one side of zero, such as a resistance, a concentration
or a count, stays there on new rows, where a difference of columns can cross
zero. It can still come nearer zero than every training row, by about one
gap between the values there, and two gaps let such a row at most double
the reciprocal. On 300 rows with `R` from 10 to 200 the margin on a
search half is 2 to 4, against a distance of 10, so `V**2 / R` can be
built, where the full margin ruled `R` out; on the 4
training rows of PMLB's Kepler data it rules out `1/a`, which there
crowded out the law `a**1.5` (`benchmarks/denominator_guard/`,
`benchmarks/denominator_gaps/`). A column that
does reach zero on new rows, beyond what the training rows show, can still
make a quotient take any size there; the warning below flags such rows when
the quotient goes far beyond its training range.

By default, `predict`, `transform` and the probability methods compare each feature on
the new rows with its range on the training rows, kept in `feature_ranges_`,
and raise `ExtrapolationWarning` when a row takes a feature more than one
width of that range beyond it, or half a width for a feature that divides by
an input column. A constant fitted feature has zero range width, so this
relative check skips it. The remaining features still contribute.

```python
import numpy as np
from beamfeat import BeamFeatRegressor

rng = np.random.default_rng(0)
X = rng.uniform(1.0, 3.0, (400, 3))
y = X[:, 0] / X[:, 1] + rng.normal(0, 0.01, 400)
model = BeamFeatRegressor(max_depth=1, beam_width=8, random_state=0).fit(X, y)
print(model.formulas(), model.feature_ranges_)
```

```text
['(x0 / x1)'] [[0.35937791 2.7401815 ]]
```

```python
new_rows = np.array([[2.0, 2.0, 2.0], [2.0, 0.1, 2.0]])
print(model.predict(new_rows))
```

```text
ExtrapolationWarning: beamfeat: on 1 of 2 rows, a feature lies beyond its
training range by more than 0.5 width of that range, the limit for a feature
that divides by an input column: '(x0 / x1)' by up to 7.25 widths. The
predictions on those rows extrapolate the equation, where a formula can
behave unlike anything the fit saw, such as a ratio whose denominator nears
zero; check them.
[ 1.00053387 19.99928935]
```

The predictions are returned unchanged. Here the formula is the law itself,
so 20.0 is right: the warning cannot tell a law from a formula that only
fits the training range. It says how many rows to check, and
`feature_ranges_` holds the ranges to find them. A row a little beyond the
training range does not raise it, and a model saved with an earlier release
has no `feature_ranges_` and predicts without the check.

A small denominator can also amplify an exponential while the whole
expression stays finite. For `exp(x0 / (3 * x1))` at `x0 = 1.8`,
changing `x1` from 0.2 to 0.02 changes the exponent from 3 to 30.
The feature grows by a factor of about 532 billion. A domain check can
correctly find no pole on [0.02, 0.2]. Check the size of the exponent
and how much the weighted term contributes to the prediction. The
regressor leaves large finite results intact.

A feature that divides by an input column gets half the room. Such a column
needs a smaller margin from zero in the search than a computed denominator,
and a new row a little nearer zero than every training row moves the
feature fast.
On tips, a bill of 3.07, below training bills of 5.75 to 48.33, took
`sqrt(1/(x0))` 0.56 widths beyond its range, and the one-term equation of
`parsimony_alpha=0.05` predicted −2.62 for a tip of 1.00, a row that a limit
of one width does not flag. On the held-out rows of 29 datasets, 118,660
rows in all, the warning flags 13 rows, where one width for every feature
flagged 6; none of them is on the 18 synthetic datasets
([`benchmarks/extrapolation_warning/`](https://github.com/LD-Shell/beamfeat/tree/main/benchmarks/extrapolation_warning)).
