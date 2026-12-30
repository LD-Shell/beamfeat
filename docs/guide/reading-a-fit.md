---
description: "What a fitted beamfeat model prints, what the FDR guarantee covers, the equation at every size, and how to check whether an equation is stable."
---

# Reading a fit

What a fitted model prints, what each part means, and what to check before
relying on it. The [When a fit goes wrong](../notebooks/04_reading_a_fit.ipynb)
tutorial works through one fit in a notebook: a pump's power law, hidden among
unrelated columns, fitted wrong and then fixed. The examples here continue
from the [quickstart](../quickstart.md)'s fit:

```python
import numpy as np
from beamfeat import BeamFeatRegressor

rng = np.random.default_rng(0)
X = rng.uniform(1, 6, (400, 4))
y = X[:, 0] * X[:, 1] + rng.normal(0, 0.05, 400)
model = BeamFeatRegressor(max_depth=2, beam_width=25, random_state=0).fit(X, y)
```

## Why the equation says "1 of 26"

The screen rejected the null for twenty-six formulas, the certified set: 25
of the search's, and one from the
[whole equation](../settings.md#exact-formulas-exact_form) the fit also tries,
here the same product. Each formula's null is that it is independent of the
target. On a strong
signal every near-duplicate of the true feature really is associated with
the target, so rejecting its null is correct. A forward step then picks the
compact subset that predicts best, since an equation of dozens of
near-duplicates would be unreadable.

The subset is chosen on the rows the screen already used, so the guarantee
covers the twenty-six, not the one term printed. The suffix records that,
and `fdp_inflation_` prices it:

```python
print(model.fdp_inflation_)
```

```text
26.0
```

That is |S|/|S'|, the factor by which pruning can inflate the realised false
discovery proportion. With `parsimony=None` the model fits the search's whole
certified set, the printed equation *is* the certified set, and the suffix
disappears:

```python
full = BeamFeatRegressor(max_depth=2, beam_width=25, random_state=0,
                         parsimony=None).fit(X, y)
print(full.n_features_out_)
print(full.equation(max_terms=3))
```

```text
25
y = 0.077*(x1 * (x0 * x1)) + 0.4333*(x0 * x1) - 0.0842*((x0 * x1) / (1/(x1 - 8.17))) - 1.127
```

The same equation, typeset from `latex(max_terms=3, note=False)`:

$$
y = 0.077 x_{0} x_{1}^{2} + 0.4333 x_{0} x_{1} - 0.0842 x_{0} x_{1} \left(x_{1} - 8.17\right) - 1.127
$$

`max_terms` shortens the display, not the model: the terms it leaves out are
held at their training mean, and their average contribution moves into the
constant, which is why it differs from the full equation's.

The short equation costs little. Over 308 paired fits in four studies it
lost under a thousandth of R² on average in three and about a hundredth on
Friedman #1, for an equation 25 to 32 times shorter (4 times on Friedman #1),
and pruning never inflated the realised false discovery proportion
([guarantees](../guarantees.md#what-the-default-costs)). For an equation both short and certified,
spend rows instead:
[Re-testing the printed terms](printed-equation.md#re-testing-the-printed-terms-parsimony_holdout).

## The equation at every size

The forward step adds terms one at a time and stops when the next adds less
than `parsimony_tol` to R². `equations()` shows the step continued through the
terms it chose from, one equation per number of terms, so you can see what the
stopping point traded away:

```python
print(model.equations(max_n_terms=3))
```

```text
Forward path through 25 of the 26 screened terms. R^2 is in-sample, on the rows screening used; gain is the R^2 the line's last term adds.
  k complexity    R^2      gain equation
* 1          4 0.9999    0.9999 y ~ (x0 * x1)
  2         12 0.9999  1.45e-06 y ~ (x0 * x1) + (1/(x0 - 8.1) * 1/(x1 - 8.17))
  3         18 0.9999 8.674e-07 y ~ (x0 * x1) + (1/(x0 - 8.1) * 1/(x1 - 8.17)) + ((x0 + x3) * x1)
  ...
* the fitted model (the forward step stops before the first gain below parsimony_tol=0.001).
The FDR guarantee covers the screened set of 26 terms, not an equation chosen from this list.
```

On a noisy target the marked line can sit further down the list, each term
after the first adding a little by fitting noise.
[`parsimony_alpha`](printed-equation.md#a-short-equation-parsimony_alpha)
stops the step earlier; the list is the same, and only the marked line moves.
At the default settings, a line marked `a` is where `parsimony_alpha=0.05`
would stop, and a footer line says so; `equation()` then ends with a note
such as `parsimony_alpha=0.05 prints 1, selection-row R^2 0.935 against
0.939`. Neither appears when that level would print as many terms.

Complexity counts the nodes in each term's expression tree — operators and
input columns, `(x0 * x1)` being 3 — plus one per term for its coefficient
and one per [fitted constant](search.md#constants-inside-expressions).
The lines are written `y ~ a + b`, without coefficients, because only the
marked one has been fitted; `equation()` prints its coefficients. For a
classifier the R² is that of 0/1 class indicators, one per class, the
heuristic the forward step ranks by, not a classification metric.

Keep the output's last line in mind: every line is chosen on the rows the
screen used, so picking line 3 because it looks better is the same kind of
choice the forward step makes, and the guarantee covers it no more than the
marked line. The records behind the text are in `equations_`, one dict per
line (`n_terms`, `complexity`, `equation_nodes`, `r2`, `formulas`, `features`,
and `model`, which marks the fitted line).

## Audit what selection did

Every candidate's permutation p-value and its adjusted q-value is recorded:

```python
for row in model.selection_report_[:3]:
    print(row["formula"], round(row["q_value"], 4), row["kept"])
```

A feature is *kept* only if the screen rejects its null at `target_fdr`
(default 0.1, Benjamini–Yekutieli) on the held-out split and the parsimony
step then retains it. `screened` marks the certified set, the candidates
whose nulls the screen rejected, which is what the guarantee covers; `kept`
marks the features the fit returned. With `parsimony=None` the two agree,
unless the input test removed a term, or a term's numbers over all the training
rows are too large to use, which a warning says. When the screen rejects no
null and `on_no_discoveries="fallback"` returns the search's own output, no row
is marked as kept.

## Check the equation on new rows: `fit_report`

`model.fit_report(X_new, y_new)` puts the evidence for a fit in one place, and
adds what only rows the fit never saw can say. Here a noisy product sits among
ten unused columns:

```python
draw = np.random.default_rng(8)
X12 = draw.uniform(1, 6, (800, 12))
y12 = X12[:, 0] * X12[:, 1] * (1 + 0.25 * draw.standard_normal(800))

noisy = BeamFeatRegressor(random_state=0).fit(X12[:500], y12[:500])
print(noisy.fit_report(X12[500:], y12[500:]))
```

```text
y = 0.9296*((x0 / x11) + (x0 * x1)) + 0.01138*((x0 + x9) * (x0 * x1)) + 0.009805*((x0 + x8) * (x0 * x1)) + 0.381*((x11 / x1) - x0) - 0.005885*((x0 + x2) * (x0 * x1)) - 0.6307
5 terms, 49 nodes, 6 of 12 inputs (x0, x1, x2, x8, x9, x11)

Evidence from the fit
  screen, on 250 rows the search did not see:
    50 of 50 nulls rejected: candidates of the search, each against the target
    1 of 1 null rejected: terms of a whole equation, each given the others (approximate)
  false discovery rate nominally 0.1 over the screened set, by the screen; conditional tests are approximate
  whole equation: not used, the search's equation is better for its size
  coefficients: condition number 9.97

term                      coefficient        p  on new rows         95% interval  p, new rows          null
((x0 / x11) + (x0 * x1))       0.9296  0.00022       0.7549      0.4077 to 1.102        0.001      rejected
((x0 + x2) * (x0 * x1))     -0.005885  0.00022      0.01691  -0.01169 to 0.04551         0.24  not rejected
((x0 + x9) * (x0 * x1))       0.01138  0.00022      0.01494   -0.01542 to 0.0453         0.33  not rejected
((x0 + x8) * (x0 * x1))      0.009805  0.00022    -0.006131  -0.04153 to 0.02927         0.73  not rejected
((x11 / x1) - x0)               0.381  0.00022       0.2449    -0.2669 to 0.7567         0.35  not rejected

On 300 new rows
  R^2 0.7974, RMSE 4.048
  0 rows flagged as extrapolation
  1 of 5 nulls rejected again, each term given the equation's others, at nominal false discovery rate 0.1
  not rejected: not enough evidence on these rows that the term adds to the others; near-copies can each read so
  the tests and intervals are approximate, and hold only if these rows played no part in the fit or its settings, which this report cannot check

Defined where x11 != 0; x1 != 0
```

- **The terms are tested again,** each given the equation's others, with one
  correction over them. The fit's screen asks whether a term is associated with
  the target; this asks whether the equation needs it. Here it needs only the
  first: the others are near-copies of the product it holds. When every term
  is a near-copy of another, none may be rejected though the equation predicts
  well; `parsimony_alpha=0.05` then prints a shorter one.
- **The coefficients get intervals:** 95% intervals from the new rows alone, by
  least squares with standard errors that allow for unequal noise. The fit's
  own rows cannot give them, since the terms were chosen there. A coefficient
  printed outside its interval is one the new rows disagree with.
- **The tests and intervals are approximate,** and least reliable for a term
  that few rows determine, such as one that is nonzero on a tenth of them.
  Below 50 such rows a rejection is marked `(few rows)`, and `few_rows` in the
  export: read it as a hint, not as a confirmation. Skewed errors concentrated
  on a few rows have the same effect and
  [no mark](../guarantees.md#where-the-approximation-is-poor), so look at the
  residuals too.
- **The rows must be new** to the fit and to any choice of settings, and only
  you can know that. Every row with a prediction is scored. When a row equals
  one of the fit's in every input and in the target, the terms are not tested
  again, and the report says why. If such a row is a new measurement that
  happened to repeat an old one, as rounded readings and designed experiments
  do, say so with `fit_report(X_new, y_new, independent=True)`. The rows the
  model was fitted on are never tested. No match does not show that the rows
  are independent; `report.new_rows.overlap` says what was found.
- **Each stage has its own lines:** the screen, the re-test of
  `parsimony_holdout` when there is one, the input test, and the new rows, with
  the rows each ran on and what each term was tested against.
- `report.terms`, `report.new_rows` and the other fields hold the numbers, and
  `report.to_dict()` exports them for `json.dump`. Without rows, `fit_report()`
  collects what the fit recorded. A classifier's report has the accuracy and the
  log loss, tests each term against the classes on its own, and has no
  intervals.

In simulations of five kinds of signal and noise, with 50 to 1,000 new rows, the
intervals covered the true coefficient 94 to 99% of the time
([`benchmarks/fit_report/`](https://github.com/LD-Shell/beamfeat/tree/main/benchmarks/fit_report)).

## One equation or one of many

A fit prints one equation, found on one random split of the training rows
into the part the search sees and the part selection tests on. Where many
expressions predict about equally well, another split prints another
equation, and nothing in a single fit says which case you are in.
`stability_report` finds out. It refits clones of the estimator on random
splits of the data, scores each once on a test part its fit never saw, and
counts the distinct equations:

```python
from beamfeat import stability_report

report = stability_report(BeamFeatRegressor(max_depth=2, beam_width=25), X, y, n_splits=30)
print(report)
```

```text
BeamFeatRegressor refitted on 30 random splits (random_state=0), each fitted on 300 rows and scored on the other 100.

Held-out R^2: mean 1.000, sd 0.000, min 1.000, max 1.000.
1 distinct equation in 30 splits: every split printed it.
1 distinct feature, selected in 30 of the 30 splits.

Equations printed in more than one split, most frequent first:
  30/30  y ~ (x0 * x1)

Features, most frequent first:
  30/30  (x0 * x1)

Features whose values on the rows of X correlate above 0.999 in absolute value are counted as one; an equation is the set of its features, whatever its coefficients.
```

Every split found the planted product. The diabetes data are another matter:

```python
from sklearn.datasets import load_diabetes

diabetes = load_diabetes(as_frame=True)
report = stability_report(BeamFeatRegressor(), diabetes.data, diabetes.target, n_splits=30)
print(report.summary(max_rows=3))
```

```text
BeamFeatRegressor refitted on 30 random splits (random_state=0), each fitted on 331 rows and scored on the other 111.

Held-out R^2: mean 0.491, sd 0.052, min 0.395, max 0.575.
30 distinct equations in 30 splits; none recurs.
98 distinct features; the most frequent in 12 of the 30 splits.

Features, most frequent first:
  12/30  ((bmi + s5) + (bp - s3))
  10/30  ((bmi + s5) - (s3 + sex))
   7/30  ((bmi + s5) + (age * sex))
  ... and 95 more features

Features whose values on the rows of X correlate above 0.999 in absolute value are counted as one; an equation is the set of its features, whatever its coefficients.
```

No two of the thirty splits printed the same equation, and held-out R²
ranges from 0.395 to 0.575, a spread one fit's score would hide. What
recurs is a family of sums and differences of `bmi`, `s5`, `bp` and `s3`.
Report that family, with its frequencies, rather than one equation.

**Rows in groups or in time order.** A random split puts rows of one patient,
site or batch on both sides, and rewards an equation for recognising the group.
Pass any scikit-learn splitter as `cv` to keep groups apart, or to score later
rows only. Here 20 sites each have an offset of their own, and a column that is
constant within a site:

```python
from sklearn.model_selection import GroupKFold

draw = np.random.default_rng(0)
site = np.repeat(np.arange(20), 30)
Xs = np.column_stack([draw.uniform(1, 3, (600, 2)), draw.uniform(0, 10, 20)[site], draw.uniform(0, 1, 600)])
ys = Xs[:, 0] * Xs[:, 1] + draw.normal(0, 2, 20)[site] + draw.normal(0, 0.2, 600)

for options in ({"n_splits": 5}, {"cv": GroupKFold(5), "groups": site}):
    print(str(stability_report(BeamFeatRegressor(), Xs, ys, **options)).split("\n")[2])
```

```text
Held-out R^2: mean 0.313, sd 0.031, min 0.277, max 0.363.
Held-out R^2: mean -0.767, sd 1.903, min -4.564, max 0.331.
```

The equation predicts the sites it was fitted on, not a new one. `cv` changes how
the equation is scored. The screen inside each fit still supposes independent
rows ([Rows in time order](data.md#rows-in-time-order)).

- **Only a group splitter keeps groups apart:** `GroupKFold`,
  `GroupShuffleSplit` and their like. `KFold` ignores `groups`, and with a list
  of (train, test) pairs the grouping is yours to check.
- **Give a random splitter its own `random_state`.** The report's
  `random_state` sets the fits' seeds, not the splits of `cv`.
- **At least two splits,** each with at least two rows on both sides, so
  `LeaveOneOut` is refused.

??? note "What the report holds, and how it scores"

    Two formulas count as one feature when their values on the rows of `X`
    correlate above 0.999 in absolute value, over at most 1,500 rows and at
    least 50 where both are defined. Each new formula is compared with the first
    of each feature found so far. A rewriting such as `(x1 - x0)` for
    `(x0 - x1)` is then not counted twice, and neither is a rescaling or a
    near-duplicate. An equation is the set of its features, whatever its
    coefficients. The report keeps everything behind the summary:

    - `report.splits[i]` has the rows split `i` was fitted and scored on, its
      formulas, its `equation()`, its score and the fitted clone;
    - `report.features` and `report.equations` hold the classes, most frequent
      first, each with the splits it appeared in;
    - `report.scores` holds the held-out scores.

    The splits and the clones' seeds come from `random_state` (default 0), so a
    report is reproducible, and `n_jobs` fits splits in parallel processes
    without changing it. The regressor is scored by R² and the classifier by
    accuracy, as their `score` methods are. A transformer has no score of its
    own, so it is scored by a ridge regression on its features, or by a logistic
    regression for classification. When a test row is outside a selected
    formula's [domain](data.md#rows-outside-a-formulas-domain), the classifier predicts
    its most frequent training class there, as its `predict` does. A regressor or
    transformer has no score on such a test part, so that split goes unscored,
    and the summary counts it.

`resample` chooses what varies. The default, `"splits"`, draws new
training and test rows and a new seed for every split: how far the equation
and its score move with another sample of the data. `resample="seeds"`
keeps the first split's rows and varies only the seed, as in the paper's
stability study (Appendix E): how much the equation owes to one random draw.
On diabetes it still prints 30 distinct equations in 30 fits, but the
standard deviation of R² falls from 0.052 to 0.009, so most of the score's
spread comes from the test rows, while the turnover of equations remains.

## When no null is rejected

On a target with no structure the screen rejects no null, and the model says
so instead of returning junk:

```python
noise = np.random.default_rng(1).standard_normal(400)
empty = BeamFeatRegressor(random_state=0).fit(X, noise)
# NoDiscoveriesWarning: ... Returning no constructed features ...
print(empty.equation())
```

```text
y = -0.08207  (no feature selected)
```

Not on every draw. Under the global null every rejection is a false
rejection, so the FDR is the probability that a fit rejects any null at all:
up to `target_fdr` of pure-noise fits still certify features, and when one
does, the nulls of correlated candidates tend to be rejected together. The
same noise under another search seed can certify a dozen formulas with
`fdr_controlled_ = True`: that is the error the guarantee bounds in
expectation, not a breach of it.

Prefer the old behaviour? `on_no_discoveries="fallback"` keeps the
unfiltered search output (flagged `fdr_controlled_=False`); `"raise"`
raises.

## LaTeX

`latex()` typesets `equation()`: the same terms, coefficients and options
(`precision`, `max_terms`, `style`), and the same note when the guarantee
covers more terms than are printed. It needs sympy (`pip install
"beamfeat[display]"`, or `conda install -c conda-forge sympy`), as
`to_sympy()` does.

```python
print(model.latex())
print(model.latex_formulas())
```

```text
y = x_{0} x_{1} \quad \text{[1 of 26 certified terms; parsimony=None prints every term it certifies]}
['x_{0} x_{1}']
```

`latex(note=False)` leaves the note off, for pasting into a document; the
guarantee still covers the screened set, so say so where the equation
appears. The string has no math delimiters; wrap it in `$...$`, or in a
notebook use `IPython.display.Math(model.latex())`. The classifier's `latex()` gives the
log-odds of the positive class, or one softmax score per class in an
`aligned` block, as its `equation()` does.

## Export to NumPy, JAX or PyTorch

`to_sympy()` returns each feature as a sympy expression in real symbols named
after the input columns, so `sympy.lambdify` turns the features into a
function for any array library sympy can print to. No extra dependency is
involved beyond sympy and the target library:

```python
import sympy

columns = sympy.symbols("x0:4", real=True)  # one symbol per input column, in order
features = sympy.lambdify(columns, model.to_sympy(), modules="numpy")

raw = model.coef_ / model.scaler_.scale_
offset = model.intercept_ - raw @ model.scaler_.mean_
prediction = np.column_stack(features(*X.T)) @ raw + offset  # model.predict(X), to rounding
```

`modules="jax"` or `modules="torch"` (sympy 1.14 or newer) gives the same
function on JAX or PyTorch arrays, with `jnp.stack(..., axis=1)` or
`torch.stack(..., dim=1).to(raw)` in place of `np.column_stack`, `raw` and
`offset` being converted once to an array of that library. The `.to(raw)`
matters for an equation of `[x = c]` indicators only, whose features come out
as integers. JAX computes in single precision unless its 64-bit mode is on. A
model without terms has no `scaler_`: its prediction is `intercept_`. Columns
of a DataFrame keep their names as symbols when the names are valid
identifiers, and are sanitised otherwise; read the symbols from `free_symbols`
of the expressions in that case.

Two differences from `transform` remain. sympy may rewrite an expression into
an equivalent form, so a value can overflow in one and not the other. And a
row outside a formula's domain gives whatever the array library gives there,
with no warning from beamfeat.
