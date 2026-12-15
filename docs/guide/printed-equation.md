---
description: "How beamfeat chooses the printed equation from the certified set: parsimony_alpha, input_test, parsimony=None and parsimony_holdout."
---

# The printed equation

The screen certifies a set of formulas, and the equation is chosen from that
set. By default a forward step adds the certified formula that improves the
fit most, one at a time, and stops when the next would add less than
`parsimony_tol` (0.001) to R². The options on this page change that choice.
The experimental validation split reduces the rows available to the
search and the screen. The beam penalty changes candidate ranking.
[Choosing a setting](../settings.md)
compares the default with the two options most fits need, `parsimony_alpha`
and `input_test`.

## A short equation (`parsimony_alpha`)

On a noisy target the default keeps riders: the best of the many remaining
formulas adds more than `parsimony_tol` to R² by fitting noise alone.
`parsimony_alpha=0.05` also stops the forward step at the first term whose
gain fails to reject the null that chance reaches it. Here the target is
`x0 * x1` with 25% noise, among ten unrelated columns:

```python
import numpy as np
from beamfeat import BeamFeatRegressor

rng = np.random.default_rng(11)
X = rng.uniform(1, 6, (500, 12))
signal = X[:, 0] * X[:, 1]
y = signal + rng.normal(0, 0.25 * np.std(signal), 500)
print(BeamFeatRegressor(random_state=0).fit(X, y).equation())
print(BeamFeatRegressor(random_state=0, parsimony_alpha=0.05).fit(X, y).equation())
```

```text
y = 1.052*(x0 * x1) - 0.4088*((x0 * x1) / (x0 + x6)) - 0.1452*((x3 / x0) - x1) + 0.1295*((x5 / x0) - x1) + 0.04642   [4 of 50 certified terms; parsimony=None prints all 50; parsimony_alpha=0.05 prints 1, selection-row R^2 0.935 against 0.939]
y = 1.013*(x0 * x1) - 0.1608   [1 of 50 certified terms; parsimony=None prints all 50]
```

The default's other three terms attach unrelated columns, `x6`, `x3` and
`x5`, to the product. At a signal-to-noise ratio of 1 the default printed 18
terms on average where one was true, and the check printed 1.1, with held-out
R² slightly higher on average and a little lower in a few fits.

On real data the check costs accuracy. Real targets tend to carry many
modest effects, each adding little, so the step stops after a few terms
(one to five on 10 of 12 real datasets), and held-out score fell on 9 of the
12 (tips 0.470 to 0.405, diabetes 0.433 to 0.381). Use it to look for a short
law, not for prediction. It is a stopping rule, not a guarantee on the terms
it keeps; the path in `equations()` is the same either way, and only the
marked line moves.
[Choosing a setting](../settings.md#what-was-measured) and the
[guarantees page](../guarantees.md#parsimony-within-the-screened-set) have
the figures.

## Choosing a smaller equation on validation rows

These experimental regression options are off by default. Use them when
you can spare training rows for equation selection. Keep a separate test
set for reporting the final score.

```python
from beamfeat import BeamFeatRegressor

model = BeamFeatRegressor(
    equation_selection="backward",
    validation_fraction=0.2,
    equation_tolerance=0.005,
    random_state=0,
).fit(X_train, y_train)
print(model.equation())
print(model.equation_nodes_, model.fdr_scope_)
print(model.equation_validation_)
```

With `equation_selection="path"`, the regressor holds back a fifth of the
training rows before search. It scores every nonempty prefix in
`equations_` through the usual forward stop. A prefix that is undefined
on any validation row ends the comparison. The shortest equation within
0.005 validation R² of the best score wins. Ties go to the higher score,
then the earlier positions in the forward order.

`"backward"` also starts at the highest-scoring prefix and tries removing
each term in turn. It takes the smallest acceptable deletion and repeats.
Each trial refits the coefficients on search and screening rows. The
scaler and ridge penalty stay fixed across trials. With `alpha="auto"`
the penalty comes from the longest valid prefix on those same fitting
rows. The loss allowance always uses the best score seen so far. A
backward choice can skip a term in the middle of the path.

The scores in `equation_validation_` are for selection. The chosen
positions index the forward order from zero. An optional independent
re-test follows selection. The final model refits on all training rows.
The guarantee still applies to the screened set. Selecting a smaller
subset does not automatically control its false discovery rate. Check
`fdr_scope_` to see whether the returned equation itself is covered.

If a required partition would have fewer than ten rows, the ordinary
pipeline runs without reserving validation rows. Check
`validation_indices_` for the positions held back. A constant validation
target, an empty screen or no valid prefix also leaves
`equation_validation_` at `None`.

### Charging for equation size

`equation_nodes_` counts the intercept plus the expression tree of
each feature, its coefficient, multiplication and addition. Shared
subexpressions count at each occurrence. This is the full arithmetic
tree before symbolic rewriting. The older `complexity` column of
`equations()` counts feature trees and coefficients. All prefix records
include `equation_nodes`. Compared prefixes also record `validation_r2`
in `equations_`.

- `node_penalty=0.0005` subtracts 0.005 from the gain in R² for a term
  adding ten nodes. It changes both forward order and stopping. The
  first term is still kept when the screen has discoveries.
- `beam_penalty=0.002` subtracts 0.002 per expression node at beam
  admission. Reported association scores retain their original values.

Both penalties default to zero. The forward cost and validation options
require a selector and forward parsimony. Validation also requires
`selection_holdout`.

In the paired study under `benchmarks/equation_complexity/`, backward
elimination reduced median exported equation size from 116 to 52 nodes
on 12 black-box datasets and from 22 to 16 on 13 first-principles
datasets. Six black-box datasets and two first-principles datasets lost
more than 0.005 in median test R². The 0.005 setting limits validation
loss within a fit. It places no bound on test loss.

The separate study in `benchmarks/complexity_ablation/` held the
screen fixed when comparing prefix selection and backward elimination.
On 432 splits from six new laws, deletion reduced the median size from
35 to 31 nodes and lowered mean test R² by 0.00196. Both methods
recovered the same 30 reference structures.

If you want fewer terms without setting aside more rows, compare
`node_penalty=0.0001, beam_penalty=0.002` with the default on training
folds. On those six laws this combination reduced median size from 69
to 46.5 nodes with a mean R² loss of 0.00081. It also lost accuracy
on several real datasets. Check individual folds for large errors,
especially when a denominator can approach zero. For a more compact
display of the same fit, use the export below.

## Factoring the fitted equation

To shorten a formula without choosing a different model, install
`beamfeat[display]` and export the whole right-hand side with SymPy.

```python
import sympy as sp

raw = model.sympy_equation()
short = model.sympy_equation(simplify=True)
print(short)
print(sp.latex(short))
print([sum(1 for _ in sp.preorder_traversal(e)) for e in (raw, short)])
```

Both expressions include the intercept and unrounded coefficients on the
original scale. The optional rewrite collects shared factors only when
the total number of nodes decreases. For example, it can write
`a/x + b/x` as `(a + b)/x`. The denominator remains, including when the
numerator is zero. Roots, logs and shifted functions stay intact.
The separate `to_sympy()` method returns a list of features.

Factoring changes neither the fitted features nor the set covered by the
screening guarantee. The grouped summands have no new p-values. Use
`predict` for numerical work. SymPy can subsequently cancel factors or
evaluate outside the original real domain, and rearranging floating-point
arithmetic can change the last digits. `equation_nodes_` continues to
describe the original arithmetic tree used in selection.

## Every column tested (`input_test`)

The screen tests each term as a whole, so a term that attaches a junk column
to the true one is still a true discovery: `((x0 * x1) / (x0 + x6))` is
associated with the target through `x0 * x1`, however unrelated `x6` is.
`input_test=True` tests each column inside each term that reads more than
one. The column's rows are permuted wherever it occurs in the expression,
and its null is that it is independent of the target and of the term's
other columns. A screened term is dropped before the forward step when the
test fails to reject the null for any of its columns. On the same data:

```python
print(BeamFeatRegressor(random_state=0, input_test=True).fit(X, y).equation())
```

```text
y = 1.013*(x0 * x1) - 0.1608   [1 of 50 certified terms; parsimony=None prints all 8; input_test dropped 42]
```

`input_report_` lists every (term, column) pair with its p- and q-value, and
`null_rejected` marks the pairs whose null the test rejected. A junk column
correlated with a real one is not null in this sense, so its null can be
rejected and the term kept; the
[guarantees page](../guarantees.md#columns-inside-a-term-input_test) states
what the test covers. It is opt-in because its time grows with the rows:
here the fit took about four times as long, and `n_jobs` threads share the
tests.

For regression, `input_test="equation"` tests each column given the whole
equation the forward step chooses, rather than inside one term, so a column
that helps only together with the others is kept; `input_test_equation_`
lists the equation it tested.
[The whole equation tested](../settings.md#the-whole-equation-tested-input_testequation)
has the measurements.

## The whole certified set (`parsimony=None`)

`parsimony=None` skips the forward step and fits every certified formula.
The guarantee then covers the printed equation itself (`fdr_scope_` is
`"printed equation"`), and the equation is long: 25 terms in the
[first example](reading-a-fit.md#why-the-equation-says-1-of-25) of Reading a
fit, dozens on wide data. `equation(max_terms=...)` shortens what is
displayed without changing the model.

## Re-testing the printed terms (`parsimony_holdout`)

`parsimony_holdout` holds back that fraction of the selection rows.
Screening and the forward step run on the rest, and the terms they return,
fixed at that point, are tested again on the rows held back; terms whose
null the re-test fails to reject are dropped. By default the re-test is the
screen again (`certify_test="marginal"`), which tests each term's
association with the target on its own. It rejects the null for a term that
only rides on a true one, since such a term is associated with the target
through the true one. `certify_test="conditional"` tests each term given the
other printed terms instead:

```python
import numpy as np
from beamfeat import BeamFeatRegressor

rng = np.random.default_rng(0)
X = rng.uniform(0.5, 3.0, (600, 8))
y = 2 * X[:, 0] + rng.normal(0, 0.5, 600)  # x0 alone

# Products only, and the whole screened set: every product of x0 with
# another column rides on x0, and the re-test sees them all.
options = dict(max_depth=1, binary_ops=("mul",), unary_ops=(), parsimony=None,
               parsimony_holdout=0.5, random_state=0)
marginal = BeamFeatRegressor(**options).fit(X, y)
conditional = BeamFeatRegressor(**options, certify_test="conditional").fit(X, y)
print(marginal.formulas())
print(conditional.equation())
```

```text
['x0', '(x0 * x7)', '(x0 * x6)', '(x0 * x3)', '(x0 * x2)', '(x0 * x1)', '(x0 * x5)', '(x0 * x4)']
y = 2.009*x0 - 0.003251
```

The conditional re-test is a permutation test for regression only, and its
p-values are approximate; the guarantees page states its null and what its
validity rests on. It works when the subset it receives is short. On a long
subset whose terms nearly reproduce one another, no term adds anything given
the rest, the re-test rejects no null, and the estimator returns the whole
screened set with only the screen's marginal guarantee
(`certification_result_.n_selected` is 0, and a `NoDiscoveriesWarning` says
so). After the forward step that happened in about nine fits in ten at a
signal-to-noise ratio of 1 (`benchmarks/parsimony_holdout/`). So after the
forward step the conditional re-test needs `parsimony_alpha` (above), which
brings the fallback under one fit in a hundred; without it the combination
raises a `ValueError`. The example above
re-tests the whole screened set (`parsimony=None`) and needs no
`parsimony_alpha`. Both re-tests cost rows: hold back a fraction only when
the selection rows number a few hundred or more.
