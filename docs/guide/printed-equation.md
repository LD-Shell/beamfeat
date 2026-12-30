---
description: "How beamfeat chooses the printed equation from the certified set: parsimony_alpha, input_test, parsimony=None and parsimony_holdout."
---

# The printed equation

The screen certifies a set of formulas, and the equation is chosen from that
set. By default a forward step adds the certified formula that improves the
fit most, one at a time, and stops when the next would add less than
`parsimony_tol` (0.001) to R².

For regression, two more steps follow by default. A whole equation, fitted from
short fixed lists of terms, is printed instead when every one of its terms has
its null rejected and it is the better equation for its size. Then each constant
takes the simplest value the data do not rule out, so a coefficient of 1.998
can print as 2. [Exact formulas](../settings.md#exact-formulas-exact_form) lists
the forms tried and what they gain; `exact_form=False` leaves both steps out.

The options on this page change how the equation is chosen.
`beam_penalty` adjusts candidate ranking during search, and `node_penalty`
penalizes equation size during forward selection without reserving extra
rows. [Choosing a setting](../settings.md)
compares the default with the two options most fits need, `parsimony_alpha`
and `input_test`. The
[Comparing settings](../notebooks/05_choosing_a_setting.ipynb) tutorial fits
one problem under the default and most of these options, in a notebook, and
compares them.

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
model = BeamFeatRegressor(random_state=0).fit(X, y)
print(model.equation())
print(BeamFeatRegressor(random_state=0, parsimony_alpha=0.05).fit(X, y).equation())
```

```text
y = 1.052*(x0 * x1) - 0.4088*((x0 * x1) / (x0 + x6)) - 0.1452*((x3 / x0) - x1) + 0.1295*((x5 / x0) - x1) + 0.04642   [4 of 51 certified terms; parsimony=None prints every term it certifies; parsimony_alpha=0.05 prints 1, selection-row R^2 0.935 against 0.939]
y = (x0 * x1)   [1 of 51 certified terms; parsimony=None prints every term it certifies]
```

The same equations, typeset from `latex(note=False)`:

$$
y = 1.052 x_{0} x_{1} - 0.4088 \frac{x_{0} x_{1}}{x_{0} + x_{6}} - 0.1452 \left(- x_{1} + \frac{x_{3}}{x_{0}}\right) + 0.1295 \left(- x_{1} + \frac{x_{5}}{x_{0}}\right) + 0.04642
$$

$$
y = x_{0} x_{1}
$$

The default's other three terms attach unrelated columns, `x6`, `x3` and
`x5`, to the product. At a signal-to-noise ratio of 1 the default printed 18
terms on average where one was true, and the check printed 1.1, with held-out
R² slightly higher on average and a little lower in a few fits.

On real data the check costs accuracy. Real targets tend to carry many
modest effects, each adding little, so the step stops after a few terms
(one to five on 10 of 12 real datasets), and held-out score fell by more
than 0.005 on 9 of the 12 (tips 0.467 to 0.405, diabetes 0.433 to 0.381). Use it to look for a short
law, not for prediction. It is a stopping rule, not a guarantee on the terms
it keeps; the path in `equations()` is the same either way, and only the
marked line moves.
[Choosing a setting](../settings.md#what-was-measured) and the
[guarantees page](../guarantees.md#parsimony-within-the-screened-set) have
the figures.

## Charging for equation size

`equation_nodes_` counts the intercept plus the expression tree of
each feature, its coefficient, multiplication and addition. Shared
subexpressions count at each occurrence. This is the full arithmetic
tree before symbolic rewriting. The older `complexity` column of
`equations()` counts feature trees and coefficients. All prefix records
in `equations_` include `equation_nodes`.

- `node_penalty=0.0001` subtracts 0.001 from the gain in R² for a term
  adding ten nodes. It changes both forward order and stopping. The
  first term is still kept when the screen has discoveries.
- `beam_penalty=0.002` subtracts 0.002 per expression node at beam
  admission. Reported association scores retain their original values.

Both penalties default to `0.0` and reserve no additional training rows.
`node_penalty > 0` requires a selector and forward parsimony.

Compare `node_penalty=0.0001, beam_penalty=0.002` (or `0.0003` and
`0.005` for stronger pruning) with the default on training folds. On six
new laws (`benchmarks/complexity_ablation/`), the lighter pair reduced
median size from 69 to 46.5 nodes with a mean R² loss of 0.00081. On
eight new laws (`benchmarks/presets/`), the stronger pair reduced median
size from 82 to 34 nodes with a mean loss of 0.0036. Both can lose
accuracy on real datasets; check individual folds for large errors,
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

Both expressions use the model's stored intercept and coefficients on
the original scale, without the rounding to four digits of `equation()`. Each rewrite must reduce the number of nodes.
The first pass collects shared symbolic factors. The second looks inside
sums and products for further savings, including exactly equal coefficients
and shared powers. For example, `a*x**3 + b*x**3 + c*x` can become
`(a + b)*x**3 + c*x`. Close coefficients stay distinct.

Factoring `a/x + b/x` gives `(a + b)/x`. The denominator remains, even
when the numerator is zero. Roots, logs and shifted functions stay intact.

Factoring changes neither the fitted features nor the set covered by the
screening guarantee. The grouped summands have no new p-values.
Passing a factored expression to [`screen_equation()`](other-tools.md)
tests its top-level summands. To test the original features separately,
pass the list from `model.to_sympy()` and fresh, held-out rows.

Use `predict` for numerical work. SymPy can subsequently cancel factors or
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
`null_rejected` marks the pairs whose null the test rejected. If no term is
left, the filter is not applied and the fit warns. A junk column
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
`"printed equation"`), unless `input_test` left some of them out, and the
equation is long: 25 terms in the
[first example](reading-a-fit.md#why-the-equation-says-1-of-26) of Reading a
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
other terms re-tested instead:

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
print(conditional.fdr_scope_)
```

```text
['x0', '(x0 * x7)', '(x0 * x6)', '(x0 * x3)', '(x0 * x2)', '(x0 * x1)', '(x0 * x5)', '(x0 * x4)']
y = 2.009*x0 - 0.003251
re-tested terms
```

Each term was tested given the other seven, not given what was left after
seven were dropped, so the guarantee is over the terms re-tested, as
`fdr_scope_` says. To test the short equation itself, use
[`fit_report`](reading-a-fit.md#check-the-equation-on-new-rows-fit_report) on
new rows.

The conditional re-test is a permutation test for regression only, and its
p-values are approximate; the guarantees page states its null and what its
validity rests on. It works when the subset it receives is short. On a long
subset whose terms nearly reproduce one another, no term adds anything given
the rest, the re-test rejects no null, and the estimator returns the whole
screened set, less any term `input_test` removed, with only the screen's
marginal guarantee
(`certification_result_.n_selected` is 0, and a `NoDiscoveriesWarning` says
so). After the forward step that happened in about nine fits in ten at a
signal-to-noise ratio of 1 (`benchmarks/parsimony_holdout/`). So after the
forward step the conditional re-test needs `parsimony_alpha` (above), which
brings the fallback under one fit in a hundred; without it the combination
raises a `ValueError`. The example above
re-tests the whole screened set (`parsimony=None`) and needs no
`parsimony_alpha`. Both re-tests cost rows: hold back a fraction only when
the selection rows number a few hundred or more.
