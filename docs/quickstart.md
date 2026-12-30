---
description: "A first beamfeat fit in a few lines: fit a regressor, print its equation, and read what the FDR guarantee covers."
---

# Quickstart

Install beamfeat, fit a model and read what it prints. Every example runs
as shown, and the outputs are from real runs. The
[Getting started](notebooks/01_getting_started.ipynb) tutorial covers the
same ground in a notebook.

## Install

```bash
pip install beamfeat              # core: numpy, scikit-learn, joblib
pip install "beamfeat[units]"     # + pint, for dimensional analysis
pip install "beamfeat[display]"   # SymPy for equations, mpmath for domain bounds
pip install "beamfeat[all]"       # + both, pandas and the test dependencies
```

Or from conda-forge:

```bash
conda install -c conda-forge beamfeat                     # core: numpy, scikit-learn, joblib
conda install -c conda-forge beamfeat pint sympy mpmath   # + pint, sympy and mpmath, as with [units] and [display]
```

See [Installation](installation.md) for running the test suite or
reproducing the benchmarks.

## Sixty seconds to a vetted equation

```python
import numpy as np
from beamfeat import BeamFeatRegressor

rng = np.random.default_rng(0)
X = rng.uniform(1, 6, (400, 4))
y = X[:, 0] * X[:, 1] + rng.normal(0, 0.05, 400)

model = BeamFeatRegressor(max_depth=2, beam_width=25, random_state=0).fit(X, y)
print(model.equation())
print(model.fdr_controlled_)
```

```text
y = (x0 * x1)   [1 of 26 certified terms; parsimony=None prints every term it certifies]
True
```

The same equation, typeset from `latex(note=False)`:

$$
y = x_{0} x_{1}
$$

The coefficient is 1 and the constant 0, so neither is written: where the data
fix a constant closely enough, it takes the simplest value they do not rule
out. That is part of [`exact_form`](settings.md#exact-formulas-exact_form), on by
default, which also looks for a compact law as a whole.

Three things matter. `equation()` is the fitted model itself, with coefficients
shown to four digits: evaluated on raw feature values it gives `predict()` up to
that rounding, so use `predict()` for numbers. `fdr_controlled_` states
whether the features carry the false-discovery-rate guarantee; check it before
treating them as statistically vetted. And the suffix says that those two do
not describe the same set of terms;
[Reading a fit](guide/reading-a-fit.md#why-the-equation-says-1-of-26)
explains it.

That last point has an attribute as well as a suffix, because a script never
reads the printed string:

```python
print(model.fdr_controlled_, "|", model.fdr_scope_)
```

```text
True | screened set
```

`fdr_controlled_` says whether there is a guarantee. `fdr_scope_` says what it
is over: `"screened set"` when the printed terms were pruned from a larger
certified set, `"printed equation"` when the guarantee covers the terms you
are looking at, `"re-tested terms"` when it covers the terms of a
[conditional re-test](guide/printed-equation.md#re-testing-the-printed-terms-parsimony_holdout),
`None` when there is no guarantee to scope. Branch on
`fdr_scope_`, not on the equation text. What was tested, and when the guarantee
is approximate, is on [Statistical guarantees](guarantees.md).

## Column names flow into formulas

Fit on a DataFrame and formulas use your names:

```python
import pandas as pd

df = pd.DataFrame({"mass": rng.uniform(1, 5, 300),
                   "vol":  rng.uniform(1, 5, 300)})
target = df["mass"] / df["vol"] + rng.normal(0, 0.02, 300)
print(BeamFeatRegressor(random_state=0).fit(df, target).formulas())
```

```text
['(mass / vol)']
```

## Classification

`BeamFeatClassifier` prints the log-odds of the positive class, whose zero
level set is the decision boundary:

```python
from beamfeat import BeamFeatClassifier

labels = (X[:, 0] * X[:, 1] > X[:, 2] * X[:, 3]).astype(int)
clf = BeamFeatClassifier(max_depth=2, random_state=0).fit(X, labels)
print(clf.equation(max_terms=3))
```

```text
logit P(y = 1) = - 0.1715*((x2 * x3) - (x0 * x1)) - 1.146*((x2 / x1) + (x3 / x0)) - 1.465*((x2 * x3) / (x0 + x3)) + 4.119   [20 of 50 certified terms; parsimony=None prints all 50; parsimony_alpha=0.05 prints 2]
```

The fitted equation has 20 terms; `max_terms=3` displays the three with the
largest standardised coefficients and holds the rest at their training mean.
With `parsimony_alpha=0.05` the model itself has two terms, and its accuracy
on a million new rows is about the same, 0.976 against 0.974:

```python
short = BeamFeatClassifier(max_depth=2, random_state=0, parsimony_alpha=0.05).fit(X, labels)
print(short.equation())
```

```text
logit P(y = 1) = - 0.526*((x2 * x3) - (x0 * x1)) - 1.005*((x2 / x0) + (x3 / x1)) + 2.455   [2 of 50 certified terms; parsimony=None prints all 50]
```

## Next

- [Build your script](build-your-script.md): choose your task, your data
  and what you want out, and copy a script that does it.
- [Choosing a setting](settings.md): the default for prediction,
  `parsimony_alpha` for a short equation, `input_test` for an equation whose
  every column was tested, and the options for tall data, switches and weak
  terms.
- [User guide](guide/index.md): reading a fit, the printed equation, the
  search options, data and prediction, and screening another tool's
  equation.
- [Tutorials](notebooks/01_getting_started.ipynb): four notebooks with real
  outputs, from a first fit to comparing settings and screening another
  tool's equation.
- [Statistical guarantees](guarantees.md): what the guarantee covers, and
  what was measured. [Search and scoring](notebooks/02_search_and_scoring.ipynb)
  and [Selection](notebooks/03_selection_and_units.ipynb) show how the search
  and the selection work.
