<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/LD-Shell/beamfeat/main/logo/svg/beamfeat-logo-dark.svg">
    <img alt="beamfeat" src="https://raw.githubusercontent.com/LD-Shell/beamfeat/main/logo/svg/beamfeat-logo.svg" width="300">
  </picture>
</h1>

<!-- --8<-- [start:docs] -->
[![CI](https://github.com/LD-Shell/beamfeat/actions/workflows/ci.yml/badge.svg)](https://github.com/LD-Shell/beamfeat/actions/workflows/ci.yml)
[![Tests](https://img.shields.io/badge/tests-1356%20passing-brightgreen)](https://github.com/LD-Shell/beamfeat/tree/main/tests)
[![PyPI](https://img.shields.io/pypi/v/beamfeat)](https://pypi.org/project/beamfeat/)
[![conda-forge](https://img.shields.io/conda/vn/conda-forge/beamfeat)](https://anaconda.org/conda-forge/beamfeat)
[![Python](https://img.shields.io/badge/python-3.10%E2%80%933.15-blue)](https://github.com/LD-Shell/beamfeat)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/LD-Shell/beamfeat/blob/main/LICENSE)
[![TMLR](https://img.shields.io/badge/TMLR-2026-blue)](https://openreview.net/forum?id=UibXoy4h3u)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21619567.svg)](https://doi.org/10.5281/zenodo.21619567)
[![Docs](https://img.shields.io/badge/docs-ld--shell.github.io-blue)](https://ld-shell.github.io/beamfeat/)

beamfeat builds readable formulas from the columns of a table, such as
`(x0 / x2) * x1` or `log(a) * log(b)`, tests each against the null
hypothesis that it is independent of the target, and keeps only those whose
null is rejected, with a stated false-discovery-rate guarantee. The result is
a short equation in your own column names, from a scikit-learn estimator you
can fit, inspect and predict with. The method is described in a
[TMLR 2026 paper](https://openreview.net/forum?id=UibXoy4h3u).

**New in 0.10.0**

- [`domain_report`](https://ld-shell.github.io/beamfeat/guide/data/#checking-the-domain-of-a-regression-equation)
  lists where fitted regression terms are defined, measures distances to
  poles and boundaries, and (with the `display` extra) checks continuous
  input boxes for violations, growth bounds and sensitivities without
  changing predictions.
- [`extrapolation` and `ExtrapolationPolicy`](https://ld-shell.github.io/beamfeat/guide/data/#choosing-how-to-handle-extrapolation)
  let regression `predict` warn (default), raise, mask or clip to known
  physical limits, paired with `extrapolation_report(X)` for per-row flags
  and clipped counts. Clipping to known bounds cut severe shifted errors
  from 2,185 to 0 and raised median shifted R² from 0.4155 to 0.8481 on
  four bounded families.
- [`sympy_equation(simplify=True)`](https://ld-shell.github.io/beamfeat/guide/printed-equation/#factoring-the-fitted-equation)
  exports the full fitted regression equation and factors shared
  multipliers across sums, shortening 987 of 3,030 equations without
  changing predictions.
- [`node_penalty` and `beam_penalty`](https://ld-shell.github.io/beamfeat/settings/#shorter-equations-with-size-costs)
  penalise arithmetic tree size (`equation_nodes_`) during regression
  search and forward selection without another data split: at `0.0001` and
  `0.002`, junk-column equations fell from 27 to 4 of 40 and total nodes
  fell by 32.1% on six new laws. Off by default.
- [`sin_scaled` and `cos_scaled`](https://ld-shell.github.io/beamfeat/settings/#an-unknown-frequency)
  fit a frequency inside sine or cosine when added to `fitted_ops`, raising
  median held-out R² on 20 Friedman #1 splits from 0.796 to 0.911. Off by
  default.
- Per-row overflow isolation and extended-precision regression retries keep
  predictions and printed equations finite under extreme feature scales.
  Default fits match 0.9.0 on all 1,430 items of the release comparison.

The [changelog](https://ld-shell.github.io/beamfeat/changelog/) lists every
release, with the headline measurement behind each change.

## An example: fat content from a spectrum

![Held-out R² on tecator over five splits: beamfeat 0.991 from three or four formulas; ridge 0.957, LightGBM 0.756 and random forest 0.717 on all 100 channels](https://raw.githubusercontent.com/LD-Shell/beamfeat/main/docs/assets/tecator.png)

In the tecator data, the task is to predict the fat content of meat samples
from 100 near-infrared absorbance channels. Over five random 75/25 splits,
beamfeat's equation uses three or four formulas, mostly ratios of channel
differences such as `((x35 - x42) / (x37 - x39))`, and reaches a mean held-out
R² of 0.991 in the paper (0.990 with the current release). On all 100
channels, ridge regression reaches 0.957, a random forest 0.717 and LightGBM
0.756. A random forest given the formulas in place of the raw channels goes
from 0.739 to 0.992, on three of the five splits. Against the methods of
chemometrics, compared since the paper, the current release's error is 46 to
62% of that of partial least squares (R² 0.951 to 0.971), and the error of
kernel methods on second-derivative spectra (R² 0.996 to 0.998) is 46 to 59%
of beamfeat's, from every channel and with no formula to read.

The accuracy is stable from split to split; which ratios are picked is not.
Neighbouring channels correlate at 0.99988, so many ratios are nearly
interchangeable, and each split settles on its own. `stability_report`
measures this on any data: it refits on many random splits and counts the
distinct equations.

The numbers are the paper's (Table 6 and its appendices), from the archived
run in [`benchmarks/additional_experiments/`](https://github.com/LD-Shell/beamfeat/tree/main/benchmarks/additional_experiments),
except the chemometrics comparison, from
[`benchmarks/tecator_chemometrics/`](https://github.com/LD-Shell/beamfeat/tree/main/benchmarks/tecator_chemometrics);
[`benchmarks/figures/tecator.py`](https://github.com/LD-Shell/beamfeat/blob/main/benchmarks/figures/tecator.py)
draws the plot. The [Benchmarks](https://ld-shell.github.io/beamfeat/benchmarks/)
page has all nine datasets of that study, including those where beamfeat
trails.

## Install

```bash
pip install beamfeat              # core: numpy, scikit-learn, joblib
pip install "beamfeat[units]"     # + pint, for units
pip install "beamfeat[display]"   # SymPy for equations, mpmath for domain bounds
pip install "beamfeat[all]"       # + both, pandas and the test dependencies
```

Or from conda-forge:

```bash
conda install -c conda-forge beamfeat                     # core: numpy, scikit-learn, joblib
conda install -c conda-forge beamfeat pint sympy mpmath   # + pint, sympy and mpmath, as with [units] and [display]
```

Python 3.10 or newer, with no upper version pins. CI tests Python 3.10 to
3.15 with the newest releases each supports and also checks the oldest
supported stack.
[Installation](https://ld-shell.github.io/beamfeat/installation/) lists the
versions, and how to run the tests or reproduce the benchmarks.

It fits like any scikit-learn estimator:

```python
from beamfeat import BeamFeatRegressor

model = BeamFeatRegressor().fit(X, y)

model.formulas()        # ['((x0 / x2) * x1)', ...]
model.equation()        # 'y = 0.9847*((x0 / x2) * x1) + ...'
model.fdr_scope_        # which set the screening guarantee covers
model.predict(X_new)
```

Use `print(model.domain_report(X))` to see where the fitted terms
are defined and how close the data come to a pole. With the `display`
extra, supply [prediction bounds](https://ld-shell.github.io/beamfeat/guide/data/#checking-the-domain-of-a-regression-equation)
to check continuous intervals.

## Shorter equations

Start with `BeamFeatRegressor()` for prediction. For a shorter display
of an existing fit without changing predictions, use
`model.sympy_equation(simplify=True)` with the `display` extra.

To prefer fewer nodes without holding back another data split, set
`node_penalty` and `beam_penalty` (for example
`BeamFeatRegressor(node_penalty=0.0001, beam_penalty=0.002)` or
`BeamFeatRegressor(node_penalty=0.0003, beam_penalty=0.005)`) and compare
against the default on training folds before scoring your test set.

### Stopping rules and column tests

Use `parsimony_alpha=0.05` to test the gain at each forward step,
or `input_test=True` to test each column in a formula.

On noisy data the default's equation can carry extra terms. On `y = x0/x1`
among ten unrelated columns, with noise as large as the signal, it printed a
median of 9.5 terms, most of them reading an unrelated column, and
`parsimony_alpha=0.05` printed the one true term in every fit. On real data,
which rarely follow one compact formula, `parsimony_alpha` gives up some
held-out score, and `input_test` takes 2.5 to 7 times as long.
[Choosing a setting](https://ld-shell.github.io/beamfeat/settings/) has the
measurements.

## What you get

- **Readable formulas.** `formulas()` lists the features, and `equation()`
  prints the fitted model in your column names.
- **The equation at every size.** `equations()` lists one equation per
  number of terms, with the R² each term adds.
- **LaTeX and SymPy.** `latex()` typesets the equation, and `to_sympy()`
  hands the features to SymPy, and from there to NumPy, JAX or PyTorch.
- **Units.** Give the columns units, as strings such as `"kg"` or as pint
  quantities, and dimensionally invalid expressions are never built.
- **A guarantee code can check.** `fdr_controlled_` says whether the
  features carry the guarantee, and `fdr_scope_` whether it covers the
  printed equation or the larger certified set the equation was drawn from.
- **Fitted constants.** Expressions can carry one constant fitted inside
  them, such as `exp(a*x)` and `1/(x + a)`, which recovers laws like
  `exp(-x^2/2)` exactly. On by default; `fitted_ops=()` turns it off.
- **Hidden building blocks.** `magnitude_slots` keeps a few beam places for
  parts whose size tracks the target's even when they do not correlate with
  it, such as `x0` and `x1` in `y = x0*x1` with centred inputs. On by default
  for regression; `magnitude_slots=0` turns it off.
- **Every column in a formula tested, opt in.** `input_test=True` tests each
  column inside each formula, and drops a formula when the test fails to
  reject the null for one of its columns, such as `x6` in
  `(x0 * x1) / (x0 + x6)`. For regression, `input_test="equation"` tests
  each column given the whole equation.
- **Options for particular data.** `angle_columns` for angles,
  `categorical_columns` for category codes, `sign_shift` in `fitted_ops` for
  a switch at a threshold, `residual_slots` for a weak term beside a dominant one and
  `max_search_rows` for tall tables;
  [Choosing a setting](https://ld-shell.github.io/beamfeat/settings/) says
  when each helps.
- **Stability.** `stability_report` refits on many splits and shows whether
  the equation is the only good one or one of many.
- **Another tool's equation, screened.** `screen_equation` tests the equation
  PySR, Operon, gplearn or PySINDy reports, term by term, on rows the tool
  never saw, and keeps the terms whose null is rejected, with the same
  guarantee.
- **A warning beyond the training data.** `predict` and `transform` warn
  when a new row takes a feature far beyond its range on the training rows,
  and the search rules out quotients whose denominator comes close to zero
  there. For regression, `extrapolation` can instead raise, mask the row or
  clip to known limits.

## The guarantee

The search runs on half of the training rows. On the other half, each formula
it returns is tested against the null hypothesis that it is independent of
the target, with a permutation test and the Benjamini–Yekutieli correction.
The formulas whose nulls are rejected are the certified set, and on average
at most 10% of them are false discoveries (`target_fdr`). That is an average
over repeated fits, not a promise about any one fit, and it covers the
certified set, of which the printed equation is by default a compact subset.
A formula is a false discovery only when it is independent of the target, so
`(x0*x1)/(x1 + x8)` is a true one when `y = x0*x1`, however unrelated `x8`
is; `input_test=True` tests each column inside each formula.
If no null is rejected, the model uses no formulas and warns.
[Statistical guarantees](https://ld-shell.github.io/beamfeat/guarantees/)
gives each procedure's assumptions and what was measured.

## Documentation

- [Quickstart](https://ld-shell.github.io/beamfeat/quickstart/): a first fit
  and how to read it.
- [Build your script](https://ld-shell.github.io/beamfeat/build-your-script/):
  choose your task, your data and what you want out, and copy a script that
  does it.
- [Choosing a setting](https://ld-shell.github.io/beamfeat/settings/)
  covers size costs, stopping rules and column tests.
- [User guide](https://ld-shell.github.io/beamfeat/guide/): reading a fit,
  the printed equation, the search options, data and prediction, and
  screening another tool's equation.
- [Tutorials](https://ld-shell.github.io/beamfeat/notebooks/01_getting_started/):
  four notebooks: a first fit, a fit that goes wrong and its fixes, the
  settings compared on one problem, and another tool's equation screened.
- [Statistical guarantees](https://ld-shell.github.io/beamfeat/guarantees/):
  what the guarantee covers, its assumptions, and what was measured. Two
  notebooks, [Search and scoring](https://ld-shell.github.io/beamfeat/notebooks/02_search_and_scoring/)
  and [Selection](https://ld-shell.github.io/beamfeat/notebooks/03_selection_and_units/),
  show how the search and the selection work.
- [Benchmarks](https://ld-shell.github.io/beamfeat/benchmarks/): every
  measured result, with the scripts and archived runs behind it.
- [Migrating from autofeat](https://ld-shell.github.io/beamfeat/migrating-from-autofeat/):
  the API mapping and the differences to expect.
- [API reference](https://ld-shell.github.io/beamfeat/api/) and
  [changelog](https://ld-shell.github.io/beamfeat/changelog/).
- [Citing beamfeat](https://ld-shell.github.io/beamfeat/citing/): the paper,
  the software archive, and the statistical methods behind each option.

## Citing

If you use beamfeat, please cite the paper:

```bibtex
@article{
daramola2026symbolic,
title={Symbolic feature construction with false discovery rate control},
author={Olanrewaju M. Daramola},
journal={Transactions on Machine Learning Research},
issn={2835-8856},
year={2026},
url={https://openreview.net/forum?id=UibXoy4h3u},
note={}
}
```

The Zenodo DOIs archive the code, not the paper:
[10.5281/zenodo.23417132](https://doi.org/10.5281/zenodo.23417132) is 0.4.2,
the version the paper describes, with the run records behind its results, and
[10.5281/zenodo.21619567](https://doi.org/10.5281/zenodo.21619567) collects
every release. [`CITATION.cff`](https://github.com/LD-Shell/beamfeat/blob/main/CITATION.cff)
has the same details in machine-readable form.

Later releases correct two of the paper's results, detailed on the
[Benchmarks](https://ld-shell.github.io/beamfeat/benchmarks/#reading-the-paper-today)
page: a harness bug understated featuretools, and fixing a search bug takes
the datasets where beamfeat leads both tree ensembles from five to four.

Please also cite the statistical methods behind the options you use:
[Citing beamfeat](https://ld-shell.github.io/beamfeat/citing/#the-statistical-methods)
lists which work goes with which option, with BibTeX.

## License

[MIT](https://github.com/LD-Shell/beamfeat/blob/main/LICENSE).

<!-- --8<-- [end:docs] -->
