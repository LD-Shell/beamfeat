<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/LD-Shell/beamfeat/main/logo/svg/beamfeat-logo-dark.svg">
    <img alt="beamfeat" src="https://raw.githubusercontent.com/LD-Shell/beamfeat/main/logo/svg/beamfeat-logo.svg" width="300">
  </picture>
</h1>

<!-- --8<-- [start:docs] -->
[![CI](https://github.com/LD-Shell/beamfeat/actions/workflows/ci.yml/badge.svg)](https://github.com/LD-Shell/beamfeat/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/beamfeat)](https://pypi.org/project/beamfeat/)
[![conda-forge](https://img.shields.io/conda/vn/conda-forge/beamfeat)](https://anaconda.org/conda-forge/beamfeat)
[![TMLR](https://img.shields.io/badge/TMLR-2026-blue)](https://openreview.net/forum?id=UibXoy4h3u)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21619567.svg)](https://doi.org/10.5281/zenodo.21619567)

beamfeat finds short, readable equations in tabular data. It builds formulas
from your columns, such as `(V / R) * V`, tests each on rows the search never
saw, and keeps those that pass, with a stated false-discovery-rate guarantee.
It is a scikit-learn estimator in pure Python, described in a
[TMLR 2026 paper](https://openreview.net/forum?id=UibXoy4h3u).

## Quickstart

```bash
pip install beamfeat pandas
# or
conda install -c conda-forge beamfeat pandas
```

Electrical power is `V**2 / R`. Here it is measured with noise, in a table
with two columns that play no part in it:

```python
import numpy as np
import pandas as pd
from beamfeat import BeamFeatRegressor

rng = np.random.default_rng(0)
df = pd.DataFrame({
    "V": rng.uniform(1, 10, 400),
    "R": rng.uniform(1, 5, 400),
    "temp": rng.normal(25, 2, 400),
    "humidity": rng.uniform(0, 1, 400),
})
power = df["V"]**2 / df["R"] + rng.normal(0, 0.25, 400)

model = BeamFeatRegressor(random_state=0).fit(df, power)
print(model.equation())
print(model.fdr_controlled_, "|", model.fdr_scope_)
```

```text
y = ((V / R) * V)   [1 of 51 certified terms; parsimony=None prints every term it certifies]
True | screened set
```

The equation is the law, without `temp` or `humidity`, and `model.predict`
evaluates it on new rows. The second line says that the guarantee holds, and
that it covers the 51 formulas whose nulls were rejected, several of them the
same law written another way, from which the equation was chosen.

`latex()` typesets the equation and simplifies each formula. It needs SymPy
(`pip install "beamfeat[display]"`, or `conda install -c conda-forge sympy`):

```python
print(model.latex(note=False))
```

```text
y = \frac{V^{2}}{R}
```

```math
y = \frac{V^{2}}{R}
```

pandas is optional: with a NumPy array, the columns are named `x0`, `x1` and
so on.

## Start here

- **You have measurements and want an equation.** Follow
  [Getting started](https://ld-shell.github.io/beamfeat/notebooks/01_getting_started/), then
  [give the columns units](https://ld-shell.github.io/beamfeat/guide/search/#dimensional-analysis)
  so that dimensionally invalid formulas are never built.
- **You have an equation from PySR, Operon, gplearn or PySINDy.**
  [Screen it](https://ld-shell.github.io/beamfeat/guide/other-tools/) term by
  term on rows the tool never saw.
- **You want features for a scikit-learn pipeline, or use autofeat.** See
  [Migrating from autofeat](https://ld-shell.github.io/beamfeat/migrating-from-autofeat/).

[Build your script](https://ld-shell.github.io/beamfeat/build-your-script/)
writes the code for your task and data.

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

The 240 rows hold 216 distinct spectra, so 47 of the 300 test rows repeat a
training row. With the rows of each spectrum kept on one side, beamfeat's R² is
0.988 and its error 56 to 63% of that of partial least squares.

The accuracy is stable from split to split; which ratios are picked is not.
Neighbouring channels correlate at 0.99996 on average, so many ratios are
nearly interchangeable, and each split settles on its own. `stability_report`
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

## What you get

- **Readable formulas.** `equation()` prints the fitted model in your column
  names, `formulas()` lists its features, and `equations()` gives one equation
  per number of terms, with the R² each term adds.
- **A guarantee code can check.** `fdr_controlled_` says whether the features
  carry the guarantee, and `fdr_scope_` whether it covers the printed equation
  or the larger certified set the equation was drawn from.
- **Units.** Give the columns units, as strings such as `"kg"` or as pint
  quantities, and dimensionally invalid expressions are never built.
- **Exact laws.** For regression the default also tries whole equations from
  short lists of terms, and gives each constant the simplest value the data
  allow, so a compact law such as `3*x - x**2 - 2*x*y` can print as itself
  ([`exact_form`](https://ld-shell.github.io/beamfeat/settings/#exact-formulas-exact_form)).
- **Fitted constants.** Expressions can carry one constant fitted inside them,
  such as `exp(a*x)` and `1/(x + a)`.
- **LaTeX and SymPy.** `latex()` typesets the equation, and `to_sympy()` hands
  the features to SymPy, and from there to NumPy, JAX or PyTorch.
- **Another tool's equation, screened.** `screen_equation` tests each term on
  held-out rows and keeps those whose null is rejected, at the same false
  discovery rate.
- **Care with new data.** `predict` warns when a row takes a feature far beyond
  its training range; `extrapolation` can instead raise, mask the row or clip
  to known limits. `domain_report` shows where the fitted terms are defined
  and how close the data come to a pole.

## When to change a setting

Start with the defaults, which aim at prediction. On noisy data they can print
extra terms.

| What you see or have | Try |
| :-- | :-- |
| Too many terms in the equation | [`parsimony_alpha=0.05`](https://ld-shell.github.io/beamfeat/settings/#a-short-equation-parsimony_alpha005) |
| Terms that are too long | [`node_penalty=0.0001, beam_penalty=0.002`](https://ld-shell.github.io/beamfeat/settings/#shorter-equations-with-size-costs) |
| An unrelated column inside a formula | [`input_test=True`](https://ld-shell.github.io/beamfeat/settings/#every-column-tested-input_testtrue), or [`input_test="equation"`](https://ld-shell.github.io/beamfeat/settings/#the-whole-equation-tested-input_testequation) for regression |
| A slow fit on many thousands of rows | [`max_search_rows=10_000`](https://ld-shell.github.io/beamfeat/settings/#tall-data-max_search_rows) |
| A weak term missing beside a dominant one | [`residual_slots=10, parsimony_alpha=0.05`](https://ld-shell.github.io/beamfeat/settings/#a-law-with-a-weak-term-residual_slots10) |
| Angles, in radians | [`angle_columns=[...]`](https://ld-shell.github.io/beamfeat/settings/#a-law-with-an-angle-angle_columns) |
| Numbers that are category codes | [`categorical_columns=[...]`](https://ld-shell.github.io/beamfeat/settings/#category-codes-categorical_columns) |
| Constants you want as fitted, not rounded, or the finite-sample guarantee for every term | [`exact_form=False`](https://ld-shell.github.io/beamfeat/settings/#exact-formulas-exact_form) |
| Doubt that every term is needed | [`model.fit_report(X_new, y_new)`](https://ld-shell.github.io/beamfeat/guide/reading-a-fit/#check-the-equation-on-new-rows-fit_report) |
| Doubt that the equation is the only good one | [`stability_report`](https://ld-shell.github.io/beamfeat/guide/reading-a-fit/#one-equation-or-one-of-many) |

Most have a cost in accuracy or time;
[Choosing a setting](https://ld-shell.github.io/beamfeat/settings/) has the
measurements, and says
[when beamfeat is the wrong tool](https://ld-shell.github.io/beamfeat/settings/#when-beamfeat-is-the-wrong-tool).

## The guarantee

The search runs on half of the training rows. On the other half, each formula
it returns is tested against the null hypothesis that it is independent of
the target, with a permutation test. For regression the default also fits one
whole equation from short lists of terms, and tests whether each of its terms
adds anything linear given the others. One Benjamini–Yekutieli correction
covers both groups. The formulas whose nulls are rejected are the certified
set, and the correction aims to keep false discoveries to at most 10% of them
(`target_fdr`), as an average over repeated fits.

- **The first test is exact and the second approximate.** With
  `exact_form=False` only the first is used, and the 10% then holds at any
  number of independent rows. The second is exact only as rows grow: on 200
  rows whose outcome hung on an event in 1% of them, the default's false
  discoveries averaged 31% of its rejections.
- **The guarantee covers the certified set,** of which the printed equation is
  by default a compact subset.
- **The two nulls differ.** A formula tested on its own is a false discovery
  only when it is independent of the target, so `(x0*x1)/(x1 + x8)` is a true
  one when `y = x0*x1`, however unrelated `x8` is; `input_test=True` tests each
  column inside each formula.

If no null is rejected, the model uses no formulas and warns.
[Statistical guarantees](https://ld-shell.github.io/beamfeat/guarantees/)
gives each procedure's assumptions and what was measured.

## Documentation

- [Quickstart](https://ld-shell.github.io/beamfeat/quickstart/): a first fit
  and how to read it.
- [Build your script](https://ld-shell.github.io/beamfeat/build-your-script/):
  choose your task, your data and what you want out, and copy a script that
  does it.
- [Choosing a setting](https://ld-shell.github.io/beamfeat/settings/): size costs, stopping rules and column tests.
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
- [API reference](https://ld-shell.github.io/beamfeat/api/).
- [Changelog](https://ld-shell.github.io/beamfeat/changelog/): what is new in
  each release, with the headline measurement behind each change.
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
