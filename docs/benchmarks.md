---
description: "beamfeat's measured results: high-dimensional data, tecator against chemometrics, calibration, formula recovery, and comparisons with autofeat and others."
---

# Benchmarks

**All beamfeat results use the defaults unless stated otherwise.** The
known formulas, the Feynman equations and the release comparison were run on
0.11.0, whose default adds
[`exact_form`](settings.md#exact-formulas-exact_form). The other beamfeat
figures are from 0.9.0 or 0.10.0, and hold for 0.11.0 with `exact_form=False`,
which gives their fits on 1,429 of the 1,430 items of the
[release comparison](#release-comparison). The default changes compact laws of
a few inputs; on 25 fits of five datasets with 81 to 4,088 columns it gave
the same results. The
[run records](https://github.com/LD-Shell/beamfeat/tree/main/benchmarks/rerun_0.9.0)
document each study. [Reading the paper today](#reading-the-paper-today)
compares these results with the paper (TMLR 2026, beamfeat 0.4.2).

## The default's exact formulas

[`benchmarks/exact_form/`](https://github.com/LD-Shell/beamfeat/tree/main/benchmarks/exact_form)
measures `exact_form`, which is on by default for regression, against
`exact_form=False`:

| data | noise | `exact_form=False` | default |
| :-- | :-- | --: | --: |
| [246 published laws](https://github.com/LD-Shell/beamfeat/tree/main/benchmarks/exact_form/new_laws) that played no part in choosing its term lists, exact formulas | none | 8.8% | 18.1% |
| | 1% | 3.2% | 10.5% |
| | 10% | 0.3% | 6.4% |
| SRBench 2021's 130 laws, with which they were chosen, exact formulas: `max_depth=3` with fitted sines and cosines, ten seeds | none | 43.3% | 60.5% |
| | 10% | 20.3% | 49.9% |
| [the same laws](https://github.com/LD-Shell/beamfeat/tree/main/benchmarks/srbench_releases) at the default search, one seed | none | 26.9% | 60.0% |
| | 10% | 14.6% | 43.1% |

The study of the 246 laws fixed its conditions before any fit. Of its 3,690
splits, 3 lost an exact formula and 283 gained one, and the median fit took
1.38 times as long. Mean held-out R² rose by more than 0.005 on 14 of 43 PMLB
tables with at most seven inputs and on 42 of 78 with more, and fell by as much
on none. Of the 56 that rose, 47 are one series of Friedman simulations and at
least 50 are simulated data. On the 43 tables, two rules were set on the first
ten of the twenty splits; over the other ten alone, R² rose on 11 and fell on
one, by 0.07 (`556_analcatdata_apnea2`).

## When to change the defaults

These comparisons measure prediction, exact formula recovery or fit time.
See [Choosing a setting](settings.md) for examples and trade-offs.

| option | for | default → option |
| :-- | :-- | :-- |
| `sign_shift` in `fitted_ops` | a target that switches at a threshold | held-out R² 0.76–0.88 → 0.997–0.999 |
| `sin_scaled`, `cos_scaled` in `fitted_ops` | a periodic term of unknown frequency | median held-out R² on 20 Friedman #1 splits 0.796 → 0.911, median terms 11 → 15 |
| `angle_columns` | angles in radians, in laws of more than three inputs | took the search from 0 to 27 exact recoveries in 60 fits of 12 AI Feynman laws (`exact_form=False`); the default finds 29, and 30 with it |
| `categorical_columns` | columns of category codes | R² 0.0 → 0.86 and 0.88 on two sleep-apnea tables, on new rows of the same subjects; more than 0.005 higher on 7 of 20 PMLB sets, lower on 4 |
| `residual_slots=10` with `parsimony_alpha=0.05` | a weak logarithmic term beside a dominant product ratio | exact law in 0 → 33 of 60 fits |
| `parsimony_alpha=0.05` | a short equation on noisy data | median terms 9.5 → 1 at equal noise and signal levels, real-data score 0.692 → 0.673 |
| `node_penalty=0.0001, beam_penalty=0.002` | fewer equation nodes, without another data split | median nodes 69 → 46.5 on six laws, mean R² 0.00081 lower; held-out score more than 0.005 lower on 5 of 11 real datasets |
| `input_test=True` | every column in the equation tested | terms with an irrelevant column 78 of 92 → 3 of 21 at equal noise and signal levels, at a median of 5 times the fit time |
| `input_test="equation"` | a compact law among columns that may be irrelevant | equations with a junk column 20.8% → 0.8% at 10% noise; held-out R² more than 0.005 lower on 9 of 43 small PMLB tables, higher on 7 |
| `exact_form=False` | the finite-sample guarantee for every term, or least-squares constants | as the table above |
| `max_search_rows=10_000` | tables of many thousands of rows | median fit on 200,000 rows 110 → 33 s; R² 0.002 lower |

## High-dimensional data

[`benchmarks/additional_experiments/`](https://github.com/LD-Shell/beamfeat/tree/main/benchmarks/additional_experiments)
compares beamfeat with ridge, random forest and LightGBM on the raw columns of
nine datasets with 81 to 4,088 columns, over five random 75/25 splits each
(the paper's Table 6). Mean held-out R², the best in each row in bold:

| dataset | columns | ridge | random forest | LightGBM | beamfeat | formulas |
|---|---:|---:|---:|---:|---:|---:|
| tecator | 100 | 0.957 | 0.717 | 0.756 | **0.990** | 3.2 |
| geomusic | 117 | 0.805 | 0.739 | 0.739 | **0.806** | 9.6 |
| communities | 100 | **0.650** | 0.638 | 0.632 | 0.641 | 11.6 |
| riboflavin | 4,088 | **0.579** | 0.436 | 0.493 | 0.389 | 20.4 |
| eyedata | 200 | **0.479** | 0.340 | 0.031 | 0.418 | 32.2 |
| superconduct | 81 | 0.725 | **0.884** | **0.884** | 0.737 | 17.6 |
| blogfeedback | 280 | 0.379 | **0.548** | 0.535 | 0.529 | 20.4 |
| ct_slices | 384 | 0.852 | **0.981** | **0.981** | 0.690 | 10.6 |
| ujiindoorloc | 520 | 0.949 | **0.995** | 0.993 | 0.816 | 18.6 |

"formulas" is the mean number of terms in beamfeat's fitted equation.
riboflavin (53 training rows) and eyedata swing widely between splits, by up
to 0.5 and 1.0 of R². Where the paper's figures differ,
[Reading the paper today](#reading-the-paper-today) says why.

On tecator, beamfeat combines absorbance channels into ratios. On ct_slices
and ujiindoorloc, ridge does better. When hundreds of columns each carry
little signal, the screening test has low power to detect individual effects.
beamfeat beats both tree ensembles on four of the
nine datasets, and `fdr_controlled_` was true on all 45 fits.

In the paper's run, a random forest given the formulas of tecator in place
of the raw channels went from 0.739 to 0.992 on three of the five splits; on
the small datasets, tree models given the formulas did worse than ridge,
which is why ridge is the default.

Tecator also shows what a single fit does not. In the paper's stability study,
thirty fits with different seeds on one partition (the design of
`stability_report(..., resample="seeds")`) held R² at 0.989, with a standard
deviation of 0.004, while selecting 79 distinct features, counting
value-equivalent ones once, none of them in more than 8 of the 30 fits.
Adjacent channels correlate at 0.99996 on average, so many band pairs are
near-substitutes and each fit picks among them.
[One equation or one of many](guide/reading-a-fit.md#one-equation-or-one-of-many)
shows how to run the same check on other data.

### Tecator and the methods of chemometrics

On spectra, chemometrics uses partial least squares (PLS) on preprocessed
spectra, and kernel methods on derivative spectra are among the most
accurate. [`benchmarks/tecator_chemometrics/`](https://github.com/LD-Shell/beamfeat/tree/main/benchmarks/tecator_chemometrics)
fits them on the same five splits, each tuned by cross-validation on its
training rows:

| method | held-out R² | RMSE (% fat) | size |
| :-- | --: | --: | :-- |
| SVR, second-derivative spectra | 0.998 | 0.66 | all 100 channels |
| kernel ridge, second-derivative spectra | 0.997 | 0.79 | all 100 channels |
| Gaussian process, second-derivative spectra | 0.996 | 0.85 | all 100 channels |
| beamfeat, second-derivative spectra | 0.995 | 0.99 | 1 to 2 terms |
| beamfeat | 0.990 | 1.44 | 3 to 4 terms |
| PLS, after the standard normal variate | 0.971 | 2.33 | 5 to 18 components |
| PLS, derivative spectra | 0.958 | 2.89 | 12 to 20 components |
| ridge | 0.957 | 2.94 | all 100 channels |
| PLS | 0.951 | 3.14 | 17 to 18 components |

The 240 rows hold 216 distinct spectra, and 47 of the 300 test rows repeat a
training row. With the rows of each spectrum kept on one side of the split, R²
is 0.988 for beamfeat, 0.997 for beamfeat on derivative spectra, 0.963 to 0.971
for PLS and 0.998 for the kernel methods.

beamfeat's error is about half that of PLS, the field's standard (46 to 62%
of it). The kernel methods' error is about half of beamfeat's (46 to 59%),
from all 100 channels and with no formula to read; on derivative spectra
beamfeat comes close to them with one or two terms. Its formulas are mostly
ratios of differences between nearby channels, and the channels it uses most
lie at 920 to 946 nm, near the band around 930 nm usually attributed to fat.

The data's documentation defines a split of its own: samples 1 to 172 to
train, 173 to 215 to test, and two extrapolation sets, E1 (eight samples with
more fat than any training sample) and E2 (more protein). beamfeat is
averaged over five seeds:

| method | test RMSE | E1 RMSE | E2 RMSE |
| :-- | --: | --: | --: |
| kernel ridge, SVR, Gaussian process (derivative) | 0.54 to 0.55 | 2.69 to 3.76 | 0.41 to 0.44 |
| beamfeat, second-derivative spectra | 0.60 | 1.72 | 0.51 |
| beamfeat | 1.33 | 1.99 | 1.17 |
| PLS (raw, SNV, derivative) and ridge | 1.98 to 2.20 | 8.08 to 8.47 | 1.66 to 2.19 |

beamfeat had the lowest errors on E1, though eight samples make that a hint
rather than a measurement. A search without the guard against quotients
whose denominator comes near zero had an E1 error of 47.7, through a ratio
whose denominator neared zero beyond the training samples; the search now
rules such ratios out, and `predict` warns when a new row takes a feature
far beyond its training range
([New rows beyond the training data](guide/data.md#new-rows-beyond-the-training-data)).

## Selection calibration

- **Selector level**
  ([`benchmarks/selector_calibration.py`](https://github.com/LD-Shell/beamfeat/blob/main/benchmarks/selector_calibration.py)).
  On Gaussian designs over 100 trials, Benjamini–Hochberg realised
  0.046 ± 0.008, 0.084 ± 0.012 and 0.161 ± 0.016 at nominal 0.05/0.10/0.20,
  against its ceiling of `q·m₀/m` = 0.040/0.080/0.160, each within one
  standard error of it; Benjamini–Yekutieli, stricter by a harmonic factor,
  realised 0.013 ± 0.005, 0.018 ± 0.005 and 0.046 ± 0.008. Power was 1.00
  throughout. The bounds are computed from the design, and the script stops
  with an error if a bound falls below a realised rate's whole 95% interval.
- **End to end**
  ([`benchmarks/calibration_study.py`](https://github.com/LD-Shell/beamfeat/blob/main/benchmarks/calibration_study.py)).
  Search plus holdout selection at nominal FDR 0.10, on 500 rows and 6 input
  columns of which 2 carry signal through their product, with noise at 5% of
  the signal's standard deviation: no false discovery in 200 replicates, a 95%
  upper bound of 0.015 on the true rate, power 1.000 and no fallbacks. Over 60
  global-null replicates, nothing was selected.
- **Pure noise**
  ([`benchmarks/selector_calibration.py`](https://github.com/LD-Shell/beamfeat/blob/main/benchmarks/selector_calibration.py)).
  Over 100 global-null pipelines, where every selection is false by
  construction, BH returned features in 7 trials and BY in 1: false
  discovery proportions of 0.07 and 0.01, both under the nominal 0.10. On
  the same 100 datasets, BY's one selecting trial is among BH's seven, and
  an exact paired test rejects equal rates (p = 0.03). BY, valid under any
  dependence, is the default. The paper reports 6 and 1.
- **The conditional re-test**
  ([`benchmarks/conditional_hc3/`](https://github.com/LD-Shell/beamfeat/tree/main/benchmarks/conditional_hc3)).
  On 138 cells of fixed terms, 2,000 data sets each, at q = 0.1. With three
  null terms and Student-t errors whose scale grows with one of them, the
  re-test rejected at least one null in 10.4% and 10.0% of data sets on 45
  and 150 rows with Benjamini–Hochberg. With Gaussian errors no cell's rate
  exceeded 0.1 by more than two standard errors. The
  [guarantees page](guarantees.md#parsimony-within-the-screened-set) gives
  the power this costs.

The [guarantees page](guarantees.md) states what each procedure guarantees and
under which assumptions.

## Formula recovery

- **Known formulas**
  ([`benchmarks/run_benchmarks.py`](https://github.com/LD-Shell/beamfeat/blob/main/benchmarks/run_benchmarks.py),
  one 70/30 split per dataset). Mean R² over the ten core-suite problems, and recovery of
  the generating columns over the ten synthetic problems that declare them;
  the two sets differ by one dataset each. beamfeat: mean R² 0.9994, fits of
  about 0.3 s, 10/10 recovered. LightGBM 0.9798, ridge 0.8442; in the paper's
  run, autofeat 0.9970, at about 12 s a fit, with 8/10 recovered. On the
  purely linear problem, where feature construction has nothing to add, ridge
  ties beamfeat.
- **Feynman equations**
  ([`benchmarks/feynman_panel.py`](https://github.com/LD-Shell/beamfeat/blob/main/benchmarks/feynman_panel.py),
  12 physics laws, 0.1% noise). All 12 are solved at the SRBench criterion
  and printed in the law's form, at about 0.6 s per equation. Constants inside
  expressions find the Gaussian as `exp(-0.5*(x0)^2)` and relativistic velocity
  addition as `(x0 + x1)/((x0*x1) + 1)`. Two laws are beyond the search's depth
  and come from the whole equations: a weighted mean, as two fractions over one
  denominator, and a distance, `sqrt((x0 - x1)^2 + (x2 - x3)^2)`. The paper
  solved 10, with the exact form on 8 of 9.
- **SRBench 2021's ground-truth problems**
  ([`benchmarks/srbench_2021_gt/`](https://github.com/LD-Shell/beamfeat/tree/main/benchmarks/srbench_2021_gt)).
  SRBench 2021's protocol, run on its 130 Feynman and Strogatz datasets at
  all ten of its seeds with one fixed setting (`max_depth=3` with the fitted
  sine and cosine, and `exact_form=False`) and set beside the results SRBench
  published for its 14 methods; SRBench itself has not run beamfeat. The exact
  formula was
  found on 43.3% of laws at noise 0, second to AI Feynman's 52.6%; on 42.6%
  and 40.6% at noise 0.001 and 0.01, ahead of every published method at all
  ten seeds (the best reached 31.9% and 20.0%); and on 20.3% at noise 0.1,
  level with DSR (16.6%) and gplearn (15.8%) within the 95% intervals. On R²
  above 0.999, two to six published methods are ahead. With `exact_form` on,
  the four rates are 60.5%, 57.8%, 54.8% and 49.9%; its term lists were chosen
  with these laws in view, so they are not a fair comparison with the published
  methods.
  [`benchmarks/srbench_releases/`](https://github.com/LD-Shell/beamfeat/tree/main/benchmarks/srbench_releases)
  sets 0.9.0, 0.10.0 and 0.11.0 side by side, on these laws and on the 122
  black-box datasets, where 0.11.0's median R² is 0.761 against 0.537. The
  median over ten splits rose by more than 0.005 on 54 datasets and fell by as
  much on none; at least 51 of the 54 are simulated data.
- **Heavy-tailed noise** (Student t(2), infinite variance). The exact formula
  is recovered, at R² 0.956 against LightGBM's 0.866. The permutation test of
  independence is distribution-free, so heavy tails do not affect its validity;
  the test of a whole equation's terms has no such protection.

## Distractors and false features

![False features returned on the distractor stress suite](https://raw.githubusercontent.com/LD-Shell/beamfeat/main/paper/figures/fig_false_feature_rate.png)

*Signal hidden among ten distractor columns, in the paper's run. A false
feature is a returned formula touching only irrelevant ones; the count is
over the five stress datasets that declare which columns their formula uses.
Regenerate with `python`
[`benchmarks/make_figures.py`](https://github.com/LD-Shell/beamfeat/blob/main/benchmarks/make_figures.py),
which writes six other figures alongside it.*

- **Stress suite** (signal among ten distractor columns). beamfeat's
  false-feature rate, the share of returned formulas that touch only
  irrelevant columns, is 0.000 at noise levels from 5% to 50% of the signal
  scale and at n as small as 120, with the formula recovered and
  `fdr_controlled_` true throughout. In the paper's run, autofeat recovers
  the formula as often but returns distractor-only features on 2 of the 5
  scoreable datasets. The comparison is a count rather than a mean, since a
  mean over five datasets carries a standard error of about 0.15, and
  autofeat's output varies between processes.
- **OpenFE** on the same suite (its features feeding LightGBM, after shimming
  a removed scikit-learn parameter): a false-feature rate of 0.000 as well,
  but 0/5 formulas recovered and a lower R² on all five. It optimises a tree
  model's lift rather than equations.
- **Selection alone** (knockpy on the raw columns, with the modified-FDR
  offset, the only satisfiable configuration at these dimensionalities): 0/15
  formulas recovered, a core-suite R² at the ridge level (0.845), and
  distractor-only features on 2 of the 5 scoreable stress datasets. The
  difference from beamfeat is the construction step and the holdout.

## Real datasets

Seven datasets, numeric columns only, one 70/30 split each. beamfeat is level
with LightGBM on mpg (0.853 for both) and on diamonds (0.880 against
0.877, with two features), and ahead of ridge on both. On tips, gradient
boosting overfits (0.407) and ridge does best (0.492), with beamfeat between
(0.472). beamfeat trails LightGBM on penguins (0.760 against 0.795), breast
cancer (accuracy 0.959 against 0.982) and California housing (0.668 against
0.843, where the signal is spatial), and ridge on diabetes (0.370 against
0.402), where there is no nonlinear structure to find. On one split, gaps of
a hundredth are within the spread between splits.

## Known limits

- **Piecewise targets** suit trees: on a threshold problem, LightGBM reaches
  0.998 and beamfeat 0.902. When a tree model beats beamfeat by a wide margin,
  the signal is likely piecewise rather than algebraic. Adding `sign_shift`
  to `fitted_ops` builds the switch itself: over the release comparison's
  five splits it raises beamfeat's mean from 0.90 to 0.999
  ([release comparison](https://github.com/LD-Shell/beamfeat/blob/main/benchmarks/release_comparison/REPORT.md)).
  In the paper's run OpenFE also records 0.998, but bit-identically to raw
  LightGBM and from a feature touching only an irrelevant column, so the
  result belongs to its tree model.
- **Laws whose parts do not correlate with the target**
  ([`benchmarks/search_stress/`](https://github.com/LD-Shell/beamfeat/tree/main/benchmarks/search_stress)).
  With centred inputs, the parts of `x0*x1*x2`, and of `x0*x1` among
  hundreds of columns, do not correlate with the target, so a search that
  ranks candidates by their score alone drops them before it combines them:
  with fitted constants and magnitude slots off, on inputs uniform on
  (-1, 1), it recovers `x0*x1*x2` in 0.76, 0.22 and 0.12 of fits with 20,
  100 and 300 columns.
  The magnitude slots, on by default for regression, propose such parts
  anyway. At the defaults, in the grid's 48 cells with up to 1,000 columns,
  every law is recovered in every fit outside two cells: the sum
  `x0*x1 + x2` among 300 centred columns on 500 rows, in 0.88 of fits, and
  `x0*x1` among 300 columns, where one fit printed `exp(0.018*(x0 * x1))`,
  nearly linear in the product. No fit printed a term built only from
  unrelated columns
  ([guide](guide/search.md#laws-whose-parts-the-score-cannot-see)).
- **Friedman #1**
  ([`benchmarks/friedman_decomposition.py`](https://github.com/LD-Shell/beamfeat/blob/main/benchmarks/friedman_decomposition.py)).
  Over six draws with `exact_form=False`, a representation oracle reaches
  0.960 ± 0.003, a fit on the terms a marginal screen admits 0.874 ± 0.006, and
  the pipeline 0.798 ± 0.009.
  About 0.086 is lost to what marginal screening cannot see: the centred
  quadratic term is nearly uncorrelated with the target on its own, so a
  marginal screen has almost no power to reject its null. The other 0.076 is
  lost in the search. The default, whose whole equations are tested term
  given term, reaches 0.854 ± 0.025. The
  [guarantees page](guarantees.md#permutation-selector-default) explains the
  marginal null.
- **New rows beyond the training data**
  ([`benchmarks/extrapolation_warning/`](https://github.com/LD-Shell/beamfeat/tree/main/benchmarks/extrapolation_warning)).
  A formula can behave unlike anything the fit saw outside its training
  range. On the held-out rows of the suite's 24 regression datasets and the
  five high-dimensional ones, 118,660 rows, `ExtrapolationWarning` flagged
  13. Six of them had an error above three times the fit's root mean
  squared error on rows inside the range
  ([guide](guide/data.md#new-rows-beyond-the-training-data)).

## Independent comparison

[`benchmarks/independent/`](https://github.com/LD-Shell/beamfeat/tree/main/benchmarks/independent)
holds the paper's 360-fit study (nine datasets, eight methods, five splits,
average ranks and a Friedman test) with its harness, pinned environment,
data, and a notebook that reproduces the analysis. Mean held-out R²: random
forest 0.810, beamfeat 0.803, LightGBM 0.798, OpenFE 0.736, ridge 0.704,
featuretools −2.478 (0.461 with
[its missing cells filled correctly](#two-bugs-fixed-in-050)) and autofeat
−1.561. The worst of each method's 45 fits:
beamfeat 0.355, autofeat −103.2 and featuretools −57.3 (−12.9 corrected); no
beamfeat fit fell
below zero. beamfeat ran at about 60 times autofeat's speed, and
`fdr_controlled_` was true on 45 of 45 fits. The five splits of a dataset
overlap, so the comparison rests on nine datasets, not on 45 results. Red wine
repeats many rows: 462 of its 2,000 test rows equal a training row. The current
release's mean on the study is under [three settings](#three-settings).

[`PROVENANCE.md`](https://github.com/LD-Shell/beamfeat/blob/main/benchmarks/independent/PROVENANCE.md)
records what reproduces and what does not. beamfeat's selections reproduce
bit-identically, though the fitted model's cross-validated penalty can flip
on marginal problems. autofeat takes no `random_state`: six runs on one
identical split, each in a fresh process, ranged from +0.952 to −109.8. It
seeds NumPy itself, but the order in which it goes through feature names
changes from process to process.

## Relationship to autofeat

beamfeat's design began from a code review of
[autofeat](https://github.com/cod3licious/autofeat)
([Horn et al., 2019](https://doi.org/10.1007/978-3-030-43823-4_10)). It keeps
autofeat's central idea, compact symbolic features feeding a linear model,
and replaces exhaustive expansion with beam search, noise-threshold selection
with FDR-controlled procedures, and upper-pinned dependencies with tested
floors. The generate-then-filter design has a direct precedent in
[tsfresh](https://github.com/blue-yonder/tsfresh)
([Christ et al., 2018](https://doi.org/10.1016/j.neucom.2018.03.067)), which
filters mass-generated time-series features under Benjamini–Yekutieli
control; beamfeat applies it to symbolic expressions on tabular columns.
[Migrating from autofeat](migrating-from-autofeat.md) maps one API onto the
other.

## Three settings

[`benchmarks/three_settings/`](https://github.com/LD-Shell/beamfeat/tree/main/benchmarks/three_settings)
fits the default, `parsimony_alpha=0.05`, `input_test=True` and both together
on the same data: a noise sweep on `y = x0/x1` among unrelated columns, the
release comparison's datasets and splits, and the paper's own studies with
their own settings. [Choosing a setting](settings.md) summarises it.
In short, at noise as large as the signal the default printed a median of 9.5
terms, most of them reading an unrelated column, and `parsimony_alpha`
printed the one true term in every fit; on the 12 real datasets the default
had the best mean held-out score (0.692, against 0.673 with
`parsimony_alpha` and 0.678 with `input_test`). At the paper's settings the
comparison study's mean R² is 0.813 at the default, 0.796 with
`parsimony_alpha` and 0.802 with `input_test`, against the paper's 0.803.

## Release comparison

[`benchmarks/release_comparison/`](https://github.com/LD-Shell/beamfeat/tree/main/benchmarks/release_comparison)
runs the same benchmarks, data, splits and seeds through eleven releases, from
0.4.2, the paper's, to 0.11.0, on one software stack: about 50,000 fits. The
paper's release against the current one, at their defaults:

| measure | 0.4.2 (the paper's) | 0.11.0 |
| :-- | --: | --: |
| Feynman panel, fits solved of 60 | 47 | 60 |
| search stress laws, exact recovery | 0.883 | 1.000 |
| riders at signal to noise 1 (conditional FDR) | 0.736 | 0.723 |
| 7 real datasets, mean held-out score | 0.725 | 0.726 |
| fit time, relative to 0.4.2, 67 datasets | 1 | 0.9 |
| peak fit memory, relative to 0.4.2 | 1 | 0.2 |

The [report](https://github.com/LD-Shell/beamfeat/blob/main/benchmarks/release_comparison/REPORT.md)
has the releases in between, and measures each option against its release's
default.
[`benchmarks/speed_by_dataset/`](https://github.com/LD-Shell/beamfeat/tree/main/benchmarks/speed_by_dataset)
has the fit time of each release on every dataset. A default fit of
0.11.0 takes 1.09 times 0.10.0's time over 70 benchmark configurations: 1.16
times with up to four inputs, and 0.90 times with 81 or more. Over the 54 at the
default depth and width it is 1.11 times.

## Test suite

The tests include scikit-learn's full estimator-conformance checks.
CI enforces a 90% statement coverage floor.

<a id="corrections-since-the-paper"></a>

## Reading the paper today

The paper describes release 0.4.2, archived with its run records at
[10.5281/zenodo.23417132](https://doi.org/10.5281/zenodo.23417132). Some of
its numbers differ from what later releases give, for four reasons: two
bugs, figures from runs made under an earlier release, later changes to the
search, and speed. The archived records are kept as they were run.

### Two bugs, fixed in 0.5.0

- **Comparison harness.** The harness filled non-finite test cells of the
  constructed features with 0, while the training cells got the training
  median. This understated featuretools, whose ratio features divide by
  columns that contain zeros. With the training medians on both, featuretools
  has a mean R² of about 0.461 rather than −2.478 in the independent
  comparison, a worst fit of −12.882 rather than −57.320, and one fit below
  zero rather than six. Every other method's row, and every conclusion about
  beamfeat, is unaffected
  ([`PROVENANCE.md`](https://github.com/LD-Shell/beamfeat/blob/main/benchmarks/independent/PROVENANCE.md#non-finite-test-cells)).
- **Search.** When `max_candidates_per_depth` bound at depth 1, the first
  round proposed parents in column order, so from about 258 inputs, pairs
  among the last columns were never proposed. The first round now proposes
  the inputs in order of their score, as documented. The paper's
  high-dimensional figures for riboflavin (0.544), ct_slices (0.687) and
  ujiindoorloc (0.812) depended on which columns came first in the file, and
  beamfeat led both tree ensembles on five of the nine datasets there rather
  than four.

### Figures from runs made under an earlier release

These are not bugs. The method is the one the paper describes, but the
release that produced the figure is not the one it names:

- **riboflavin**, in the high-dimensional study: the archived run was made
  with an earlier version, and 0.4.4 gives 0.523 there.
- **mpg and tips**, in the real-data comparison. The paper says beamfeat
  leads on both (0.864 on mpg against LightGBM's 0.853), from a run made
  under 0.2.0. 0.4.2 gives 0.845 on mpg and 0.472 on tips, behind LightGBM's
  0.853 and ridge's 0.492.
- **The independent comparison.** Its archived run predates 0.3.0, when the
  internal ridge penalty was fixed at `alpha=1`. Rerun with 0.4.2,
  `beamfeat_ridge` matches 37 of the 45 archived fits to four decimals, with a
  mean of 0.8034 against 0.8033
  ([`PROVENANCE.md`](https://github.com/LD-Shell/beamfeat/blob/main/benchmarks/independent/PROVENANCE.md#what-reproduces)).
- **threshold_step**, in `run_benchmarks.py`'s robustness results, which
  were regenerated under 0.3.0. The paper quotes beamfeat's held-out R² there
  as 0.808, and 0.4.2 with the script's own settings gives 0.843. It
  reproduces the script's other 19 datasets and the Feynman panel exactly,
  and the five other robustness datasets to within 0.003 with the same number
  of terms
  ([release comparison](https://github.com/LD-Shell/beamfeat/blob/main/benchmarks/release_comparison/PROVENANCE.md#against-the-papers-numbers)).
  That check cannot tell whether the release or the software environment
  causes the difference.

### Later changes to the search

Constants inside expressions, magnitude slots and the guard against
quotients whose denominator comes near zero came after the paper. They find
the Gaussian and relativistic velocity addition in the Feynman panel, recover
laws whose parts do not correlate with the target, raise Friedman #1 from
the paper's 0.745 to 0.770 on its split (0.877 with `exact_form`, the
default), and raise blogfeedback, in the
high-dimensional study, from the paper's 0.415 to 0.529: with constants
inside expressions and magnitude slots both off, its first two splits give
the paper's 0.349 and 0.354 again, and with constants alone 0.583 and 0.463.
The [changelog](changelog.md) lists every change.

### Speed and memory

The paper's timings and memory figures describe 0.4.2. Over the eight timing
items of the
[release comparison](https://github.com/LD-Shell/beamfeat/blob/main/benchmarks/release_comparison/REPORT.md),
0.11.0 fits in about 0.6 of 0.4.2's time with a fifth of its memory.
