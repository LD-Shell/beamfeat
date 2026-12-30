# Changelog

Notable changes to `beamfeat`. Format follows
[Keep a Changelog](https://keepachangelog.com/); versions follow
[Semantic Versioning](https://semver.org/). Each change gives its headline
measurement; the full study is in the `benchmarks/` folder it names.

## [0.11.0] - unreleased

`BeamFeatRegressor` now aims to print a compact law exactly, by a new setting,
`exact_form`, that is on by default. With `exact_form=False` the fits are
0.10.0's on 1,424 of the 1,425 regression items of
`benchmarks/release_comparison/`; the other, a split of penguins, changes with
the fix for units below. The default's are 0.10.0's on its five classification
items. Classifiers
no longer depend on what the classes are called, and those of three classes or
more are more accurate for it.

### Changed

- **The default regression fit adds two steps** (`exact_form="auto"`). It
  also fits whole equations, from short fixed lists of terms, on the search
  rows, and tests each term given the others on the selection rows, in one
  correction with the search's candidates: this finds laws whose terms matter
  only together, such as `3*x - x**2 - 2*x*y`, and fractions such as
  `(x + y)/(1 + x*y)`. It then gives each coefficient, and the intercept, the
  simplest value within its error. On 246 published laws that played no part
  in choosing the lists, exact formulas rose from 8.8% to 18.1% without noise
  and from 0.3% to 6.4% at 10% noise, at a median of 1.38 times the fit time
  (`benchmarks/exact_form/new_laws/`). On 43 PMLB datasets with at most seven
  inputs, mean held-out R² rose by more than 0.005 on 14 and fell by as much
  on none; of 78 datasets with more inputs, it rose on 42 and fell on none. Of
  the 56 that rose, at least 50 are simulated data.
- **Whole equations are tried on the relevant inputs first.** Their lists
  shorten as inputs are added, so unrelated columns could hide a law of two or
  three. A quick smooth fit now picks the inputs the target depends on, among
  any number of columns. With 20 extra columns, one of them correlated with a
  true input, beside 45 published formulas, equations of the right form rose from 18.5% to 42.2%, and from
  14.8% to 32.6% at 10% noise, and none was lost
  (`benchmarks/exact_form/relevant_inputs/`).
- **They respect `angle_columns`.** Where it names the angles, the lists take
  sines and cosines of those columns only, and with four relevant inputs as
  well as with fewer.
- **The default's guarantee is approximate for a whole equation's terms.** The
  test of a term given the others is exact only as rows grow; the search's
  candidates keep the finite-sample test. In 600 replicates of each of four
  designs with constant normal noise the false discovery rate was at most 2.3%
  with the new steps and 2.8% without, at a nominal 10%
  (`benchmarks/exact_form/`). It can fail where few rows carry the evidence:
  on 200 rows of an outcome driven by an event in 1% of them, false
  discoveries were on average 31% of the screen's rejections, all by that
  test, and none with `exact_form=False`, which leaves the whole equations out
  (`benchmarks/conditional_test/`).
- **Most fits take slightly longer, and wide ones less time.** Over 70
  benchmark configurations a default fit took 1.09 times 0.10.0's time: 1.16 times with up to
  four inputs, 0.03 seconds more at the median, and 0.90 times with 81 or
  more (`benchmarks/speed_by_dataset/`).
- **`fdr_scope_` has a new value, `"re-tested terms"`**, after a re-test with
  `certify_test="conditional"` that dropped a term: the terms kept were tested
  in the longer equation, not in the one printed. It was `"printed equation"`.
- The progress messages say that the FDR is approximately controlled when a
  conditional test took part.
- **The names of the classes play no part in a classifier.** With three
  classes or more the search and the forward step treated class numbers as
  quantities. They now use one 0/1 indicator column per class. On 37 PMLB
  tables that played no part in the choice, accuracy rose from 72.4% to 76.1%,
  by more than a point on 27 and falling by as much on 2 (`nursery` by 5.0);
  equations are longer, 25.7 terms instead of 17.2. With two classes the names
  had decided ties between candidates; accuracy is unchanged
  (`benchmarks/class_names/`).
- `input_test="equation"` gives the same results faster on thousands of rows,
  with `exact_form=False`: 43 to 15 seconds on California housing, and 1.4 to
  1.5 times faster on Friedman #1 with 3,000 and 10,000 rows
  (`benchmarks/speed_by_dataset/`).
- `equation()` and `latex()` write a term whose coefficient is exactly 1
  without it, and leave out an intercept of 0.

### Added

- `BeamFeatRegressor(exact_form=...)`: `"auto"`, the default, leaves both
  steps out where another setting has no place for them, such as
  `parsimony=None` or `input_test=True`, or asks the search for less than the
  default does; `True` raises instead in the first case and runs in the
  second; `False` turns them off. `whole_equation_used_` says whether the whole
  equation was the one kept, and `selection_report_` lists, under `"given"`,
  the terms each of its terms was tested given.
- `input_test="equation"` with `exact_form` tests the columns of both
  equations, in one correction. On SRBench's ground-truth laws with three
  junk columns added and 10% noise, equations that read a junk column fell
  from 33.8% to 0.8%, and exact formulas rose from 10.8% to 46.2%. On small
  tables the input test can cost accuracy: held-out R² fell by more than 0.005
  on 7 of 43, on one of them by 17.6 for a single test row outside the
  training range, and rose on 21, against `exact_form=False`.
- `fit_report(X_new, y_new)`, on the regressor and the classifier, gathers the
  evidence for a fit in one record that prints as text and exports with
  `to_dict()`. On rows the fit never saw it scores the equation, tests each
  term again, and for regression gives 95% intervals for the coefficients:
  in simulations they covered 94 to 99% of the time
  (`benchmarks/fit_report/`). When a row equals one of the fit's in every input
  and the target, no term is tested, unless `independent=True` says that the
  rows are new observations. A term that few rows determine is marked, since
  its test can reject too often.
- `stability_report(cv=..., groups=...)` takes any scikit-learn splitter, so an
  equation can be scored on groups it never saw or on later rows only.
- `selection_report_` names each formula's test under `"test"`, and
  `constants_rounded_` says whether `exact_form` gave a constant a simpler value.
- `screen_equation(test="conditional")` tests each term given the equation's
  other terms, for an equation whose terms cancel one another. On
  `3*x0 - x0**2 - 2*x0*x1` with noise it kept all three terms in 1,198 of 1,200
  runs, where the default, `"marginal"`, did in 3 to 6%
  (`benchmarks/screen_conditional/`). It and `fit_report` allow for terms that few
  rows determine. On 50 rows, at a nominal 5%, that gives 4.9% false rejections
  for a heavy-tailed term, against 15.9% by the permutations alone, but still
  10.1%, against 15.0%, for one nonzero on a tenth of the rows under skewed noise
  (`benchmarks/conditional_test/`). A term it cannot test, such as a copy of the
  others, is listed under `untestable`.

### Fixed

- The test of a term given the others counts permutations that fit equally
  well as ties whatever the target's scale, rejects nothing on a constant
  target, and gives p = 1 to a term that rests on a single row.
- Permutations that tie with the observed statistic count as ties in every
  test, whatever the rounding of their sums, in classification too. A rare
  0/1 column tested against a rare 0/1 outcome could get too small a p-value.
- Fixed-X knockoffs use the design's own Gram matrix. A small ridge on it had
  broken the identities their guarantee rests on.
- A column of large offset and small spread, such as a time in seconds since
  1970, is no longer lost by the forward step, by `input_test="equation"` or by
  the test of a term given the others.
- When `input_test` removes certified terms, the warnings and `equations()` no
  longer say that the whole screened set was kept. `fit_report()` and the
  warning tell an input whose null was not rejected from one that
  `input_test="equation"` did not test (`inputs_not_tested`).
- The forward step no longer loses an input because of its units. Least squares
  had dropped a column of numbers some 10¹³ times smaller than another's: of
  two inputs so scaled, one was lost and R² fell from 1.0 to 0.6. When a
  direction is lost, the fit is now solved on standardised columns as well. A
  fit that loses none is the same as before, to the last bit. Small tables in
  SI units can move either way: over five splits of SRBench 2025's
  `first_principles_newton`, 30 rows, median R² fell from 0.993 to 0.953.
- `fdr_controlled_` is `False` after a knockoff screen for classes, whose
  selection is heuristic, as its warning already said.
- A column whose variance is beyond float64, with values near 10¹⁵⁴ or 10⁻¹⁷⁰,
  is left out with a warning. It had been lost without one, or had made the
  fit fail.
- `selection_report_` marks as `kept` only the features the fit returns. A term
  dropped after the screen, because its variance over all the training rows is
  out of range, had stayed marked.
- `stability_report` leaves a split unscored when `extrapolation="mask"` or
  `"raise"` refuses one of its test rows. It had stopped with an error.
- Two columns of one name are refused. `screen_equation`, `equation()` and the
  exports keep columns apart whose names are also those of functions or of
  other columns.
- `score` gives R² for targets whose squares leave the range of float64, and
  `equation()` keeps a constant beyond it.
- Models saved by 0.10.0 can still print, predict and report after loading.

### Benchmarks

- `exact_form/`: the setting, and each of its steps, on SRBench's ground-truth
  problems, the same laws with junk columns, PMLB regression datasets and
  simulated designs; `exact_form/new_laws/`: the study that decided the
  default, on published laws that played no part in choosing its lists;
  `exact_form/relevant_inputs/`: the choice of the inputs tried first.
- `srbench_releases/`: 0.9.0, 0.10.0 and 0.11.0 on SRBench's ground-truth and
  black-box panels. On the 122 black-box datasets the median R² rose from 0.537
  to 0.761; at least 51 of the 54 that gained by more than 0.005 are simulated.
- `speed_by_dataset/`: fit time and held-out R² of eight releases on 70
  configurations, the datasets of the paper's and the package's studies, high-dimensional and
  adversarial ones included.
- `class_names/`: classifiers on 87 PMLB tables and three of scikit-learn's under three namings of the
  classes. `conditional_test/`: the level of the test of a term given the
  others, on 50 to 1,000 rows, with two designs where it fails. `fit_report/`: the coverage of its intervals
  and the errors of its tests. `screen_conditional/`: `screen_equation`'s two
  tests on terms that cancel.
- `three_settings/`: rerun on 0.11.0.
- `tecator_chemometrics/`: a second protocol that keeps the 24 repeated spectra
  on one side of each split. beamfeat's error stays at 56 to 63% of PLS's.
- `angles/`: 0.11.0 on the 19 laws with an angle. On the 12 whose exact form
  can be judged, five draws each, its default prints the law in 29 of 60 fits,
  and in 30 with `angle_columns`.
- `release_comparison/` has 0.11.0, at its default, with `exact_form=False` and
  with `input_test="equation"`.
- `partial_scorer/`: a search scorer that residualises each candidate as
  well as the target, beside the default on the release comparison, the
  paper's panels and SRBench. Not adopted: Friedman #1 rose from 0.796 to
  0.831, but the 18 real datasets gained nothing on balance, the large wide
  datasets took up to twice the fit time, and exact laws were found less
  often: one fewer in the release comparison, 0.2 to 0.5 points fewer on
  SRBench's ground-truth problems. Its SRBench black-box gain was the
  Friedman datasets' alone.
- `srbench_2021_gt/`: one archived symbolic verdict, which marked an inexact
  model exact, is corrected. Exact formulas at noise 0.01 over the ten seeds
  are 40.6%, not 40.7%; no rank changes.

### Documentation

- The guarantees page says how often the default's printed equation reads a
  junk column, and which options prevent it.
- The README opens with a runnable example and its output, then links by
  task. The options are a table of what to try when, and the release notes are
  in this changelog only.
- Printed equations are also typeset, from `latex(note=False)`: every one the
  tutorials print, and those with a constructed term on the quickstart,
  settings, reading-a-fit, printed-equation and search pages. The comparison
  table in Comparing settings takes the site's table style, with short row
  labels.
- The benchmarks and search pages give beamfeat's figures from reruns on
  0.9.0 (`benchmarks/rerun_0.9.0/`), without the history of earlier runs,
  and the benchmarks page opens with a table of when to change the defaults.

## [0.10.0] - 2026-12-20

Domain and extrapolation diagnostics, regression prediction policies,
equation factoring, optional tree-size costs and fitted-frequency sine and
cosine operators, plus per-row overflow isolation and numerical hardening.
The default fit gives 0.9.0's on all 1,430 items of
`benchmarks/release_comparison/`, at 1.03 times its time and the same memory.

### Added

- `BeamFeatRegressor.domain_report()` lists where fitted terms are defined,
  measures distances to boundaries in operand units and standard deviations,
  and (with the `display` extra) checks continuous input boxes for signed
  exponent ranges, weighted term enclosures and sampled sensitivities. For
  `1/cos(0.72*x)` the two nearest poles lie 0.18166 beyond [−2, 2]; on
  1,515 release splits the report ran in a median of 0.56 ms without
  changing predictions (`benchmarks/domain_stability/`,
  `benchmarks/operating_bounds/`).
- `BeamFeatRegressor` adds `extrapolation` policies (`"warn"`, `"raise"`,
  `"mask"` and `ExtrapolationPolicy`, including physical output clipping)
  and `extrapolation_report(X)` with per-row flags and clipped counts. Text
  and LaTeX equations note active prediction policies. On four bounded
  families, clipping to known physical limits cut severe shifted errors
  from 2,185 to 0 and raised median shifted R² from 0.4155 to 0.8481
  (`benchmarks/operating_bounds/`).
- `sympy_equation()` exports the full fitted regression equation. With
  `simplify=True`, factoring shortened 987 of 3,030 equations without
  changing predictions (`benchmarks/symbolic_simplification/`).
- `BeamFeatRegressor` adds optional `node_penalty` and `beam_penalty` costs
  (both `0.0` by default) and records full arithmetic tree size on
  `equation_nodes_`, with no extra data split. At `node_penalty=0.0001,
  beam_penalty=0.002`, total nodes fell by 32.1% on six new laws at a mean
  R² change of −0.00081 (`benchmarks/complexity_ablation/`), and in the
  release comparison junk-column equations fell from 27 to 4 of 40 and mean
  terms on real data from 12.6 to 9.3, while 5 of 11 real regression
  datasets lost more than 0.005 R² (`benchmarks/release_comparison/`).
- `sin_scaled` and `cos_scaled` fit a frequency inside an expression when
  added to `fitted_ops` (off by default). On 20 Friedman #1 splits median
  test R² rose from 0.796 to 0.911, with 15 terms instead of 11 at the
  median (`benchmarks/fitted_frequency/`); in the release comparison 3 of
  12 real datasets rose and 1 fell at 1.10 times fit time.

### Changed

- Permutation tests count numerical ties. Scoring, screening and forward
  selection use prescaled relative variation so extreme target or feature
  units retain their signal.
- Estimators validate parameters and regularisation before search and
  restore the previous fitted state if a refit fails.
- `get_feature_names_out` validates fitted column names and labels array
  inputs by position.

### Fixed

- Standardization and linear-model overflow are isolated per row for both
  `BeamFeatRegressor` and `BeamFeatClassifier`, with exact/extended-precision
  retries for finite regression outputs and cached slopes within a batch.
  Median CPU time for 4,096 distinct overflowing inputs fell from 90.9 to
  45.2 ms with identical outputs (`benchmarks/composite_growth/`,
  `benchmarks/operating_bounds/`). `equation()`, `latex()` and
  `sympy_equation()` stay finite when raw de-standardized coefficients
  overflow float64.

### Benchmarks

- New: `domain_stability/`, `operating_bounds/`, `composite_growth/`,
  `symbolic_simplification/`, `complexity_ablation/`, `fitted_frequency/`,
  `structural_probes/`, `parsimony_cost_defaults/`, `equation_complexity/`,
  `backward_elimination/`, `penalized_path/`, `presets/`, `refit_size/`,
  `single_fit/`, `srbench_versions/` and `paper_versions/`.
- Studies run during development call the release 0.9.1 or 0.9.1.dev0.
  Several measure options removed before release (`preset`,
  `equation_selection`, `validation_fraction`, `equation_tolerance` and
  `growth_penalty`); their READMEs say so, and their tests run on the
  source revisions they used.
- `srbench_2021_gt/`: SRBench 2021's 130 ground-truth problems at its ten
  seeds and four noise levels, with one fixed setting, beside the published
  methods. Exact formulas: first at noise 0.001 and 0.01, level with DSR
  and gplearn at 0.1, second to AI Feynman at 0.
- `release_comparison/` rerun on 0.10.0.

### Documentation

- Installation, quickstart, API reference, settings, guarantees, benchmarks,
  data, search, printed-equation guides and Build your script cover the
  changes above, including `mpmath` in the `display` extra and conda-forge
  install commands.
- Two tutorials are new. Comparing settings fits one problem under the
  default, `parsimony_alpha=0.05`, two size costs, `input_test=True` and
  `parsimony_alpha=0.05` re-tested with `parsimony_holdout=0.3,
  certify_test="conditional"`, and compares them by cross-validated R²,
  `equation_nodes_` and `fdr_scope_`. Screening another tool's equation runs
  `screen_equation` from a held-out split to a refit of the kept terms.
- The site's menu is regrouped. Tutorials lists Getting started, When a fit
  goes wrong (formerly Reading a fit), Comparing settings and Screening
  another tool's equation, in reading order. How it works holds Statistical
  guarantees and the Search and scoring and Selection notebooks; Selection
  was Selection and units, and its units demonstration moves to Search and
  scoring. Reference holds the API reference, benchmarks, testing, citing
  and the changelog. Each tutorial and the page that covers its subject as
  reference link to each other, and the tutorials cite each other by title.

## [0.9.0] - 2026-12-14

Two new options, both off by default: `categorical_columns` and
`input_test="equation"`. A new rule for input columns used as denominators
finds Kepler's law in a small sample again, and the conditional re-test is
studentised. The default fit gives 0.8.3's on 1,428 of the 1,430 items of
`benchmarks/release_comparison/`, at 1.02 times its time and the same memory.

### Added

- `categorical_columns` (off by default): columns that hold category codes
  also enter the search as indicators `[x = c]`, so a law that jumps between
  groups can be built. Held-out R² rose on 7 of 20 PMLB regression datasets
  and fell on 4 (worst −0.062); accuracy rose on 13 of 51 classification
  datasets and fell on 12 (at most 0.033). About 1.8 times the fit time
  (`benchmarks/categorical_columns/`).
- `input_test="equation"` (off by default; regression only): tests each
  column of the whole equation, with the coefficients frozen, instead of each
  column inside each term. At signal-to-noise 1, printed equations with a
  junk column fell from 65% to 5%, at 2.1 times the default's fit time
  (`input_test=True`: 4.3) (`benchmarks/equation_input_test/`). It is not the
  default because it lost held-out R² on small datasets and ran up to 24
  times slower on 10,000 rows (`benchmarks/equation_default/`).

### Changed

- An input column used as a denominator needs two mean gaps (between its ten
  values nearest zero) from zero on the search rows, as well as 1% of its
  range. Kepler's law is printed again, hubble rose from 0.455 to 0.581, and
  130 of 138 PMLB regression datasets moved by less than 0.005
  (`benchmarks/denominator_gaps/`). A fit with an input-column denominator
  from 0.8.3 is reproduced only by 0.8.3.
- `certify_test="conditional"` uses the coefficient over its HC3 standard
  error (MacKinnon & White, 1985) instead of the partial correlation, which
  rejected too often when the error variance depends on a term (14.5–16.0%
  at q = 0.1 with Benjamini–Hochberg, now 10.0–10.4%). Power falls slightly
  (0.426 to 0.409) (`benchmarks/conditional_hc3/`).
- `ExtrapolationWarning` fires from half a width beyond the training range
  for a feature that divides by an input column (one width otherwise). Fits
  and predictions are unchanged (`benchmarks/extrapolation_warning/`).

### Benchmarks

- New: `conditional_hc3/`, `extrapolation_warning/`, `categorical_columns/`,
  `equation_input_test/`, `equation_default/`, `split_fraction/` (no split
  beat 50/50, so it stays) and `denominator_gaps/`.
- `release_comparison/` and `tecator_chemometrics/` rerun on 0.9.0.

### Documentation

- The guarantees, citing, installation, data and settings pages cover the
  changes above; the Build your script page offers `input_test="equation"`.

## [0.8.3] - 2026-12-09

The search asks less of an input column used as a denominator, so laws that
divide by one can be built in a small sample again. Fits change on 122 of
1,430 release-comparison items; no real dataset's held-out score moves by
more than 0.005.

### Changed

- An input column used as a denominator needs only 1% of its range between
  zero and its search-row values; other denominators keep 0.7.0's margin. Of
  four such laws (`V**2/R`, doubling time, the Balmer series, Lineweaver–Burk),
  0.8.2 printed none and 0.8.3 prints all four
  (`benchmarks/denominator_guard/`). On tecator's second-derivative spectra
  the error rose (RMSE 0.89 → 0.99; `benchmarks/tecator_chemometrics/`).

### Added

- `OperatorSpec` takes `denominator` and `input_domain`, set by `reciprocal`
  and `div`.

### Benchmarks

- `rerun_0.8.3/` reruns seven studies on 0.8.3 and 0.8.2 and compares each
  record with the archive; `three_settings/` now holds 0.8.3's records.

### Documentation

- The guarantees page notes that the conditional re-test's p-values come out
  too small when the error variance depends on a term (fixed in 0.9.0).
- CONTRIBUTING: a release goes through a pull request.

## [0.8.2] - 2026-12-01

Every default fit is 0.8.1's. New: `angle_columns` and the `sin`/`cos`
operators, both off by default.

### Added

- `angle_columns`: input columns that are angles in radians; the search tries
  `sin` and `cos` of those columns only. On 12 Feynman laws with an angle it
  printed the exact law in 27 of 60 fits, against none by default
  (`benchmarks/angles/`). Values beyond 2π draw a warning that the column is
  likely in degrees.
- `sin` and `cos` unary operators (off by default). Applied to every
  expression they lowered 5 of 12 real datasets' scores, so `angle_columns`
  is the way to use them. The screen's guarantee is unchanged.

## [0.8.1] - 2026-11-09

### Fixed

- The classification knockoff statistic raised `KeyError: 'penalty'` on
  scikit-learn 1.10's development builds. Fits on scikit-learn 1.6 to 1.9
  are unchanged.

## [0.8.0] - 2026-10-26

Every default fit is 0.7.0's. New: `screen_equation`, three options that are
off by default, and a note in the printed equation.

### Added

- `screen_equation`: tests the equation another tool reports (PySR, Operon,
  gplearn, PySINDy and the like) term by term on rows the tool never saw,
  and returns an `EquationScreen`. Needs the `display` extra.
- `residual_slots` (off by default; regression only): keeps terms much weaker
  than the leading one. On `x0*x1/x2 + 0.5*log(x3)` it printed the exact law
  in 33 of 60 fits, against none by default. Use it with
  `parsimony_alpha=0.05`, which removes the riders it adds on its own
  (`benchmarks/weak_terms_and_switches/`).
- `max_search_rows` (off by default): the search runs on a random subset of
  its rows; the screen still uses every selection row. On 200,000 rows the
  median fit fell from 110 to 33 seconds (`benchmarks/search_rows/`).
- `sign_shift` (`sign(x + a)`, in `fitted_ops`) and `sign` (in `unary_ops`),
  both off by default, for targets that switch at a threshold:
  `threshold_step` rose from 0.841 to 0.999.
- `equation()` and `latex()` end with a note when `parsimony_alpha=0.05`
  would print fewer terms.

### Removed

- `certify_test="conditional"` after the forward step without
  `parsimony_alpha` (deprecated in 0.7.0) raises `ValueError`.

## [0.7.0] - 2026-10-25

Two changes to fits: `magnitude_slots="auto"` is the default, and the search
rules out quotients whose denominator comes near zero. Predictions warn when
a new row lies far beyond the training range.

### Added

- `ExtrapolationWarning`: prediction methods warn when a new row takes a
  feature more than one width beyond its training range. Predictions are
  unchanged; `feature_ranges_` holds the ranges.

### Changed

- **`magnitude_slots="auto"` is the default** (was 0): 10 beam slots for
  regression, none for classification. Exact recovery of the centred stress
  laws went from 0.40–0.55 to 1.00; 10 of 12 real datasets moved by less
  than 0.005; 1.19 times the fit time.
- **The search rules out a quotient whose denominator comes near zero**, with
  the pole margin fitted constants use. On tecator's high-fat extrapolation
  set the error fell from 47.7 to 2.0 (`benchmarks/tecator_chemometrics/`).
  Always on, so a 0.6.1 fit with such a quotient is reproduced only by 0.6.1.
- Large modules are split into smaller private ones; `ARCHITECTURE.md` maps
  them. The public API and every fit are unchanged. Private helpers imported
  from `beamfeat.estimators` by name have moved.
- ruff limits function size in `src/`.
- Package keywords and classifiers describe what beamfeat does.

### Deprecated

- `certify_test="conditional"` after the forward step without
  `parsimony_alpha`: on noisy targets it returns the whole screened set. It
  warns with `FutureWarning`.

### Fixed

- The `parsimony_holdout` re-test's warnings point to the caller's line.
- A formula that divides by a fitted shift brackets its divisor when
  printed.
- `to_sympy()`, `latex()` and `latex_formulas()` without sympy say to install
  `beamfeat[display]`.

### Benchmarks

- `release_comparison/` adds 0.7.0; new `three_settings/` and
  `tecator_chemometrics/` (beamfeat beside PLS and kernel methods).
- `tecator.csv` carries Tecator's permission note.

### Documentation

- New "Choosing a setting" and "Citing beamfeat" pages; the user guide is
  split into four pages; each page has its own title, description and link
  preview.

## [0.6.1] - 2026-10-24

Default fits are 0.6.0's. Fixes `input_test`'s memory and adds two options
that are off by default.

### Added

- `KnockoffSelector(s_method="ci")`: conditional-independence knockoffs (Liu
  & Rigollet, 2019), with the same guarantee and more power on constructed
  columns (knockoff+ power 0.000 → 0.217) (`benchmarks/knockoff_s_method.py`).
- `parsimony_alpha` (off by default): a chance check that stops the forward
  step at the first term whose gain could be noise (Fan & Zhou, 2016). At
  signal-to-noise 1 it printed 1.1 terms instead of 18.4, with power 0.89 →
  0.88, but it lowered held-out score on 8 of 12 real datasets. For a short law,
  not prediction (`benchmarks/parsimony_holdout/`).

### Fixed

- Memory of `input_test`: a reference cycle kept every evaluation alive. On
  California housing a fit passed 7 GB; it now takes 80 s and 0.55 GB, with
  the same terms.

### Benchmarks

- `release_comparison/` runs 0.4.2, 0.5.0, 0.6.0 and 0.6.1 on the same data,
  splits and seeds, with speed and memory.

### Documentation

- The Benchmarks page's "Corrections since the paper" is now "Reading the
  paper today".

## [0.6.0] - 2026-10-24

One default changes: the estimators fit constants inside expressions
(`fitted_ops`). The other new options are off by default, and with them off
and `fitted_ops=()` a fit is 0.5.0's to the last bit, except for the fixed-X
knockoff statistic (under "Fixed"). 0.5.1 was not released; its options are
here.

### Added

- `fitted_ops`: operators with one fitted constant, `exp(a*x)`, `x^a`,
  `1/(x + a)` and `log(x + a)`. Constants snap to simple values when a test
  fails to reject the null that they take them. See "Changed" for the
  default.
- `max_inputs` (default `None`): the most distinct input columns one feature
  may use. It helps wide data with diffuse signal (eyedata 0.416 → 0.488) and
  hurts laws that need more inputs.
- `certify_test`: `"marginal"` (as before) or `"conditional"`, a
  Freedman–Lane test of each re-tested term given the others (regression
  only) (`benchmarks/parsimony_holdout/`).
- `stability_report(estimator, X, y)`: refits on random splits and reports
  how often each feature and equation recurs. `resample="seeds"` varies only
  the seed, as the paper's study did.
- `magnitude_slots` (default 0 here): beam slots for laws whose parts do not
  correlate with the target. On centred inputs `x0*x1*x2` was recovered in
  1.00 of fits instead of 0.10–0.54 (`benchmarks/search_stress/`).
- `input_test` (default `False`): tests each column inside each term and
  drops a term when the test fails to reject the null for one of its columns.
  Printed equations with a junk column fell from 14 to 1 in 20 seeds.
  `n_jobs` threads share the tests.
- `.zenodo.json`, so each Zenodo record links the paper.
- `benchmarks/search_stress/`: 5,700 fits that trace where the search loses a
  law.

### Changed

- **`fitted_ops` is on by default** in the three estimators (`BeamSearch`
  still defaults to none; `fitted_ops=()` restores the old default). The
  physics panel prints the exact Gaussian and relativistic velocity
  addition, Friedman #1 rises from 0.745 to 0.765, and calibration is
  unchanged. Fits take about 1.9 times as long on small data.
- `fitted_ops` fits run in batches, cutting their cost from 3.4 to 1.9 times
  a plain fit with identical results.
- `parsimony_holdout` is calibrated: the printed equation's FDR stays far
  below q in the marginal sense, which the guarantees page reports.
- The README is shorter; results move to a Benchmarks page.
- Documentation, docstrings and messages say a test rejects or fails to
  reject a null, instead of a feature passing or failing. An empty model's
  `equation()` ends in `(no feature selected)`.

### Fixed

- The fixed-X knockoff statistic is the lasso-path signed maximum, computed
  from the Gram matrix as the fixed-X guarantee requires (Barber & Candès,
  2015). Fits are 2–4 times faster; power falls on correlated designs.
- The `verbose` summary of `parsimony_holdout` says whether the re-test
  rejected any null.
- The permutation selector's small-budget warning suggests
  `correction='bh'` only under Benjamini–Yekutieli.

## [0.5.0] - 2026-10-20

The search is faster and needs far less memory on wide data: the
high-dimensional study runs 2 to 28 times faster per dataset, with the same
features, p-values and predictions. 0.4.5 was not released; its fixes are
under "Fixed".

### Added

- `equations()` and `equations_`: the forward path through the screened set,
  one equation per number of terms.
- `latex()` and `latex_formulas()`; the guide shows export to NumPy, JAX and
  PyTorch through `to_sympy()`.
- `n_jobs` (default 1), with identical results for every value, and
  `BeamSearch(chunk_size=...)`.
- Chunked-scoring hooks on `Scorer`, `Evaluator` and `scoring`;
  `UnitRegistryError` and `ExclusionReason.UNDERFLOW`.

### Changed

- Each depth is evaluated and scored in chunks. A default fit on 1,000
  columns and 600 rows peaked at 2.6 GB and now at 0.35 GB, and takes 7 s
  instead of 29 s.
- Results differ from 0.4.4 only where a fix applies: knockoffs with
  dependent columns, searches that reach `max_candidates_per_depth`,
  `SpearmanScorer` with ties, batches with out-of-domain rows, and the
  spelling of some formulas.
- `joblib >= 1.2` is a declared dependency.
- Internal logistic fits use the arguments each scikit-learn version
  expects; fits on 1.6 to 1.9 are unchanged.
- The release workflow publishes only after CI passes; CI also runs weekly
  and against upstream pre-releases.
- 230 tests added (686 in all).

### Fixed

- A row on which a formula is undefined no longer sets that formula to zero
  for every row of the batch: those rows are NaN and a warning counts them.
- `KnockoffSelector` with three or more classes raised on scikit-learn 1.8+.
- `KnockoffSelector` leaves constant and dependent columns out of the
  knockoff construction (they inflated the FDR to 0.31 at q = 0.1).
- `BeamSearch` reaches late input columns when `max_candidates_per_depth`
  binds at depth 1.
- `SpearmanScorer` averages tied ranks.
- A refit no longer keeps attributes from an earlier fit.
- A lone candidate is screened like any other set.
- `on_no_discoveries`, the holdouts, `selection_correction` and `parsimony`
  are validated at fit.
- A `Selector` instance keeps its own correction and level, with a warning
  when they differ from the estimator's.
- `equation(max_terms=...)` holds omitted terms at their mean.
- Smaller fixes to string class labels, label printing, node keys, mixed
  unit registries, exclusion reasons, the evaluation cache, the constancy
  cut and `redundancy_threshold=1.0`.

### Benchmarks

- The comparison harnesses fill test cells with training medians; the
  affected archived fits are listed in `independent/PROVENANCE.md`.
- Seeding, scoring and reporting fixes in several benchmark scripts.

## [0.4.4] - 2026-10-18

### Fixed

- `Selector.select` rejects a target with NaN, infinity or a missing class
  label (the estimators already did).
- Fixed-X knockoffs are centred like the features; fixed-X now needs
  n > 2p.
- Model-X knockoff noise uses its own spawned seed.
- `PermutationSelector(auto_permutations=False)` warns when the budget is too
  small to select anything.
- `"fixed_x"` and `"model_x"` select that construction.
- The knockoff+ warning states its floor correctly.

### Changed

- Knockoff selections can differ from 0.4.3 for the same `random_state`; the
  permutation selector is unchanged.
- Permutation p-values are described as valid in finite samples, as in the
  paper.

## [0.4.3] - 2026-10-18

### Added

- The TMLR paper is the preferred citation in `CITATION.cff` and the README.

### Fixed

- Package metadata links point to the lowercase repository and docs site.

## [0.4.2] - 2026-10-16

### Fixed

- `BeamFeatClassifier.decision_function` raised `AttributeError` when no
  feature was selected; it now returns the log priors.

### Changed

- The tutorials install with `pip install beamfeat`.
- CI tests Python 3.14 and 3.15.

## [0.4.1] - 2026-09-20

### Fixed

- `CITATION.cff` in 0.4.0 had merge-conflict markers, so Zenodo could not
  archive the release. No code changed.

## [0.4.0] - 2026-09-19

`equation()` says when it prints a subset of the certified set. Across 308
paired fits the compact equation loses 0.001 of held-out R² on average and
0.019 at worst (`benchmarks/PARSIMONY_COST.md`).

### Added

- `equation()` appends `[k of m certified terms; parsimony=None prints all m]`
  when the parsimony step dropped terms.
- `fdr_scope_`: whether the guarantee covers the printed equation or the
  screened set.
- `benchmarks/parsimony_cost.py`, a `parsimony` switch in the benchmark
  harnesses, `feynman_panel.make_data`, and `benchmarks/pysr_panel/`.

## [0.3.1] - 2026-08-22

Fixes the automatic permutation budget under Benjamini–Yekutieli. Selections
are unchanged wherever the old budget was enough.

### Added

- `verbose` is a level (0, 1, 2) and prints to stdout.
- `parsimony_holdout`: re-tests the printed equation on held-back rows, so it
  carries a guarantee of its own. Off by default, since it costs rows.
- `fdp_inflation_`: how far pruning can inflate the realised FDP.
- A warning for constant input columns, and `is_constant`.
- Tutorial `04_reading_a_fit.ipynb`.

### Fixed

- The automatic permutation budget was sized for Benjamini–Hochberg, so
  Benjamini–Yekutieli could silently select nothing; `max_permutations`
  rises to 1,000,000.
- No "X does not have valid feature names" warning on DataFrame fits.
- `units` covering only some columns warns.

## [0.3.0] - 2026-08-12

### Changed

- `alpha` on `BeamFeatRegressor` defaults to `"auto"`: leave-one-out
  cross-validation picks the ridge penalty (`alpha_`). Selections are
  unchanged; at p >> n this prevents badly negative held-out scores.
- The docs state that the FDR guarantee covers the screened set, not the
  parsimony subset, and that the post-fit check is a degeneracy diagnostic.

## [0.2.0] - 2026-08-08

Scale-free numerics, strict unit validation and a faithful `equation()`.
Selections on small- or mixed-unit data change.

### Added

- `style` on `equation()`: `"significant"`, `"fixed"` or `"scientific"`.
- `units` accepts a sequence, one entry per column.

### Changed

- `variance_tol` is relative to a column's magnitude.
- Scores within 1e-6 count as tied, and the smaller expression wins.
- Invalid `units` raise.
- `equation()` orders terms by standardised coefficient.

### Fixed

- `equation()` dropped terms with small raw coefficients, even dominant ones.
- Products of small-unit columns could not be found.
- A saturated incumbent gives zero scores at every target scale.

## [0.1.1] - 2026-07-28

Documentation, benchmarks and packaging; no library code changed.

### Added

- `benchmarks/selector_calibration.py`, `make_figures.py`, the comparison
  environment script, `beamfeat_ridge` in the comparison study, and
  `docs/installation.md`.

### Changed

- Benchmark figures rerun with more draws and trials, on one machine, with
  standard errors.
- The sdist ships the benchmark scripts and archived results.

### Fixed

- `feynman_panel.py` seeded with `hash(name)`, which changes every process;
  it now uses `zlib.crc32` and reproduces 10/12 solved exactly.
- Fixes to the OpenFE patchers, the comparison requirements and
  `aggregate.py`; the independent study is regenerated in one pass.

## [0.1.0] - 2026-07-27

Initial release.

- Beam search over expressions with unary (`log`, `sqrt`, `reciprocal`,
  `square`, `abs`; `cube` and `exp` optional) and binary operators.
- FDR-controlled selection: a permutation test with Benjamini–Hochberg or
  Benjamini–Yekutieli (default), or fixed-X and model-X knockoffs, on rows
  kept apart from the search.
- `BeamFeatTransformer`, `BeamFeatRegressor`, `BeamFeatClassifier`, with
  parsimony, `on_no_discoveries` and a readable `equation()`.
- Optional dimensional analysis with pint.
- Benchmarks, the physics panel and calibration studies.
- Python >= 3.10, numpy >= 1.26, scikit-learn 1.6 to 1.9.
