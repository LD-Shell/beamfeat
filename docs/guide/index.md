---
description: "The beamfeat user guide: reading a fit, the printed equation, search options, data and prediction, and another tool's equation, with tables that find any parameter."
---

# User guide

The guide explains each part of a fit with examples you can run; the outputs
shown are from real runs. Each page runs on its own: its first code block sets
up the data the rest of the page uses. New to beamfeat? Start with the
[quickstart](../quickstart.md) and [choosing a setting](../settings.md). The
[tutorials](../notebooks/01_getting_started.ipynb) work through the same
subjects on problems with a known answer, in notebooks you can run.

| page | what it covers |
| :-- | :-- |
| [Reading a fit](reading-a-fit.md) | what the printed equation and its note mean, the equation at every size, the selection report, refits on other splits, an empty fit, LaTeX and export |
| [The printed equation](printed-equation.md) | how the equation is chosen from the certified set or from a whole equation, and the options that shorten it, charge for its size, factor it, test the columns inside it or re-test it |
| [Search options](search.md) | units, fitted constants, laws whose parts the score cannot see, a weak term beside a dominant one, switches at a threshold, fitted frequencies, angles, limits on the search, speed and memory |
| [Data and prediction](data.md) | constant columns, missing values and categoricals, rows in time order, rows outside a formula's domain, the domain of a regression equation, how to handle extrapolation, predicting with the original columns as well, new rows beyond the training data |
| [Another tool's equation](other-tools.md) | screening the equation PySR, Operon, gplearn or PySINDy reports on rows it never saw, and testing the columns inside its terms |

## Find a parameter

| parameter, method or attribute | where |
| :-- | :-- |
| `parsimony_alpha` | [A short equation](printed-equation.md#a-short-equation-parsimony_alpha) |
| `screen_equation` | [Another tool's equation](other-tools.md) |
| `screen_equation(test="conditional")` | [Terms that cancel one another](other-tools.md#terms-that-cancel-one-another) |
| `input_test`, `input_report_`, `input_test_equation_` | [Every column tested](printed-equation.md#every-column-tested-input_test) |
| `parsimony`, `parsimony_tol` | [The printed equation](printed-equation.md) |
| `parsimony_holdout`, `certify_test` | [Re-testing the printed terms](printed-equation.md#re-testing-the-printed-terms-parsimony_holdout) |
| `node_penalty`, `beam_penalty`, `equation_nodes_` | [Charging for equation size](printed-equation.md#charging-for-equation-size) |
| `sympy_equation()` | [Factoring the fitted equation](printed-equation.md#factoring-the-fitted-equation) |
| `fdr_controlled_`, `fdr_scope_` | [Quickstart](../quickstart.md#sixty-seconds-to-a-vetted-equation) |
| `fdp_inflation_` | [Why the equation says "1 of 26"](reading-a-fit.md#why-the-equation-says-1-of-26) |
| `equations()`, `equations_` | [The equation at every size](reading-a-fit.md#the-equation-at-every-size) |
| `selection_report_` | [Audit what selection did](reading-a-fit.md#audit-what-selection-did) |
| `fit_report()` | [Check the equation on new rows](reading-a-fit.md#check-the-equation-on-new-rows-fit_report) |
| `stability_report`, with `cv` and `groups` for rows in groups or in time order | [One equation or one of many](reading-a-fit.md#one-equation-or-one-of-many) |
| `on_no_discoveries` | [When no null is rejected](reading-a-fit.md#when-no-null-is-rejected) |
| `latex()`, `latex_formulas()` | [LaTeX](reading-a-fit.md#latex) |
| `to_sympy()` | [Export to NumPy, JAX or PyTorch](reading-a-fit.md#export-to-numpy-jax-or-pytorch) |
| `units` | [Dimensional analysis](search.md#dimensional-analysis) |
| `fitted_ops` | [Constants inside expressions](search.md#constants-inside-expressions) |
| `magnitude_slots` | [Laws whose parts the score cannot see](search.md#laws-whose-parts-the-score-cannot-see) |
| `residual_slots` | [A weak term beside a dominant one](search.md#a-weak-term-beside-a-dominant-one) |
| `sign_shift`, `sign` | [Switches at a threshold](search.md#switches-at-a-threshold) |
| `sin_scaled`, `cos_scaled` | [Fitted frequencies](search.md#fitted-frequencies) |
| `angle_columns`, `sin`, `cos` | [Angles](search.md#angles) |
| `categorical_columns` | [Missing values or categoricals](data.md#real-data-with-missing-values-or-categoricals) |
| `exact_form`, `whole_equation_used_`, `constants_rounded_` | [Exact formulas](../settings.md#exact-formulas-exact_form) |
| `max_inputs` | [Search constraints](search.md#search-constraints) |
| `n_jobs` | [Speed and memory](search.md#speed-and-memory) |
| `max_search_rows` | [Tall data](../settings.md#tall-data-max_search_rows) |
| `domain_report()` | [Checking the domain of a regression equation](data.md#checking-the-domain-of-a-regression-equation) |
| `extrapolation`, `ExtrapolationPolicy`, `extrapolation_report()` | [Choosing how to handle extrapolation](data.md#choosing-how-to-handle-extrapolation) |
| `feature_ranges_`, `ExtrapolationWarning` | [New rows beyond the training data](data.md#new-rows-beyond-the-training-data) |

## The basic settings

| parameter | default | what it sets |
| :-- | :-- | :-- |
| `max_depth` | `2` | how many times operators are applied on top of one another; deeper formulas, slower fits |
| `beam_width` | `50` | the formulas kept at each depth |
| `max_features` | `beam_width` | the most formulas the search passes on to be tested |
| `unary_ops`, `binary_ops` | `log`, `sqrt`, `reciprocal`, `square`, `abs`; `mul`, `div`, `add`, `sub` | the operators the search uses |
| `include_originals` | `True` | whether the input columns compete with the formulas |
| `scorer` | `"correlation"` | how the search ranks formulas; also `"spearman"`, `"mutual_information"` and `"gradient_boosting"`, which is much slower |
| `redundancy_threshold` | `0.95` | the correlation from which a formula counts as a duplicate of one already found |
| `target_fdr` | `0.1` | the nominal false discovery rate of the screen |
| `selector` | `"permutation"` | the test behind the screen; `"knockoff"`, or `None` for no screen and no guarantee |
| `selection_correction` | `"by"` | Benjamini–Yekutieli; `"bh"` is less strict and assumes the tests depend on each other positively |
| `selection_holdout` | `0.5` | the share of the training rows kept from the search for the screen; `None` uses the same rows for both and gives up the guarantee |
| `alpha` | `"auto"` | the regressor's ridge penalty, by default chosen by cross-validation |
| `C` | `1.0` | the classifier's inverse penalty; smaller shrinks more |
| `problem_type` | `"regression"` | for `BeamFeatTransformer` only: `"classification"` for a target of classes |
| `random_state` | `0` | the seed; the same seed gives the same fit |
| `verbose` | `0` | `1` prints one line per stage, `2` the search as well |

The [Search and scoring](../notebooks/02_search_and_scoring.ipynb) tutorial
shows the search settings and the scorers at work, and
[Selection](../notebooks/03_selection_and_units.ipynb) the selectors; the
[guarantees page](../guarantees.md) gives the assumptions behind them. The
[API reference](../api.md) lists every parameter, attribute and class.
