# Architecture

beamfeat builds candidate formulas from the columns of a table with a beam
search, tests each against the null that it is unrelated to the target on rows
the search never saw, and fits a linear model on the terms it keeps. This page
maps the code onto that: the stages of a fit, the stages of the search, and
the modules. The user documentation is at
[ld-shell.github.io/beamfeat](https://ld-shell.github.io/beamfeat/); the
guarantee and its scope are on its guarantees page.

## A fit, stage by stage

```mermaid
---
config:
  flowchart:
    wrappingWidth: 600
---
flowchart TD
    fit["fit()<br/>BeamFeatRegressor, BeamFeatClassifier,<br/>BeamFeatTransformer · <i>estimators.py</i>"]
    fit --> pipe["_run_pipeline · <i>_base.py</i>"]
    pipe --> rows["_split_rows<br/>search rows · selection rows<br/>· re-test rows"]
    rows --> search["_search → BeamSearch.run<br/>on max_search_rows of them if set<br/><i>search.py</i>"]
    search -->|"a selector (the default)"| screen["_select<br/>evaluate the candidates<br/>on the selection rows,<br/>then selector.select · <i>selection.py</i>"]
    search -->|"selector=None"| finish
    screen -->|"a null rejected"| choose["_choose_terms, within _select<br/>input test if on → forward step<br/>(<i>_forward.py</i>) → re-test<br/>if parsimony_holdout"]
    screen -->|"none rejected,<br/>or nothing testable"| nodisc["_no_discoveries, within _select<br/>on_no_discoveries:<br/>empty · fallback · raise"]
    choose --> finish["_finalise<br/>evaluate the kept terms on all rows;<br/>features_, equations_, fdr_scope_"]
    nodisc --> finish
    finish --> model["back in fit()<br/>regressor: StandardScaler + ridge,<br/>equation_nodes_ and the training<br/>maxima of its exponentials<br/>classifier: StandardScaler + logistic<br/>(the mean or the class prior<br/>when no term is kept)<br/>transformer: the columns, no model"]
    model --> check["_holdout_fit_check,<br/>regressor and classifier:<br/>DegenerateFitWarning when the model<br/>is degenerate on the selection rows"]
```

- **Rows.** With a selector (the default) and `selection_holdout` (0.5 by
  default), the search sees one part of the rows and the screen the other,
  provided both parts have at least 10 rows; otherwise the screen runs on the
  search rows and `fdr_controlled_` is `False`. That split is what the FDR
  guarantee rests on: the screen tests a candidate set fixed before it looked
  at its rows. `parsimony_holdout` splits the selection rows again for the
  re-test; without the first split it is ignored. With `max_search_rows`,
  the search runs on a sample of its rows (`_search_sample`), and its
  expressions are checked on every search row (`_check_on_search_rows`); the
  screen's rows are unchanged.
- **Screen.** The default, `selector="permutation"`, is a
  `PermutationSelector` with the estimator's `selection_correction`,
  Benjamini-Yekutieli by default. A selector instance passed in keeps its own
  settings (a `PermutationSelector()` uses Benjamini-Hochberg), with a warning
  where they differ from the estimator's. `selection_report_` records each
  candidate's statistic, its p- and q-value when the selector computes them,
  and whether its null was rejected. The guarantee covers the screened set.
  A regressor's whole equation (`exact_form`, `_screen_whole`) joins the
  screen: its terms are tested on the same rows, each given the others
  (`_ConditionalPermutationSelector`), in one correction with the search's
  candidates. So the set holds two kinds of null. A candidate's is that it is
  independent of the target, and its test is valid in finite samples; a whole
  equation's term's is that its coefficient beside the others is zero, and its
  test is approximate. The `"test"` entry of `selection_report_` says which.
- **Choice of terms.** The screened set, less, with `input_test=True`, any
  term with a column whose null the input test fails to reject (if that would
  leave none, the screened set is kept, with a warning); with
  `input_test="equation"`, the test runs instead on the columns of the
  equation the forward step chooses on the search rows
  (`_test_equation_inputs`), and of the whole equation when there is one; then, at the default
  `parsimony="forward"`, the forward step, which adds terms while each adds at
  least `parsimony_tol` to R² (and, with `parsimony_alpha`, rejects the null
  that chance reaches its gain; with a regressor's `node_penalty`, each
  candidate's gain is first reduced by the penalty times its nodes,
  `term_cost` in `_complexity.py`); then, with `parsimony_holdout`, the terms the
  re-test certifies on rows of their own. When the re-test certifies none,
  or the selection rows are too few to split for it (with a warning), the
  terms before the forward step are returned instead: the screened set, less
  any the input test removed. `fdr_scope_` names what the guarantee covers:
  `"printed equation"` when the re-test kept every term it tested or tested
  each on its own, `"re-tested terms"` when a conditional re-test dropped
  some, since the others were tested in the longer equation. At the default forward step, `alpha_stop`
  replays the chance check of `parsimony_alpha=0.05` along the same path,
  from the same random stream, and the count it stops at goes in the note of
  `equation()` and the `a` line of `equations()`; the fit is unchanged.
- **Prediction.** `predict` and `transform` replay the kept expressions on new
  rows without searching again (`_BeamFeatBase._apply`). An expression that
  fails on some rows, the logarithm of a negative value say, is evaluated row
  by row, so that each row gets the value it would get alone (`_prediction.py`), and
  is NaN on the rows it fails on only. `_model_output` returns the model's
  output with NaN on those rows where the output is a float (predictions,
  probabilities), and the mask of rows that are defined; the classifier's
  `predict` gives an undefined row the most frequent training class, as its
  labels cannot be NaN. For the regressor, `extrapolation` decides what
  `predict` does with rows beyond the training data: the default warns, and
  `"raise"`, `"mask"` or an `ExtrapolationPolicy` act on the per-row report of
  `extrapolation.py` (`_row_report`, then `_apply_policy`).
- **The report on a fit.** `fit_report` (`report.py`), of the regressor and
  the classifier, gathers what the fit recorded: the nulls tested and rejected
  at each stage, what the guarantee covers, and the coefficients. On new rows it
  scores the equation, tests each term again, and for a regression gives
  intervals for the coefficients (`_intervals`). It tests no term when a new
  row equals one of the fit's (`_overlap`).
- **Reports on a fitted regression.** None of them changes the fit.
  `domain_report` (`domain.py`) lists the conditions each term needs, such
  as a denominator away from zero, and how close the reference rows come to
  them; with `bounds`, `_interval.py` checks those conditions over the whole
  box with interval arithmetic (mpmath, from the `display` extra). Its
  `growth` field (`_growth.py`) gives each weighted term's observed and
  enclosed range and the ranges of its exponentials' arguments, with sampled
  slopes from `_sensitivity.py`. `extrapolation_report` gives the per-row
  flags without acting on them, and `sympy_equation` (`_symbolic.py`) builds
  the whole equation in SymPy, with shared factors collected under
  `simplify=True`.

## Inside the search

```mermaid
---
config:
  flowchart:
    wrappingWidth: 600
---
flowchart TD
    zero["_depth_zero<br/>score the input columns<br/>(and, through _inputs, the indicators<br/>of categorical_columns):<br/>the beam of depth 0"]
    zero --> depth{"_run_depth<br/>for depth 1 … max_depth"}
    depth --> cand["_depth_candidates<br/>_propose: transforms and pairs<br/>from the beam and pool<br/>(sin and cos of angle_columns)<br/>_fit: constants of fitted_ops"]
    cand --> score["_score_round<br/>evaluate; rank on the larger of<br/>the score against the target<br/>and against the residual"]
    score --> keep["_prune_redundant / _prune_evaluated:<br/>keep beam_width, in the order of<br/>_admission_order (beam_penalty)<br/>_reserve: magnitude_slots<br/>_extra_parents: more parents<br/>for the next round's fits"]
    keep --> record["trace and verbose report"]
    record --> depth
    depth -->|"last depth, nothing new,<br/>nothing evaluated,<br/>or an empty beam"| sib["_path_siblings (residual_slots):<br/>add the path terms' operands<br/>and their transforms"]
    sib --> fin["rescore everything kept<br/>against the target;<br/>_finalise: rank by score,<br/>remove near-duplicates,<br/>keep max_features (default beam_width);<br/>_add_path: add the forward path's<br/>terms (residual_slots);<br/>_constant_free_copies"]
```

`_SearchState` carries the beam, the pool, everything kept so far and the
trace from one depth to the next. The constants of `fitted_ops` are fitted in
`parametric.py`. `_constant_free_copies` then swaps a kept feature that has
fitted constants for a near copy with fewer, among the expressions the search
accumulated but left out of the final set, when a likelihood-ratio test fails to reject the null that
the copy fits as well; of those, the simplest. The expressions are `Node`
objects from `expression.py`, evaluated and cached by its `Evaluator`.

## Modules

```mermaid
---
config:
  flowchart:
    wrappingWidth: 600
---
flowchart LR
    %% scoring's arrows come first so that it sits top right, clear of GitHub's zoom buttons
    expression --> scoring
    search --> scoring
    _base --> scoring
    estimators --> scoring
    stability --> scoring
    report --> scoring
    screen --> scoring
    _forward --> scoring
    estimators --> _base
    estimators --> _rendering
    estimators --> search
    estimators --> selection
    stability --> estimators
    _base --> search
    _base --> selection
    _base --> _forward
    _base --> _prediction
    _base --> _rendering
    _base --> _whole_equation
    _whole_equation --> _forward
    _whole_equation --> expression
    estimators --> _round_constants
    estimators --> report
    report --> _rendering
    report --> extrapolation
    report --> selection
    report -.-> estimators
    _base --> expression
    search --> _forward
    search --> parametric
    search --> expression
    selection --> expression
    screen --> selection
    parametric --> expression
    _rendering --> expression
    _prediction --> expression
    _operators -->|"registers the<br/>built-in operators"| expression
    stability --> search
    search -.-> _rendering
    _base --> _complexity
    estimators --> _complexity
    estimators --> domain
    estimators --> extrapolation
    estimators -.-> _symbolic
    _complexity --> _rendering
    _complexity --> expression
    _symbolic --> _rendering
    _symbolic --> expression
    domain --> expression
    domain -.-> _growth
    domain -.-> _interval
    extrapolation --> domain
    extrapolation --> _prediction
    extrapolation --> expression
    extrapolation -.-> _base
    _growth --> extrapolation
    _growth --> _sensitivity
    _growth -.-> _interval
    _interval --> domain
    _sensitivity --> domain
    _sensitivity --> expression
```

Arrows point from a module to one it imports. A dashed arrow is an import
inside a function, made when the function first runs; `domain`'s two keep it
out of an import cycle with `_growth` and `_interval`, which import it. Not
drawn: `__init__`, which re-exports the public names of `domain`,
`estimators`, `expression`, `extrapolation`, `report`, `scoring`, `screen`,
`search`, `selection` and `stability`, and `_compat`, the shim for
scikit-learn versions that `estimators`, `scoring`, `selection` and
`stability` use. `expression` imports `_operators` once, at its end, so that
the operators register in `OPERATORS` after everything they are built from
exists.

| module | what it holds |
| :-- | :-- |
| `estimators.py` | the three public estimators: their parameters, `fit`, `predict`, `transform`, `equation` and `latex` for the regressor and the classifier, `fit_report` for both, and the regressor's `domain_report`, `extrapolation_report` and `sympy_equation` |
| `_base.py` | `_BeamFeatBase`, what the three share: validation, units, the row split and the stages above, prediction on new rows (`_apply`, `_model_output`), the introspection methods (`formulas`, `to_sympy`, `latex_formulas`, `get_feature_names_out`), and the public warnings and errors |
| `_forward.py` | the forward step's path through the screened set and its chance check (`parsimony_alpha`), where that check would stop the default step (`alpha_stop`), and the short path the search's residual slots take (`forward_order`) |
| `_whole_equation.py` | the whole equations a regressor's `exact_form` fits on the search rows: the term lists (`term_lists`, `fraction_lists`), the multiplier taken out first (`power_factor`) and the backward elimination (`eliminate`); `_screen_whole` and `_prefer_whole` in `_base.py` test the result and decide whether to use it |
| `_round_constants.py` | `round_constants`, the other step of `exact_form`: the simplest coefficients within the errors of the fitted ones |
| `_rendering.py` | number and LaTeX formatting, the equation list (`equations`, for all three estimators) and the notes on what the guarantee covers |
| `_prediction.py` | the row-by-row evaluation of an expression that fails on some rows |
| `extrapolation.py` | `ExtrapolationPolicy`, `ExtrapolationReport`, the per-row report (`_row_report`) and the policies the regressor's `predict` applies (`_apply_policy`) |
| `domain.py` | `DomainReport` and `DomainRestriction`: the conditions each term of a regression needs, how far the reference rows are from them, and the box check's verdicts |
| `_interval.py` | the interval checks over a box of inputs (`Domain`), with mpmath |
| `_growth.py` | the domain report's `growth` field (`growth_report`): observed and enclosed ranges of each weighted term and of the prediction, and the ranges of exponential arguments |
| `_sensitivity.py` | sampled chain-rule slopes for the growth field, which are never bounds |
| `_complexity.py` | `term_cost`, the nodes a term adds to the printed equation (its tree, coefficient, multiplication and addition), for `node_penalty` and `equation_nodes_` |
| `_symbolic.py` | the whole regression equation in SymPy for `sympy_equation` (`regression_expression`), and the common-factor rewrite of `simplify=True` (`factor_equation`) |
| `search.py` | `BeamSearch`, `SearchResult`, `SearchTrace`; the default operator sets (`DEFAULT_UNARY`, `DEFAULT_BINARY`, and `DEFAULT_FITTED`, the estimators' default; `BeamSearch` itself fits no constants unless given `fitted_ops`), `magnitude_scores`, the residual slots (`_path`, `_path_siblings`, `_add_path`), the angle columns (`ANGLE_OPS`, `_unary_for`, `_check_angles`), the categorical columns' indicators (`_inputs`), the beam's order under `beam_penalty` (`_admission_order`), and `report`, the verbose output |
| `parametric.py` | the constants inside `exp(a*x)`, `x^a`, `1/(x + a)`, `log(x + a)`, `sign(x + a)`, `sin(a*x)` and `cos(a*x)` |
| `expression.py` | `Node`, the expression DAG; `Evaluator`; units; the operator registry; `category_indicator`, the `[x = c]` of a categorical column |
| `_operators.py` | the built-in operators: function, formula, unit rule, domain, constant grid |
| `scoring.py` | the scorers that rank candidates in the search |
| `selection.py` | the FDR-controlled selectors, the input tests (`_InputPermutationTest` for `input_test=True`, `_equation_input_test` for `"equation"`), and the Freedman-Lane test of the conditional re-test, studentised with HC3 (`_ConditionalPermutationSelector`) |
| `report.py` | `FitReport`, the record `fit_report` returns: the evidence from the fit, and on new rows the scores, each term's test and the coefficients' intervals |
| `stability.py` | `stability_report`: refits on many splits, random or given by `cv`, and counts the distinct equations |
| `screen.py` | `screen_equation` and `EquationScreen`: the terms of another tool's equation tested on rows it did not see, with the screen's permutation test or, with `test="conditional"`, each given the others, and an optional input test |
| `_compat.py` | differences between scikit-learn versions |

## Where to make a change

| change | where |
| :-- | :-- |
| a new operator | a `register_operator(OperatorSpec(...))` call in `_operators.py`, and its sympy form in `_sympy_builders` in `expression.py` (without one, `to_sympy` and the LaTeX show it as an opaque function); a fitted operator whose constant can make it a plain operator or a constant also goes in `_PLAIN_FORMS` or `_DEGENERATE` there. To use it by default, add it to `DEFAULT_UNARY`, `DEFAULT_BINARY` or `DEFAULT_FITTED` in `search.py`. Tests in `tests/test_expression.py`; a fitted operator also in `tests/test_parametric.py`, which pins `DEFAULT_FITTED` and lists every registered fitted operator (`test_parametric_operators_are_registered`) |
| a new scorer | a `Scorer` subclass in `scoring.py`, named in `_SCORERS`; `tests/test_scoring.py` |
| a new selector | a `Selector` subclass in `selection.py`, named in `_SELECTORS`; `tests/test_selection.py` |
| how terms are chosen after the screen | `_BeamFeatBase._choose_terms` in `_base.py`, the forward step in `_forward.py`; `tests/test_parsimony.py` |
| prediction on new rows | `_apply` and `_model_output` in `_base.py`, `_prediction.py`, and each estimator's `predict` in `estimators.py`; `tests/test_estimators.py` |
| the printed equation or LaTeX | `_rendering.py`, and `equation` / `latex` in `estimators.py`; `tests/test_rendering.py` |
| the search | `search.py`: `_depth_candidates`, `_score_round`, `_prune_redundant`; `tests/test_search.py` |
| a size cost | `term_cost` in `_complexity.py` for `node_penalty`, `_admission_order` in `search.py` for `beam_penalty`; `tests/test_complexity.py` |
| the report on a fit | `report.py`; `tests/test_fit_report.py` |
| the whole equations or the rounding of `exact_form` | `_whole_equation.py`, `_round_constants.py`, and `_screen_whole` and `_prefer_whole` in `_base.py`; `tests/test_exact_form.py` |
| a report on a fitted regression, or a prediction policy | `domain.py`, `_interval.py`, `_growth.py`, `_sensitivity.py` and `extrapolation.py`; `tests/test_domain_report.py`, `tests/test_operating_bounds.py` |
| the SymPy export of the whole equation | `_symbolic.py`; `tests/test_symbolic.py` |
| a new estimator parameter | `_BeamFeatBase.__init__` and each public class's `__init__` (scikit-learn reads a class's parameters from its own signature), `_validate_params`, and the `Args` of `BeamFeatTransformer`'s docstring, which the other two refer to; for the documentation's script builder, `docs/hooks/script_builder.json` |
| the documentation | `docs/`, with the pages listed in `mkdocs.yml`; the tutorials are generated by `notebooks/build_notebooks.py` (see `CONTRIBUTING.md`) |

The test files follow the code by topic: `tests/test_estimators.py` for the
estimators' API and prediction, `tests/test_screening.py` for the screen
inside a fit, `tests/test_parsimony.py` for the forward step, the re-test and
what the guarantee covers, `tests/test_rendering.py` for the renderings,
`tests/test_sign.py` for the sign operators, `tests/test_trig.py` for `sin`,
`cos` and `angle_columns`, `tests/test_categorical.py` for
`categorical_columns`, `tests/test_exact_form.py` for `exact_form`,
`tests/test_denominator_projection.py` for the losses of its denominators,
`tests/test_fit_report.py` for `fit_report`, `tests/test_class_names.py` for
classifiers that do not depend on what the classes are called,
`tests/test_permutation_batches.py` and `tests/test_streamed_screen.py` for the
permutation tests' batches, `tests/test_script_builder.py` for the
documentation's script builder,
`tests/test_screen_equation.py`
for `screen_equation`, `tests/test_complexity.py` for the size costs,
`tests/test_domain_report.py` for `domain_report`,
`tests/test_operating_bounds.py` for the prediction policies, the growth
field and the interval checks, `tests/test_regression_overflow.py` for
overflow after the features are computed, `tests/test_symbolic.py` for
`sympy_equation`, and one file each for `expression`, `parametric`,
`scoring`, `search`, `selection`, `stability` and `_compat`. ruff
(`pyproject.toml`) limits the complexity and the number of statements of a
function everywhere but the tests and the benchmark scripts, so a stage that
grows is split rather than lengthened.
