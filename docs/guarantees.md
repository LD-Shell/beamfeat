---
description: "What beamfeat's false discovery rate guarantee covers, the assumptions behind each selection procedure, and what was measured."
---

# Statistical guarantees

This page says what beamfeat guarantees, under which assumptions, and what
was measured. Every figure comes from a committed test or benchmark script,
named beside it; the benchmark folders hold the full tables. Figures are
means over replicates: read them at their standard error, not at the last
digit. The [Selection](notebooks/03_selection_and_units.ipynb) tutorial shows,
in a notebook, the problem that false discovery rate control solves, its
measured calibration and the knockoff selectors.

## At a glance

| What | Guarantee | When | Null for each candidate |
| :-- | :-- | :-- | :-- |
| The screened set: the certified formulas | FDR ≤ `target_fdr` in finite samples | default | the formula is independent of the target |
| The same with a whole equation's terms, in one correction | FDR ≤ `target_fdr`; approximate for those terms, whose test is exact only as rows grow | default for regression; `exact_form=False` leaves them out | for those terms, that the term adds nothing linear given the equation's others |
| A knockoff selection | FDR ≤ `target_fdr`, fixed-X under a linear model with Gaussian noise | `selector="knockoff"` | the formula is independent of the target given the other candidates |
| The printed equation | FDR ≤ `target_fdr` | `parsimony_holdout` (re-tested on rows held back), or `parsimony=None` (the screened set printed whole) | as the screen's; with `certify_test="conditional"`, the term adds nothing given the other printed terms (approximate) |
| The columns inside each term | FDR ≤ `target_fdr` across (term, column) pairs | `input_test` | the column is independent of the target and of the term's other columns |
| The default printed equation | none of its own: a subset of the screened set | default | |
| Coefficients and their intervals | none | | |

`fdr_controlled_` says whether a fit carries a guarantee, and `fdr_scope_`
says over which set: `"screened set"` or `"printed equation"`.

Every guarantee assumes independent rows from one distribution. Rows recorded
in time order usually depend on their neighbours, so the guarantee does not
apply to them: see [Rows in time order](guide/data.md#rows-in-time-order).
None of them says that a formula causes the target, that the fitted model
predicts well, or that an equation picked by hand from `equations()` is
covered.

## What "FDR control at level q" means

Each candidate `j` carries its own null hypothesis H₀ⱼ. For the default
screen, H₀ⱼ is that candidate `j` is independent of the target. The screen
rejects some of these nulls, and the candidates whose nulls it rejects are its
discoveries: the screened, or certified, set. Rejecting a true null is a false
discovery. With R rejections of which V are false, the false discovery
proportion is FDP = V / max(R, 1), and the false discovery rate is its
**expectation** over repetitions of the experiment, FDR = E[FDP]. A single
run with FDP above q is consistent with control; a mean over trials above q
is not.

Under the global null, where every H₀ⱼ is true, V = R, so the FDR is the
probability of rejecting any null at all: at most a fraction q of pure-noise
fits select anything.

## Permutation selector (default)

**Statistic.** |Pearson correlation| (regression) or eta-squared
(classification) between each candidate and the target: a fixed function of
the data, which a permutation test needs. Statistics that re-tune themselves
on the observed target, such as a cross-validated lasso penalty, would break
the test unless the tuning were repeated inside every permutation.

**P-values.** The add-one estimator `(1 + #exceedances)/(B + 1)` (Phipson &
Smyth, 2010) gives a finite-sample p-value that is never zero. The selector
counts a permutation as an exceedance when its statistic is at least the
observed value, allowing a relative tolerance of `1e-12` for numerical
ties. If all B permutations tie, the p-value is 1. Its floor `1/(B+1)` must
reach the correction's first threshold, `q/m` for Benjamini–Hochberg and
`q/(m c(m))` for Benjamini–Yekutieli, so B is raised to twice that bound,
capped at `max_permutations`. When even the cap cannot meet it, the selector
warns, and an empty selection then means an exhausted budget, not an absent
signal.

**Null.** Marginal independence. A near copy of a true signal is not
independent of the target, so rejecting its null is a *true* discovery;
near copies are removed by the search's `redundancy_threshold`, not by the
screen.

**Multiplicity.** The estimators default to Benjamini–Yekutieli, valid under
any dependence among the p-values. `PermutationSelector` used on its own
defaults to Benjamini–Hochberg, valid under positive dependence (PRDS).
Constructed candidates share parents, so PRDS cannot be taken for granted, and
the estimators take the stricter correction. On 100 pure-noise pipelines BH
selected something in 7 and BY in 1, both under the nominal 0.10
(`benchmarks/selector_calibration.py`). A selector *instance* passed to an
estimator keeps its own correction and `target_fdr`, and the estimator warns
when they differ from its own.

**Measured.** Gaussian designs with 300 rows, 25 candidates of which 5 carry
signal, 100 trials, at nominal 0.10: BH realised 0.084 ± 0.012 against its
ceiling of q·m₀/m = 0.080, and BY 0.018 ± 0.005, with power 1.00. At 0.05
and 0.20 BH realised 0.046 ± 0.008 and 0.161 ± 0.016 against ceilings of 0.040
and 0.160. Each is within one standard error of its ceiling, and the three
come from the same 100 designs, so they rise and fall together. The script
stops with an error if a ceiling falls below a realised rate's 95% interval.

**What the marginal null cannot see.** A term can matter jointly yet be nearly
independent of the target on its own: a centred quadratic `(c − 0.5)²` adds
almost no correlation until its partner is fitted. The screen has little
power to reject the null for such a term. On Friedman #1 it never rejected
the null for `c`. A least-squares fit on the terms the screen admitted
reached R² 0.874, against 0.960 on the full depth-2 basis
(`benchmarks/friedman_decomposition.py`).
Joint selection would recover such terms but certify nothing; that trade is
the design.

## Knockoff selector

**Fixed-X** (Barber & Candès, 2015), used when `n > 2p`, makes no assumption
on the features, so constructed columns are fine. Its guarantee needs a
linear model with Gaussian noise of constant variance. The tests check the
knockoffs' defining identities to numerical precision. Constant and linearly
dependent columns are left out of the construction, get `W = 0` and are named
in a warning.

**`s_method`.** The default, `"equicorrelated"`, gives every knockoff the
same distance from its original, so one tight group of near copies, common
among constructed candidates, makes every knockoff nearly equal its original.
`"ci"` (Liu & Rigollet, 2019) sets each distance from the share of the column
the others leave unexplained; the guarantee is the same. On 76 constructed
columns knockoff+ power rose from 0.000 to 0.217
(`benchmarks/knockoff_s_method.py`).

**Statistic.** The lasso-path signed maximum, computed from the inner
products `[X X̃]'[X X̃]` and `[X X̃]'y` alone, as the fixed-X guarantee
requires. At q = 0.2 it realised 0.135 to 0.180 on three Gaussian designs.
On the design with correlated columns its power was 0.48, against 0.82 for a
cross-validated statistic the guarantee does not cover.

**Model-X Gaussian** (Candès et al., 2018), used only when `n ≤ 2p`, assumes
jointly Gaussian features, which constructed features are not; a warning is
recorded, and the permutation selector is the better choice there.

**Offsets.** `offset=1` (knockoff+) carries the finite-sample guarantee and
realised 0.170 at nominal 0.20; it cannot select anything with fewer than
`1/q` candidates, and warns on such designs. `offset=0` controls only a
modified FDR and realised 0.260. When knockoff+ selects nothing but
`offset=0` would have, the warning says so.

## Selective inference: why the estimators split their data

The search keeps candidates *because* they correlate with the target on its
rows, so p-values computed on those rows are too small. By default the estimators search on half of the training rows and screen on
the other half (`selection_holdout=0.5`), so the screen tests a fixed set of
formulas, as its guarantee requires. On small tables (roughly fewer than 100
rows) splitting reduces discovery power; below 20 rows the estimator falls
back to shared rows automatically, and callers who prefer full-sample search
over the guarantee can set `selection_holdout=None`. With the holdout
disabled, `fdr_controlled_` is `False`.

Measured end to end (`benchmarks/calibration_study.py`, 200 replicates at
nominal 0.10, 500 rows, a law in two of six columns): no false discovery,
a 95% upper bound of 0.015 on the true rate, power 1.000, and nothing
selected in 60 pure-noise replicates. The signal is strong there, so read
it as a check that the split works, not as a measure of power.

### Search options

Every search option changes only which formulas reach the screen. They are
built, and any constant inside them fitted, on the search rows; the selection
rows receive them as a fixed set. The guarantee is therefore unchanged, and
each option was measured on pure-noise designs, fitted with and without it on
the same data:

| option | default | share of pure-noise fits with any false discovery, without → with | source |
| :-- | :-- | :-- | :-- |
| `fitted_ops` (four operators) | on | 0.015 to 0.020, either way, on four designs; no fit differed | `benchmarks/search_stress/results/fitted_ops/` |
| `magnitude_slots` | on for regression | 0.015 to 0.025, either way, on four designs | `benchmarks/search_stress/results/magnitude_slots/` |
| `residual_slots` | off | 0.015 to 0.020, either way, on four designs | `benchmarks/search_stress/results/residual_slots/` |
| `angle_columns`, `sin`, `cos` | off | 0.015 to 0.020 → 0.010 to 0.020 on four designs | `benchmarks/search_stress/results/angles/` |
| `categorical_columns` | off | 0.010 to 0.020 → 0.015 to 0.035 on three designs; 0.010 → 0.025 for a classifier | `benchmarks/search_stress/results/categorical/` |

Each design has 200 replicates. With `categorical_columns` the rates are a
little higher on all four of its designs (13 fits had a false discovery with
the option only, 5 without it only), though the exact paired test fails to
reject equal rates (p = 0.096); every rate is far under the nominal 0.10. The
end-to-end study above gives the same result with `fitted_ops` and
`magnitude_slots` on as off. `sign_shift` (a fitted operator),
`max_search_rows`, `units` and the choice of `unary_ops` and `binary_ops` act
the same way and were not measured separately.

### Whole equations (`exact_form`)

For regression the default also fits a whole equation from short fixed lists
of terms ([Exact formulas](settings.md#exact-formulas-exact_form)). Its terms
are chosen on the search rows, like any candidate, but are tested
differently: each one given the others, by the conditional test of
`certify_test="conditional"`, because a term that matters only beside the
others can be independent of the target alone. Their p-values enter one
step-up correction with the search's candidates, so `target_fdr` covers both.

**What this changes.** The null for such a term is that, given the
equation's other terms, it adds nothing linear, and its p-value is
approximate: the test becomes exact as rows grow. A fit that screened a whole
equation therefore controls the FDR approximately, where the search's
candidates alone are controlled in finite samples. The rows of
`selection_report_` tested this way list the other terms under `given`.
`exact_form=False` leaves the whole equation out and keeps the finite-sample
guarantee for the whole screened set.

On four designs with 600 replicates each (pure noise, and a linear, a
skewed-noise and a curved law beside an unrelated column), the measured false
discovery rate was at most 2.3% with whole equations and 2.8% without them,
both on pure noise, against the nominal 10% (`benchmarks/exact_form/`). The
rounding of constants comes after the selection and changes coefficients only.

**Where the approximation is poor.** The hard cases are terms that few rows
determine. For a term with a true coefficient of zero that is nonzero on a
tenth of the rows, under skewed noise that is larger there, the share of
p-values at most 0.05 was 15% on 50 selection rows, 8% on 200 and 5% on 1,000.
For a term with a long tail, under noise that grows with it, it was 16%, 11%
and 8%. On three easier designs it was 5 to 6%, except 8% for a rare term on
50 rows (`benchmarks/conditional_test/`). Few such terms are printed, since a
whole equation is used only when every one of its nulls is rejected and its BIC
is smaller, but read their p-values as approximate.

`fit_report` and `screen_equation(test="conditional")` run the same test with a
floor: no p-value is below Student's on the rows that determine the term. That
gives 5 to 6% for the long tail and 10%, 7% and 5% for the rare, skewed term.

## Columns inside a term (`input_test`)

The screen's null is that a term is independent of the target, so
`(x0*x1)/(x1 + x8)` is a true discovery when `y = x0*x1`: `x0*x1` carries it,
however unrelated `x8` is. `input_test=True` tests each column inside each
candidate that reads more than one. The column's rows are permuted wherever it
occurs, and the screen's statistic is recomputed. The null for a column is
that it is independent of the target and of the candidate's other columns;
under it, with independent rows, the p-values are exact. The screen's
correction runs across every (candidate, column) pair, and a screened term is
dropped before parsimony when the test fails to reject the null for any of its
columns. `input_report_` lists every pair, with `null_rejected` marking the
pairs whose null was rejected.

`input_test="equation"` (regression) tests each column given the whole
equation instead: the forward step chooses and fits the equation on the
search rows, and on the selection rows each column is permuted with the
coefficients held fixed, the statistic being the mean squared error.
`input_test_equation_` records the equation tested. When a whole equation was
fitted, its columns are tested in the same way, a column in both
equations gets twice the smaller of its two p-values, and the whole equation
is used only when the null of every column it reads is rejected.

When either test would leave no certified term, it is not applied: the fit
uses the certified terms as if `input_test` were off, warns, and `fit_report()`
names the columns whose null was not rejected.

This matters more than the screen's low error rate suggests. On 130 physical
laws, each with three junk columns added, the share of equations of the
search's terms (`exact_form=False`) that read a junk column was 22.1%, 33.8% and 95.4% at 1%, 10% and
100% noise, since a term such as `x0*junk` is associated with the target
through `x0`. With whole equations and `input_test="equation"`
it was 0.8%, 0.8% and 13.6% (`benchmarks/exact_form/`).

Measured on 20 seeds of `y = x0*x1` among 10 junk columns, `input_test=True`
cut the printed equations with a junk column from 14 to 1, with held-out R²
unchanged. On 12 real datasets held-out score fell on 7, by 0.04 at most, and
fits took 3.7 times as long (`benchmarks/three_settings/`).

A junk column correlated with a real one is not null in this sense, so its
null can be rejected and the term kept; testing it given the other columns
would need a model of the column given the others. The screen's guarantee is
unchanged and still covers the screened set.

## Parsimony within the screened set

Three things can be wanted of the printed equation: that it be short, that
the guarantee cover its terms, and that it cost no rows. Any two are
available together:

| setting | short | guarantee covers the printed terms | costs rows |
| :-- | :-- | :-- | :-- |
| `parsimony="forward"` (default) | yes | no: it covers the screened set | no |
| `parsimony=None` | no | yes | no |
| `parsimony_holdout` | yes | yes | yes |

[Choosing a setting](settings.md) compares them on the same data, beside
`parsimony_alpha` and `input_test`.

**The default** applies greedy forward selection *within* the screened set,
on the rows the screen used, so the guarantee covers the set the terms were
drawn from, not the terms kept. `equation()` says so whenever terms were
dropped:

```text
y = (x0 * x1)   [1 of 26 certified terms; parsimony=None prints every term it certifies]
```

`fdr_scope_` records the same for code. `selection_report_` keeps the whole
screened set with each candidate's p- and q-value, and `fdp_inflation_`
reports |S|/|S'|, the factor by which pruning could inflate the false
discovery proportion: the count of false discoveries cannot rise, but the
proportion can.

**`parsimony=None`** prints the whole screened set, without a whole equation,
so the guarantee covers what is printed and `fdp_inflation_` is 1.0. On wide data the equation runs to
dozens of terms.

**`parsimony_holdout`** splits the selection rows again. Screening and the
forward step use the first part; the terms they keep, now a fixed set, are
re-tested on the part held back, and terms whose null the re-test fails to
reject are dropped. The guarantee then covers the printed terms, and
`equation()` prints no subset note. It suits a few hundred rows or more; below
about a hundred, `parsimony=None` is the better choice. When no term's null is
rejected, the whole screened set is returned rather than a pruned subset. Over
48,000 fits (`benchmarks/parsimony_holdout/`) the printed equation's realised
FDR stayed far below q: 0.009 to 0.018 at q = 0.1 on pure noise, and no term
built only from distractors in 3,200 fits per level, planted and proxy designs
together. The re-test does not remove terms that ride on a true one, such as
`(a*b/c) * x7`, because such a term is related to the target; the next two
options are for those.

**`certify_test="conditional"`** re-tests each printed term given the others,
with a Freedman–Lane permutation test (Freedman & Lane, 1983): the target and
the term are residualised on the other terms, the target's residuals are
permuted, and the statistic is the term's coefficient over its HC3 standard
error (MacKinnon & White, 1985). The null is that the term adds nothing
linear given the other printed terms. The p-values are approximate: the
permuted residuals are estimated, so nearly but not exactly exchangeable
(Anderson & Robinson, 2001; Winkler et al., 2014), and studentising keeps the
test valid as rows grow when the error variance depends on a term (DiCiccio &
Romano, 2017). Regression only. After the forward step it needs
`parsimony_alpha`, and raises a `ValueError` without it; with
`parsimony=None` it does not. Under the global null, with heavy-tailed errors
whose scale grows with a term, at least one null was rejected in 5.7% and
6.1% of data sets at q = 0.1 with the default correction, on 45 and 150 rows
(`benchmarks/conditional_hc3/`).

**`parsimony_alpha`** (off by default) is a stopping rule, not a guarantee.
The forward step's tolerance, `parsimony_tol`, lets in terms that only fit
noise: the best of many remaining terms gains about 0.01 to 0.03 of R² by
chance, against a tolerance of 0.001. With `parsimony_alpha` the step also
stops at the first term whose gain the test fails to reject as no larger than
the best gain the remaining terms reach against noise, using 200
wild-bootstrap draws of the residual (Fan & Zhou, 2016). It rejected in 4% of
400 null trials at level 0.05. On a planted law with signal to noise 1 it cut
the printed terms from 18.4 to 1.1 and the share of terms outside the law from
0.703 to 0.048, with power 0.890 and 0.875
(`benchmarks/parsimony_holdout/results_alpha/`). Combined with
`parsimony_holdout=0.3, certify_test="conditional"` that share was 0.07 to
0.09 at signal to noise 1 and 0.000 at 3. On real data it costs accuracy: real
targets carry many modest effects, and held-out score fell by more than 0.005
on 9 of 12 datasets, tips from 0.470 to 0.405 (`benchmarks/three_settings/`).
Use it to look for a short law, and leave it off for prediction.

**The equation list.** `equations()` and `equations_` record the forward path
through the whole screened set, one equation per number of terms. The
guarantee covers only the last, which is the screened set, and, under
`parsimony_holdout`, the re-tested equation. An equation picked from the list
after reading it is not covered; the list says so in its last line.

For regression, [size costs](guide/printed-equation.md#charging-for-equation-size)
adjust candidate ranking during search (`beam_penalty`) or the subset chosen
by forward selection afterward (`node_penalty`). Neither gives the subset a
new FDR guarantee; the ordinary scope rules still apply.

### What the default costs

Each study below was run at the default settings twice, with
`parsimony="forward"` and with `parsimony=None`, on the same data and seeds.
ΔR² is the default minus `parsimony=None`, so a negative number means the
short equation fits worse:

| study | fits | mean ΔR² | worst ΔR² | terms, `None` ÷ default |
| :-- | --: | --: | --: | --: |
| end-to-end calibration | 260 | −0.0001 | −0.0003 | 25.0× |
| known-formula and stress suites | 18 | +0.0006 | −0.0066 | 26.1× |
| Feynman physics panel | 24 | −0.0008 | −0.0058 | 32.4× |
| Friedman #1 | 6 | −0.0113 | −0.0265 | 4.0× |

The short equation costs under a thousandth of R² on average where the
target is a few strong terms, and about a hundredth on Friedman #1, whose
target is a sum of five effects of different sizes. `fdr_controlled_` never differed
between the two settings, and the end-to-end calibration's figures are the
same at both. R² is held out in every study but the calibration, which fits
and scores on the same rows (`benchmarks/parsimony_cost.py`, records in
`benchmarks/parsimony_cost_defaults/`).

Pruning was never observed to inflate the realised false discovery
proportion. That is an observation, not a theorem: |S|/|S'| is the only bound,
and it is weak. Greedy forward selection ranks terms by what they add, and a
null term adds nothing, so it tends to be dropped first. In a stress where
the screen was made to reject many true nulls (nominal q = 0.5, 300 trials),
the screened set realised FDP 0.397 and the pruned subset 0.000.

## Association is not generalisation

The screen bounds the expected share of screened formulas unrelated to the
target. It does not say that the model built from them generalises: a true
discovery can carry extreme leverage, such as a reciprocal near its pole. A
negative held-out R² (regression), or held-out accuracy below the majority
class (classification), on the selection rows raises a `DegenerateFitWarning`.
New rows can also reach a pole the training rows stayed clear of: the search
rules out quotients whose denominator comes near zero, and `predict` and
`transform` raise an `ExtrapolationWarning` for a row far outside a feature's
training range. Neither touches the screen; see [New rows beyond the training
data](guide/data.md#new-rows-beyond-the-training-data).

## When no null is rejected

When the screen rejects no null, the default (`on_no_discoveries="empty"`)
uses no constructed features: the model falls back to an intercept (the
training mean, or the class prior), `fdr_controlled_` is `False`, and a
`NoDiscoveriesWarning` is raised. `"fallback"` uses the unfiltered search
output, also with `fdr_controlled_ = False`; `"raise"` raises. In every mode,
check `fdr_controlled_` before treating the features as vetted.
