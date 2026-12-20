# Choosing smaller regression equations in 0.9.1

> **Note for 0.10.0.** "0.9.1" was the development name of 0.10.0. The
> arms that choose a validated prefix (`equation_selection="path"`) or
> eliminate terms backward (`"backward"`, with `validation_fraction` in
> AD) measure options removed before the release (`531ad82`). The light
> forward and beam costs of J
> (`node_penalty=0.0001, beam_penalty=0.002`) are in 0.10.0.

**Keep the existing defaults.** The best supported way to shorten a
fit without changing predictions is to factor the exported equation.
When fewer fitted terms matter, try a light forward cost plus a beam
cost and compare against the default on training folds. Keep backward
elimination optional.

A [follow-up on eight new laws](../penalized_path/README.md) tested
both costs with validation of the forward path. Skipping backward
elimination improved mean test R² on all eight laws. The validated
path still missed the accuracy requirements against the default.

The one candidate nominated for independent evaluation passed every
[predeclared criterion](final_gates.csv) on the six new laws. It used
`node_penalty=0.0001`, `beam_penalty=0.002` and the ordinary forward
path. It needed no additional validation rows. This is evidence for a
useful setting on the simulated problems. A general default would also
affect wide, real and extrapolating data. The [historical checks](#checks-on-earlier-datasets)
show repeated losses there, including failures on nearly singular
ratios. Those checks are secondary evidence and did not change the
candidate or the criteria.

## Independent evaluation

| Method | Mean R² | Paired mean Δ | Paired median Δ | Median nodes | Median terms | Structural matches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A, default | 0.85869 | 0 | 0 | 69 | 6 | 18 |
| B, reserve only | 0.85440 | −0.00430 | 0.00000 | 65.5 | 6 | 15 |
| C, prefix | 0.85310 | −0.00559 | −0.00176 | 35 | 3 | 30 |
| D, backward | 0.85114 | −0.00755 | −0.00245 | 31 | 3 | 30 |
| J, light + beam | 0.85788 | −0.00081 | 0.00000 | 46.5 | 5 | 21 |

J reduced total nodes by 32.1% (95% interval 29.3–35.0%) and the
median by 32.6%. Its paired mean change had a 95% interval of
[−0.00159, +0.00002]. There were 64 losses and 44 gains larger than
0.005 in 432 splits. Five pools lost more than 0.005 on both splits.
No pool lost over 0.05 on average. The worst single loss was 0.06068.
Median paired CPU and peak process memory ratios were 0.97 and 1.00.
These measurements support comparable cost. They do not establish a
speed improvement.

D passed the median tolerance of 0.005. It failed the mean, lower
confidence bound, family, family-by-size and large-loss criteria. Its
median hides 151 losses above 0.005, including losses on both splits
in 29 of 216 pools. The same R² tolerance on the **inner** validation
set places no bound on loss on new data.

The [protocol](PROTOCOL.md) fixed the comparisons and acceptance criteria.
Six development laws supplied 432 paired splits. Three other laws supplied
216 validation splits. Only the light node cost with beam cost (J) passed
both stages. We [fixed that choice](DECISION.md) in `ff186e6` before
generating any final fits. The 432 final splits use six new laws and
216 new data pools. Changing the random seed on an old equation would
not test transfer to a different law.

The [results](RESULTS.md) give all 19 settings, including unsuccessful
alternatives. The [methods](METHODS.md) explain what the comparisons
identify. The [reproduction instructions](REPRODUCE.md) include a
standalone browser for individual splits. The adaptive, cross-fitted,
one-standard-error and Pareto variants stay in the benchmark code.

## Where the losses come from

Every method gets the same outer training and test rows and the same
estimator seed. The scaler, ridge strength and selected coefficients
are refitted on **all** outer training rows. Holding data back affects
which features reach that refit.

- **Reserve only (B − A).** B sets aside the same fifth of the data as
  C and D and ignores validation scores. Mean R² fell by 0.00059 on
  development and 0.00329 on validation. Neither comparison alone can
  establish the cost of losing rows. The split also moves observations
  between search and screening.
- **Row reassignment (R − A) and sample loss (B − R).** R restores
  both subsets of the reserve to their original sample sizes. Comparing
  B to R holds the allocations of all retained rows fixed. This cost was
  −0.00267 on development and −0.00937 on validation. A favorable change
  of allocation (+0.00207 and +0.00608) masked some of it. There is no
  reason to expect reassignment to help on average.
- **Search and screening.** Reducing only search cost 0.00445 and
  0.00766 on the two panels. Reducing only screening cost 0.00009 and
  0.00725. The interaction was +0.00187 and +0.00555. Simply adding the
  isolated losses overstates the joint cost. The screening rows also
  determine the forward path.
- **Forward prefixes (C − B).** Choosing a shorter prefix cost 0.00171
  and 0.00179 on average. It removed about 55 nodes per fit on both
  panels and raised structural matches from 45 to 77 and 13 to 21.
- **Refitted deletion (D − C).** Deletion cost another 0.00168 and
  0.00350. The paired 95% intervals were [−0.00288, −0.00043] and
  [−0.00624, −0.00070]. Structural matches went from 77 to 76 and
  stayed at 21. Most of the improvement in recovery came before deletion.

In validation, D and C had a median paired difference of zero. Their
predictions were identical on only 61 of 216 splits. D returned fewer
terms on 130, exchanged terms at equal length on 18 and used more on 7.
It starts from the highest-scoring prefix, which may be longer than
the one C chose. Its deletions need not produce a subset of C.

### Individual regressions

Two validation cases illustrate the distinction. The [flagged losses](validation_losses.csv)
include the companion split of each pool.

- On a log product with 96 rows, 96 inputs and heteroscedastic noise,
  A screened in 14 features. R, B, C and D screened in none. The full
  0.399 loss occurred at reassignment. On the other split D gained
  0.422. A different log-product pool with outliers lost 0.350 and
  0.322 across its two splits. Both involved substantial changes
  before pruning.
- On a noisy reciprocal sum with 96 rows and measurement error, C kept
  `1/(x0 + x1)` among four terms. D chose three and dropped that term.
  R² fell from 0.767 to 0.635 despite the identical 50 screened features.
  On the companion split deletion gained 0.011. A severe regression
  can occur after removing very little.

On development, removing at least half of C's terms was costly. On
validation the smaller reductions lost more on average. Grouping by
the size change conditions on the fitted result. It cannot show that
a fixed deletion limit would prevent these losses.

## What transfers to new laws

The final results change the interpretation of the reserve. Reassigning
rows at full size cost 0.00724 on average. At fixed allocation, reducing
both samples **gained** 0.00294 [−0.00112, +0.00781]. Smaller search
and screening samples can hurt, but their effect varied by panel. The
allocation effect also changed sign. The net change from reserving a
fifth was −0.00430 [−0.01188, +0.00271]. There is no stable fraction
of the loss to assign to fewer observations.

Choosing the prefix cost another 0.00130 [−0.00254, +0.00001].
Deletion then cost 0.00196 [−0.00329, −0.00087] with no further
structural recoveries. Its mean effect was negative on all three
panels with intervals below zero. This is the most consistent source
of extra loss. Across the final splits, C and D returned identical
predictions 245 times. Deletion halved the term count or more on 54
splits and lost 0.01083 on average there.

### Did the validation score warn us?

The [training-score replay](selection_summary.csv) recovered the original
choices of C and D on all 1,080 signal splits. On the final panel,
D changed C's features 187 times. On 142 of those it **raised** the
inner score by 0.02115 on average, yet lowered the outer score by
0.00473. Of the 58 test losses over 0.005 from deletion, 51 came from
changes that looked better on validation. Simply refusing a lower
validation score would leave most of these failures in that comparison.
A smaller tolerance could also change the search path, which this
diagnostic does not simulate.

For example, on the noisy logistic gate with 96 rows, 96 predictors
and outliers, D evaluated 432 subsets including prefixes on just 19
validation rows. It reduced 27 terms to four, raised validation R² from
0.749 to 0.860 and lost 0.168 on test. This is consistent with selecting
a lucky subset from many trials. The final coefficient refit and test
noise also contribute to the discrepancy.

The worst D loss had a different cause. On a noise-free absolute gap
with two weak additional terms and 96 rows by 96 columns, B screened
in no features on either split. D lost 0.815 and 0.281 relative to A
with no opportunity for pruning. J's worst loss came on another
absolute gap, with 1,536 rows. E and J each used eight terms and
scored 0.906. A and G used 15 and scored 0.967. The light forward
cost alone reproduced this regression.

### Conditions and alternatives

- D's final mean loss fell from 0.01031 at 96 training rows to 0.00404
  at 1,536. It was 0.00974 with 96 predictors and 0.00536 with six.
  D gained 0.00448 on sparse laws but lost 0.02194 with weak additions.
  The reserve accounted for 0.01694 of that loss. On laws with at least
  13 true nodes D lost 0.01455. Small, sparse and weak-effect groups
  did not exhibit a uniform ordering across panels.
- Correlated proxies amplified losses in development and validation.
  The ordering reversed on the final laws. The outlier group lost
  0.01961 with D, compared with 0.00229 for heteroscedastic noise and
  0.00263 with measurement noise. Disturbance, law and strength overlap
  in this design. These observations do not justify branching on them.
- The light node cost supplied most of J's reduction. E alone cut
  total nodes by 29.1% on the final laws. G alone increased them by
  0.4%. The node-by-beam interaction in R² was +0.00025
  [−0.00033, +0.00087]. J and E produced different predictions on
  197 splits, despite the small average difference. G changes the
  search, so removing it cannot be assumed harmless. F, the stronger
  cost, lost 0.01521 on validation and 0.00468 on the final panel.
  Combining deletion with both costs (H) gave 29 median nodes against
  D's 31 and still lost 0.00723 relative to A. Much of the size
  reduction overlaps.
- The adaptive reserve skipped small fits and improved on D on the
  final panel. It still lost 0.00526 against A. The one-standard-error
  rule shortened the most at the median but lost 0.00953. The Pareto
  weighting recovered some accuracy over C at the cost of nine more
  median nodes. Three-fold cross-fitting lost 0.00283 and used 3.71
  times the CPU. The sample- and residual-dependent cost gained 0.00027
  on the final panel after losing 0.00515 on validation. Neither it nor
  E qualified for nomination. A favorable descriptive result cannot
  substitute for independent confirmation.

## Checks on earlier datasets

These are exploratory. Some datasets occur under more than one split
protocol. Keep the rows separate. Scores are paired means over individual
splits. The last column gives the median of the dataset median node
counts in A, D and J, using the original full-precision export.

| Study | Splits | A R² | B − A | C − B | D − C | D − A | J − A | Nodes A / D / J |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nine wide datasets, 75/25 | 45 | 0.6684 | −0.01582 | +0.01619 | −0.01154 | −0.01118 | −0.00275 | 102 / 39 / 73 |
| Five wide datasets, 70/30 | 25 | 0.6433 | −0.05758 | −3.09311 | +1.53443 | −1.61626 | −0.60359 | 138 / 36 / 109 |
| Independent, real | 20 | 0.6163 | −0.00166 | −0.00643 | −0.00947 | −0.01756 | −0.00916 | 148 / 54 / 97 |
| Release suite, real | 30 | 0.6853 | +0.00167 | −0.01207 | −0.00380 | −0.01419 | −0.00673 | 73 / 33 / 48 |
| SRBench black box | 60 | 0.5837 | −0.00745 | −0.00892 | +0.01049 | −0.00588 | +0.01836 | 116 / 52 / 67 |
| SRBench first principles | 65 | 0.7902 | −0.00188 | −0.00400 | +0.00158 | −0.00430 | −0.02494 | 22 / 16 / 15 |

- On the nine wide datasets, D lost to C in **all nine dataset means**.
  The mean change was −0.01154 [−0.02153, −0.00406] with 18 split
  losses and three gains above 0.005. The reserve and prefix averages
  largely cancel. BlogFeedback split 1 went from 0.513 to −1.008 to
  0.304 to 0.128 across A, B, C and D. The median paired reserve change
  across all 45 splits was positive (+0.00388).
- Eyedata split 2 dominates the separate 70/30 comparison. A, B, C, D
  and J scored 0.016, −0.145, −76.118, −37.602 and −15.095. In J,
  `(x86 / x45) / (x41 - x123)` reached 15.45 on a single test row
  against a maximum of 0.59 in training. This row contributed 99% of
  the squared error. A kept the same term, with less extreme error.
  E alone scored −5.137 and G alone 0.039. D had a different small
  denominator on the same row. All predictions were finite. Counting
  undefined rows cannot detect this kind of extrapolation. J also had
  two undefined predictions on Communities split 2. Scoring uses the
  training mean on such rows.
- J reduced mean R² on eight of nine wide datasets and all six real
  release datasets. On SRBench its positive black-box mean conceals
  26 losses and 18 gains over 0.005. The median paired change was
  −0.00236. The first-principles median change was zero. On Kepler
  split 21962, A and E screened in `x0 * sqrt(x0)` and scored 0.99996.
  G and J had an empty screen and scored −0.03675. The beam cost
  changed which hypotheses reached the screen.
- The earlier [known laws](laws.csv) gave A, D and J the same 40 matches
  in 45 checkable cases. Fifteen had no reference list. Among all 60,
  the count with test R² above 0.999 fell from 50 to 46 under J. All
  four changes were on relativistic velocity. A threshold on prediction
  accuracy measures something different from symbolic recovery.

The [per-dataset changes](datasets.csv), [study intervals](previous.csv),
[real splits](real.csv), [SRBench splits](panel.csv) and
[original comparison](../backward_elimination/README.md) allow inspection
of those tails. The SRBench check kept the previous training-selected
grid choices fixed. No settings were chosen on these test scores.

## Recovery, calibration and stability

- On the final laws, A's 18 structural matches, J's 21 and C and D's
  30 all came from sparse absolute gaps and geometric means. J gained
  three and lost none relative to A. The paired recovery change was
  +0.69 percentage points [0, +1.62]. The check ignores an intercept
  and free scalar factors. No configuration passed the additional exact
  coefficient check on any signal split. The limited operator menu and
  conservative structural comparison constrain what this can show.
- BY screening at 0.10 used separate search and screening data. B, C
  and D had identical screened sets within each split. On independent
  pure-noise controls, A, D and J each had a rejection on 3/120 pools
  (95% Wilson interval 0.85–7.09%). D rejected on three different
  pools from A. These results show no detectable inflation under this
  null. They cannot establish general calibration.
- On the final signal panel, A and J each had one known false rejection
  and D had zero. We can label only features using solely independent
  irrelevant inputs as definitely null. The actual number may be higher.
  A returned an extra input on 64.6% of splits, J on 56.3% and D on
  36.8%. A term containing a real signal and an irrelevant column may
  still be associated with the target. The false discovery guarantee
  applies to the full screened set. A chosen subset needs its own
  certification to make that claim.
- All synthetic predictions were finite. The 24 near-constant pools
  gave mean RMSE 1.37 × 10⁻¹⁶ under A, D and J. On 36 development
  splits with [only the estimator seed varied](seeds.csv), the mean
  within-split standard deviation of R² was 0.00554, 0.01761 and
  0.00906, respectively. J improved mean pairwise feature overlap from
  0.334 to 0.438. More stable feature lists can accompany more variable
  predictions. Three seeds per split limit precision.

## Simplification without changing selection

`model.sympy_equation(simplify=True)` factors repeated products without
cancelling denominators. It changes neither prediction nor screening.
In the final panel it shortened 128 of 432 default exports, reducing
total nodes from 40,196 to 39,111 (2.7%). Savings vary with the
expression grammar. In the [larger export check](../symbolic_simplification/README.md)
987 of 3,030 exports became shorter. All tested finite-row masks
agreed. Subsequent symbolic manipulation or floating-point evaluation
can still change behavior near domain boundaries. Use `predict` for
scoring.

## Limits and decision

The study covers 23,256 method fits on 1,224 outer splits, including
the controls. Every one of 1,938 uncached resource refits had to
agree with its corresponding main fit on every recorded outcome
except timing. Intervals resample whole data pools within each fixed
law and training size. They do not capture uncertainty about which
laws future users will encounter. Subgroup intervals are descriptive
and unadjusted for multiple comparisons. Tests with 1,536 rows are
large relative to this experiment. Very large datasets, temporal
dependence and distribution shifts need separate evidence.

For a prediction-first workflow, keep A. For fewer fitted terms, J is
the only candidate to have passed all stages. Use it as an opt-in
comparison on representative training folds. C may be useful when
recovering a short law matters more than small prediction losses.
There is little evidence that adding D helps recover more laws.
The adaptive and cross-fitted variants remain research code.

The next useful test is a prospectively reserved real-data panel with
new sources and a check for extrapolation near small denominators.
The six final families have now been examined. They cannot serve as
an unseen panel for the next choice of settings.
