# Should the penalized path stop before backward elimination?

> **Note for 0.10.0.** This study ran on the development branch of
> 0.10.0. P used `equation_selection="path"`, and backward elimination
> was `equation_selection="backward"`; both were removed before the
> release (`531ad82`). `node_penalty` and `beam_penalty` remain.

**Keep the existing default.** Skipping backward elimination improved
mean test R² in every new family. It also raised median size from 39
to 49 nodes. The resulting fit, P, used `node_penalty=0.0001`,
`beam_penalty=0.002` and `equation_selection="path"`. It still lost
too much accuracy against the default to meet the
[predeclared requirements](PROTOCOL.md).

The [results](RESULTS.md) cover eight settings on 864 paired outer
splits from 432 independent pools. The [reproduction instructions](REPRODUCE.md)
include an offline browser for individual fits.

| Method | Mean R² | Mean Δ vs A | Median Δ vs A | Median nodes | Median terms |
| --- | ---: | ---: | ---: | ---: | ---: |
| A, default | 0.81494 | 0 | 0 | 115 | 12 |
| J, both costs | 0.81264 | −0.00230 | −0.00104 | 81 | 8 |
| Q, costs and reserve only | 0.80618 | −0.00876 | −0.00285 | 87.5 | 9 |
| C, ordinary validated path | 0.80720 | −0.00774 | −0.00321 | 61 | 6 |
| P, costs and validated path | 0.80253 | −0.01241 | −0.00510 | 49 | 5 |
| H, costs and backward elimination | 0.79826 | −0.01668 | −0.00743 | 39 | 4 |

## Decision

1. **P versus H.** Mean paired R² improved by 0.00427 with a 95%
   interval of [+0.00282, +0.00592]. The median change was zero.
   Predictions matched on 371 splits. P gained over 0.005 on 175 and
   lost over 0.005 on 68. The original structural recovery count was
   zero for both. The numerical recovery threshold passed, but zero
   matches give little information about preservation.
2. **P versus J.** P used 35.1% fewer total nodes and the median fell
   from 81 to 49. This passed the size requirement. Its mean R² fell
   by 0.01011 [−0.01425, −0.00609].
3. **P versus A.** P used 53.5% fewer total nodes. Its mean R² change
   was −0.01241 [−0.01639, −0.00858]. Both the median and mean losses
   exceeded their limits of 0.005 and 0.002. P lost over 0.005 on
   434 splits, including both splits in 114 pools. In 54 of 432 pools
   the mean loss exceeded 0.05, against a limit of 5% of pools.
   The family and family-by-size checks also failed.

The [decision](decision.csv) requires all three. The new combination
remains available through existing parameters. No estimator change or
preset is warranted. J had the smallest average loss among these
penalized variants, but also exceeded the mean loss limit here. It
had met that limit on the [previous laws](../complexity_ablation/README.md).
The difference between panels argues for testing on representative
training folds before choosing either penalty.

## Where the loss came from

For every split the score change from A to P is the sum of three
steps. The table reports their means. Intervals resample whole pools.

| Step | Mean ΔR² | 95% interval |
| --- | ---: | ---: |
| J − A, both costs | −0.00230 | [−0.00444, −0.00012] |
| Q − J, reserve and reassign | −0.00645 | [−0.01046, −0.00258] |
| P − Q, select a prefix | −0.00365 | [−0.00546, −0.00185] |
| H − P, add deletion | −0.00427 | [−0.00592, −0.00282] |

The largest mean loss preceded validation scoring. Q − J combines the
effects of having fewer rows and reallocating observations between
search and screening. The previous study separated these effects.
This comparison cannot attribute all of Q − J to reduced sample size.
At 96 training rows Q − J averaged −0.01583. At 1,536 it was −0.00064.

Prefix selection and deletion each cost accuracy even when the screen
was held fixed. P changed Q's terms in 641 fits. Among the 369 with a
higher inner R², the average inner gain was 0.03553 and the average
outer loss was 0.00595. H changed P's terms in 493 fits. Among the
349 inner gains, outer R² fell by 0.00862 on average.
The [score comparison](validation.csv)
conditions on choices already made. Sampling noise and the final
coefficient refit both influence the gap.

Adding the two costs to ordinary prefix selection (P − C) reduced total
nodes by 21.3% and lost 0.00467 R² [−0.00663, −0.00297]. The extra
benefit of skipping deletion with costs versus without them was only
+0.00067 [−0.00063, +0.00197]. The [interactions](interactions.csv)
give little evidence of a special advantage from combining the costs
with validation.

### When the comparison changes

- P gained 0.00823 over H at 96 training rows and 0.00131 at 1,536.
  Relative to A it lost 0.01879 and 0.00863 respectively. P beat H
  most on reciprocal roots and least on the exposure law. P's mean
  loss against A was largest for the log cusp (0.03241) and resonance
  (0.02421). Losses against A were similar at six and 96 predictors.
- On the worst P − A split, a log cusp with 96 observations, 96 inputs
  and measurement error, A screened in 48 terms and kept 25. J kept
  23. Q, P and H had empty screens. The 0.77742 loss was already
  present before pruning.
- The worst P − Q loss occurred on a noise-free damped wave with 96
  observations and 96 inputs. P took a single term from Q's 25 and
  lost 0.28931. H returned the same score. On a noisy resonance with
  six inputs, deletion instead raised test R² from 0.3894 to 0.5411.
  [Each split](splits.csv) includes its companion result.

## What was held fixed

The [protocol](PROTOCOL.md) and [runner](run_path.py) were committed
before testing the new laws. P was the only candidate. All methods
use Beamfeat 0.9.1's existing search, BY screen at 0.10 and final
coefficient refit on every outer training row. Only the training
partition and an estimator seed reach the fit. The two fixed costs
are 0.0001 per forward node and 0.002 per beam node.

| Allocation and selection | Without costs | With costs |
| --- | --- | --- |
| Full allocation, ordinary forward stop | A | J |
| Reserve a fifth, ignore validation scores | B | Q |
| Choose a prefix on the reserve | C | P |
| Also try refitted deletions | D | H |

B and Q exist only to measure the reserve. Q, P and H use identical
search rows, screening rows, screened features and ordinary forward
order. P and H see the same validation scores for all prefixes. The
runner checks these identities on every split. A shorter equation may
include a different set of terms after deletion.

Each of eight [new core laws](fresh_laws.py) has sparse, weak and
strong versions. The latter two add a root interaction and a log
term, with their scale set on a separate calibration draw. Each law,
strength, width, training size and nominal noise level supplies one
independent pool. Two half splits of each pool can overlap. The
intervals resample whole pools within fixed laws and sizes. They do
not quantify how much performance might vary on an entirely different
set of laws. Disturbance and correlation subgroups are descriptive.

All size comparisons use full, unrounded equations. Structural matches
ignore an intercept and free scalar factors. Some reference laws
extend beyond the default operator menu. The [measurement details](../complexity_ablation/METHODS.md)
give the error, recovery and discovery definitions.

## Did the equations recover the laws?

The original structural test matched a single imbalance split under A,
B, C and D, and none under J, Q, P or H. That result is too sparse to
establish recovery equivalence. It also exposed a limitation of the
test. It removes scalar factors and intercepts without always recognizing
a term written in another algebraic form.

For example, if `g = 1 / (1 + a/b)`, then `1 − 2g = (a − b) / (a + b)`
on these positive inputs. The two features `a*c` and `a*c − b²` can also
represent the discriminant through `−3*a*c − (a*c − b²)`. We therefore
added a separate [algebraic check](recovery_check.csv) after the main
analysis. It does not enter the decision.

| Method | Eligible for the audit | Imbalance | Discriminant | Total proven |
| --- | ---: | ---: | ---: | ---: |
| A | 45 | 16 | 0 | 16 |
| B | 42 | 16 | 0 | 16 |
| C | 120 | 18 | 0 | 18 |
| D | 144 | 18 | 3 | 21 |
| J | 85 | 0 | 0 | 0 |
| Q | 79 | 0 | 0 | 0 |
| P | 155 | 0 | 0 | 0 |
| H | 183 | 0 | 1 | 1 |

Each method had 864 fits. The audit covered the 853 fits across methods
that used exactly the true input set and between one and the reference
number of terms. It proved 72 representations across the
eight methods, including the four original matches. All occurred on
two laws. The polynomial check permits free linear weights and an
intercept on the common domain. **None of the 72 fitted equations had
exactly the required coefficients and intercept.** The check cannot
rule out other identities or show what happens on unrelated families.
The data give no reason to prefer the penalized path for recovery.

## How the earlier real splits change the interpretation

These are the original 120 splits. Score changes are paired means.
Sizes are medians of the five-split dataset medians. The two wide
studies share some source data. They use different allocations and
model seeds, so their results stay separate.

| Study | Splits | P − H | P − A | Q − J | P − Q | Median nodes A / J / P / H |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nine wide datasets, 75/25 | 45 | −0.00014 | −0.02975 | −0.01189 | −0.01511 | 102 / 73 / 44 / 32 |
| Five wide datasets, 70/30 | 25 | −0.19464 | −0.29176 | +0.53553 | −0.22370 | 138 / 109 / 41 / 32 |
| Independent suite, real | 20 | +0.00958 | −0.01371 | −0.00010 | −0.00445 | 148 / 97 / 59.5 / 54.5 |
| Release suite, real | 30 | +0.01202 | −0.01501 | +0.00104 | −0.00932 | 73 / 48 / 25 / 21.5 |

On the nine wide datasets P lost to both A and C in all nine dataset
means. Its mean loss against A was 0.02975 [0.00941, 0.05535].
P and H returned identical predictions only 14 times in 45 splits.
P had 13 gains and eight losses above 0.005 relative to H. The mean
difference was close to zero because some of the losses were larger.

Three cases explain why the average can be misleading.

- **BlogFeedback, wide split 1.** Reserving rows changed J's 0.5102
  to Q's 0.0709. P improved to 0.1664 and H to 0.2374. Most of the
  initial loss preceded equation choice.
- **Riboflavin, wide split 1.** On 11 validation rows, selecting three
  of 15 terms raised R² from 0.3642 to 0.4417. Test R² fell from 0.5313
  to 0.1235. H returned the same predictions. The prefix step alone
  reproduced this failure.
- **Eyedata, 70/30 split 2.** P retained the feature
  `(x184 / x59) / (x133 - x157)` in a 16-term equation. Its maximum
  absolute value was 0.397 on training rows and 7.545 on the test
  set. One row contributed 95.6% of squared error. H removed that
  feature and kept four terms. Test R² went from −4.2285 to 0.6597.
  This case dominates P − H for the five wide datasets. The median
  paired change was zero. Both models returned finite predictions.

There were no undefined predictions from Q, P or H on these 120 splits.
The [individual fits](earlier.csv) and [dataset summaries](previous.csv)
include every regression. Each earlier dataset's first split reproduced
the archived C score and node count. No test result was used to change
a cost, tolerance or allocation.

## Reliability and cost

- All 6,912 signal fits and 1,152 control fits returned finite predictions.
  Among 120 independent global-null pools, the screen selected a feature
  in two pools under A and four each under P and H. The Wilson interval for
  P was 1.3–8.3% at a target of 10%. No inflation was detected on this
  null. On signal data, no screened feature used only known independent
  irrelevant inputs. That is a lower bound on false rejections.
- A included at least one extra input on 65.6% of splits, P on 44.9%
  and H on 39.2%. A feature containing irrelevant inputs can still be
  associated with the response. Screening controls the full rejection
  set under its assumptions. A selected subset has no new guarantee.
- On 48 splits with the same outer rows and three estimator seeds, the
  mean within-split standard deviation of test R² was 0.0213 for A,
  0.0162 for J, 0.0283 for P and 0.0302 for H. The corresponding mean
  feature Jaccard indices were 0.154, 0.206, 0.162 and 0.162.
- All 480 uncached profiles reproduced the original outcomes. The
  median paired CPU ratio on the signal panel for P was 0.93 relative
  to A and 1.05 relative to H. Median peak process memory was 158.6 MiB
  for P and 160.1 MiB for A. Small timing differences are sensitive
  to machine load. This comparison does not establish a runtime benefit
  from skipping deletion.

The [full estimates](groups.csv) include prediction errors, unrounded
node counts before and after symbolic factoring, stability and resource
measurements. The [controls](control.csv) include 24 near-constant
pools. For a shorter display of the same prediction function, the
[separate factoring option](../symbolic_simplification/README.md)
avoids another round of term selection.
