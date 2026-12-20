# Beamfeat tuning on the paper benchmarks

> **Note for 0.10.0.** 0.9.1.dev0 was the development name of 0.10.0.
> The compact and minimal settings were presets removed before the
> release (`531ad82`); write them as `beam_width=25` and
> `node_penalty=0.0003, beam_penalty=0.005`.

We compared v0.9.0 with 0.9.1.dev0 at d0a741a. The two new sweeps
add fitted sine and cosine at depths 2 and 3 to the six settings in
the shared grid. Trig 8 takes the highest mean validation R².
Trig 8 small chooses the smallest mean equation within 0.005 of it.
The same two selection rules apply to Shared 6 and Expanded 12.
The latter adds compact and minimal at both depths. Shallow 6 keeps
one depth-3 option and five depth-2 options.

The [protocol](PROTOCOL.md) describes split generation, category
detection and fitting. The [replay instructions](REPRODUCE.md)
cover both the saved folds and a fresh run. No estimator defaults
changed.

## Regression

There are 270 paired outer splits in the paper studies. The main
suite and physics include the original draw and four more.
The comparison and high-dimensional panels use their original
five splits. The paper studies overlap, including two samples from
the Friedman 1 family and two split protocols for diabetes.
We report each panel separately. These are new tuning experiments
on familiar data. The original paper used different settings.

| Tuning (0.9.1 unless marked) | Core | Robustness | Real | Comparison | High dimension | Physics |
| :-- | --: | --: | --: | --: | --: | --: |
| 0.9.0 shared 6 | 0.9994 | 0.9240 | 0.6819 | 0.8150 | 0.6787 | 0.9983 |
| Default | 0.9992 | 0.9283 | 0.6852 | 0.8037 | 0.6685 | 0.9944 |
| Shared 6 | 0.9994 | 0.9240 | 0.6819 | 0.8150 | 0.6787 | 0.9983 |
| Shared 6 small | 0.9995 | 0.9326 | 0.6795 | 0.8144 | 0.6788 | 0.9978 |
| Trig 8 | 0.9994 | 0.9408 | 0.6791 | 0.8237 | 0.6836 | 0.9983 |
| Trig 8 small | 0.9995 | 0.9410 | 0.6809 | 0.8243 | 0.6812 | 0.9980 |
| Expanded 12 | 0.9994 | 0.9423 | 0.6803 | 0.8221 | 0.6821 | 0.9983 |
| Expanded 12 small | 0.9993 | 0.9431 | 0.6801 | 0.8220 | 0.6818 | 0.9980 |
| Shallow 6 | 0.9994 | 0.9425 | 0.6820 | 0.8171 | 0.6819 | 0.9974 |

Each cell gives mean held-out R², averaging five splits per dataset.
The six real regressions exclude the binary classifier. The full
[dataset table](datasets.csv) also gives each dataset's split
standard deviation and minimum. In that file `mean_r2` is the mean
and `r2` the median over splits.

| Tuning (0.9.1 unless marked) | Core | Robustness | Real | Comparison | High dimension | Physics |
| :-- | --: | --: | --: | --: | --: | --: |
| 0.9.0 shared 6 | 8.5 / 21.8 | 17.5 / 39.1 | 155.5 / 29.6 | 39 / 42.2 | 190 / 179.7 | 10 / 19.5 |
| Default | 8.5 / 0.8 | 15.5 / 1.3 | 73 / 1.3 | 27 / 1.7 | 102 / 5.4 | 10 / 0.5 |
| Shared 6 | 8.5 / 20.8 | 17.5 / 37.8 | 155.5 / 33.9 | 39 / 44.8 | 190 / 207.9 | 10 / 18.2 |
| Shared 6 small | 8.5 / 20.8 | 15.5 / 36.0 | 114.5 / 34.1 | 39 / 40.7 | 152 / 207.9 | 10 / 18.2 |
| Trig 8 | 8.5 / 28.8 | 19 / 50.8 | 111.5 / 44.4 | 39 / 56.2 | 197 / 325.3 | 10 / 25.3 |
| Trig 8 small | 8.5 / 28.4 | 15.5 / 48.5 | 125 / 42.7 | 39 / 56.0 | 152 / 325.5 | 9.5 / 25.4 |
| Expanded 12 | 8.5 / 41.1 | 6 / 65.6 | 79.5 / 59.0 | 37 / 72.5 | 185 / 527.8 | 10 / 34.8 |
| Expanded 12 small | 8.5 / 40.9 | 6 / 66.5 | 77.5 / 54.5 | 36 / 72.5 | 152 / 528.0 | 9.5 / 34.8 |
| Shallow 6 | 8.5 / 13.5 | 6 / 19.7 | 80.5 / 20.0 | 36 / 21.7 | 110 / 192.5 | 10 / 10.8 |

Each cell gives median full equation nodes and median CPU seconds for
cross-validation plus the final fit. Both use medians within datasets
first. Node counts include coefficients and intercept in the unrounded
wrapper equation. CPU charges each strategy for the fits it needs on
its own. Several strategies share the same folds and refits. Times
vary with machine load. The [summary](summary.csv) separates final
fit time, prediction, tuning, peak process memory and fallback rows.

Across the 270 paper regression splits, changes in test R² beyond
±0.005 count as wins or losses against tuned 0.9.0. The totals
include Friedman 1 and the heavy-tailed regression in addition to
the panels above. These are descriptive counts. Multiple splits
can share observations.

| Tuning | Wins | Ties | Losses | Loss > 0.10 | Worst change | Fallback rows | Total CPU s |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| 0.9.0 shared 6 | 0 | 270 | 0 | 0 | 0.0000 | 0 | 39382 |
| Default | 25 | 186 | 59 | 5 | -0.1760 | 0 | 1202 |
| Shared 6 | 0 | 270 | 0 | 0 | 0.0000 | 0 | 39096 |
| Shared 6 small | 6 | 248 | 16 | 0 | -0.0369 | 0 | 38988 |
| Trig 8 | 24 | 234 | 12 | 0 | -0.0492 | 1 | 50803 |
| Trig 8 small | 33 | 213 | 24 | 1 | -0.1109 | 0 | 50647 |
| Expanded 12 | 30 | 223 | 17 | 2 | -0.1578 | 0 | 69561 |
| Expanded 12 small | 43 | 195 | 32 | 3 | -0.1578 | 0 | 69482 |
| Shallow 6 | 35 | 201 | 34 | 2 | -0.1578 | 0 | 26949 |

## Where the changes came from

- **Friedman 1.** Trig 8 small improved all five splits of each
  version of this problem. Mean R² rose from 0.8239 to 0.9380 in the
  main suite and from 0.8729 to 0.9439 in the comparison. All ten
  fits used fitted frequencies at depth 3. Removing this family
  from the nine-dataset comparison reduces the mean paired gain
  from 0.00934 to 0.00164.
- **Threshold step.** Mean R² rose from 0.8152 to 0.9166, with
  gains on all five splits. The other five robustness problems
  averaged a change of +0.00011. A trigonometric approximation on
  this interval does not establish periodicity.
- **Six real regressions.** The untuned estimator had the highest
  mean R², 0.6852, with 73 median nodes. The mean paired change
  for Trig 8 small against tuned 0.9.0 was −0.00098 with a
  descriptive 95% interval of [−0.00632, +0.00448]. On California
  housing it improved three splits. Losses on the other two
  lowered the mean from 0.6930 to 0.6819. The paper split lost
  0.0492.
- **High dimension.** Trig 8 had the highest mean R². Its change
  against tuned 0.9.0 was +0.00491 with a 95% interval of
  [−0.00080, +0.01355]. Without riboflavin the mean gain falls to
  0.00092. On that dataset the sweep chose frequency settings
  three times but no final equation contained sine or cosine.
  Changing the available operators can change the search.
- **Largest losses.** Trig 8 small reduced median size on the
  wide panel from 197 to 152 nodes compared with Trig 8. On
  eyedata split 3 it changed R² from −0.1017 to −0.2126 and
  increased size from 191 to 206 nodes. That fit used a frequency
  setting but printed no trigonometric term. On riboflavin,
  Expanded 12 selected minimal on two splits, losing 0.1570 and
  0.1578 against the shared grid. These sets have 30 and 18 test
  rows per split, respectively.

The [contrasts](contrasts.csv) change one choice at a time. For
example, adding the frequency settings to Shared 6 and applying
the size preference to the resulting grid have separate rows.
The [paired split table](splits.csv) records how many returned
terms actually contain a sine or cosine.

## Recovery

All tuned rules recovered the marked input columns in 50 of 50
eligible synthetic fits and 25 of 25 eligible robustness fits.
No eligible robustness fit returned a term using only distractors.
The [paper measures](outcomes.csv) distinguish the original draw
from all five. These column checks cannot establish algebraic
equivalence or FDR control after tuning.

| Tuning | Solved, draw 0 | Exact, draw 0 | Solved, all | Exact, all |
| :-- | --: | --: | --: | --: |
| 0.9.0 shared 6 | 11/12 | 9/9 | 52/60 | 42/45 |
| Default | 9/12 | 8/9 | 45/60 | 40/45 |
| Shared 6 | 11/12 | 9/9 | 52/60 | 42/45 |
| Shared 6 small | 10/12 | 8/9 | 52/60 | 42/45 |
| Trig 8 | 11/12 | 9/9 | 52/60 | 42/45 |
| Trig 8 small | 10/12 | 8/9 | 52/60 | 42/45 |
| Expanded 12 | 11/12 | 9/9 | 52/60 | 42/45 |
| Expanded 12 small | 11/12 | 9/9 | 51/60 | 41/45 |
| Shallow 6 | 11/12 | 9/9 | 51/60 | 41/45 |

A numerical solve requires R² above 0.999 on 500 noiseless probes.
The algebraic check matches retained terms up to scale. Nine of
the twelve laws supply reference terms. It does not check the
fitted leading coefficients or intercept.

On weighted mean, identical totals conceal a reversal. On draw 0
the shared winner averaged 0.99486 validation R² and 78.7 nodes.
The size rule preferred 0.99137 and 60.3 nodes. After refitting,
the higher-scoring choice recovered the exact form with 16 nodes.
The size choice gave 61 nodes and test R² 0.9889. On draw 4 the
size rule found the exact form and the shared winner missed it.
Validation size is an estimate of final size.

## Classification

The [breast cancer benchmark](classification.csv) uses accuracy
and counts the binary logit. Both versions' shared grids averaged
97.43% accuracy. Trig 8 averaged 97.54% and Trig 8 small 97.19%.
The difference between Trig 8 and the shared grid amounts to one
more correct prediction over five overlapping splits. Compact and
minimal apply only to regression.

## Release and SRBench checks

The paper sweeps used 10,350 regression validation fits and 1,372
final refits. The binary task added 120 validation fits and 15
refits. The two releases gave identical prediction digests and
node counts on all 2,745 common regression folds and all 270
Shared 6 final comparisons. Trig 8 used the training-mean fallback
once in 134,280 test predictions, on communities split 2.
The final equation on that split contained no trigonometric term.

A [timing repeat](repeat.csv) on the six real regressions reproduced
all 60 shared-grid equations and predictions. With two workers per
version running concurrently, median final-fit time changed from
2.47 to 2.23 seconds for 0.9.0 and from 3.96 to 2.21 for 0.9.1.
Total fit time in the repeat was 294.43 versus 299.95 CPU seconds.
The gap between the original medians did not repeat.

The [fold audit](common_folds.csv) reports how often predictions,
nodes and terms match before tuning, and the interquartile
range of the paired time ratio.

The separate [SRBench study](../srbench_versions/README.md)
motivated the eight-setting rules. The extension reused its
training folds and all previously fitted winners, with five new
final fits. The SRBench R² columns below use dataset medians
over five splits, matching that report.

| Tuning | Black-box median | Mean | Nodes | First-principles median | Mean | Nodes |
| :-- | --: | --: | --: | --: | --: | --: |
| 0.9.0 shared 6 | 0.6707 | 0.6190 | 184.5 | 0.9754 | 0.8393 | 16 |
| Default | 0.4989 | 0.5125 | 57 | 0.9754 | 0.8308 | 15 |
| Shared 6 | 0.6707 | 0.6190 | 184.5 | 0.9754 | 0.8393 | 16 |
| Shared 6 small | 0.6835 | 0.6233 | 133 | 0.9754 | 0.8378 | 18 |
| Trig 8 | 0.6854 | 0.6346 | 140.5 | 0.9809 | 0.8121 | 18 |
| Trig 8 small | 0.6848 | 0.6345 | 131 | 0.9809 | 0.8117 | 21 |
| Expanded 12 | 0.6702 | 0.6244 | 137 | 0.9809 | 0.8147 | 18 |
| Expanded 12 small | 0.6696 | 0.6242 | 114 | 0.9809 | 0.8141 | 17 |
| Shallow 6 | 0.6370 | 0.6113 | 103.5 | 0.9859 | 0.8384 | 16 |

Trig 8 small gained 0.0171 mean paired R² on black-box splits
and lost 0.0059 on first principles. Four of 125 splits lost
more than 0.10. The largest loss was 0.4385 on Planck.
The original shared grids gave identical final predictions on all
125 splits even though four training folds differed, one on apnea1
and three settings on the same Bode fold. A poor score on a
two-row Bode test partition is included in both releases.

## Interpretation

Leave the estimator defaults in place. For a broader sweep, Trig 8
had no loss over 0.10 on the paper splits and used 29% more total
CPU time than tuned 0.9.0. Its mean paired gain of 0.00595 falls
to 0.00068 when both Friedman 1 samples and threshold step are
excluded. This is a sensitivity check after seeing the results.
The two Friedman samples exercise the same mathematical family.

For smaller equations at a similar tuning cost, Shared 6 small
limited the largest paper loss to 0.0369. Shallow 6 reduced total
CPU by 32% but lost more than 0.10 twice. The size preference
is an external tuning choice. These comparisons do not support
applying it to every fit.
