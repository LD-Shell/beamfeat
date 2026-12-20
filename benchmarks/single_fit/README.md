# Can one fit match tuned Beamfeat?

> **Note for 0.10.0.** 0.9.1.dev0 was the development name of 0.10.0.
> The three presets compared here were removed before the release
> (`531ad82`). Balanced is the default; write Compact as `beam_width=25`
> and Minimal as `node_penalty=0.0003, beam_penalty=0.005`.

Keep the three regression presets unchanged. Tuned v0.9.0 beat the
current default by 0.0202 mean R² on eight new laws and 0.0071 on
seven new real datasets. It used 21.5 and 30.7 times as much CPU.
Running the same six-setting search on 0.9.1.dev0 (`d0a741a`) reproduced the
prediction digests and full equation node counts on all 131 new
splits and all 395 earlier splits.

None of the 15 fixed settings met the [accuracy and cost targets](PROTOCOL.md)
on both new panels. We required mean and median paired R² losses
of at most 0.005 against tuned v0.9.0 and at most three times the CPU
of Balanced on each panel. Compact kept a speed advantage. Minimal removed
about 54% of the default's total nodes on each new panel. Trig 8
with two finalists improved some fits at a much higher
cost. It remains a tuning procedure outside the preset API.

## Independent comparison

[Development and validation](HOLDOUT.md) used disjoint sets of laws
and real datasets, 30 and 33 splits respectively. We shortlisted two
settings per role on development and [recorded one per role](nominations.json)
on validation before the final fits. All other alternatives are secondary.
The new test data comprise 96 independent pools from eight different
laws and 35 splits of seven real datasets. Earthquake events and
classrooms stayed together in both inner and outer folds.

The two R² columns give means over individual splits. Size is the
median of the per-dataset median numbers of nodes in the complete
unrounded equations. CPU divides total training time by the total for
Balanced on that panel. Forms counts proportional symbolic matches
on the 48 clean pools. The check does not establish exact coefficients.

| Setting | Laws R² | Real R² | Laws nodes | Real nodes | Laws CPU × | Real CPU × | Forms |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| v0.9.0 Shared 6 | 0.8581 | 0.5942 | 44 | 93 | 21.52 | 30.74 | 15 |
| 0.9.1 Shared 6 | 0.8581 | 0.5942 | 44 | 93 | 24.52 | 32.77 | 15 |
| Balanced | 0.8379 | 0.5871 | 37.5 | 52 | 1.00 | 1.00 | 9 |
| Balanced nominee E | 0.8855 | 0.5394 | 28 | 72 | 2.11 | 1.58 | 15 |
| Compact | 0.8341 | 0.5886 | 28 | 53 | 0.58 | 0.66 | 8 |
| Compact with trig | 0.8778 | 0.5534 | 25 | 55 | 0.66 | 0.79 | 14 |
| Minimal | 0.8379 | 0.5839 | 15 | 30 | 1.01 | 0.97 | 9 |
| Minimal with trig | 0.8879 | 0.5720 | 15 | 28 | 1.15 | 1.04 | 15 |
| Trig 8 score | 0.9043 | 0.6033 | 22.75 | 98 | 33.36 | 46.01 | 21 |
| Trig 8 fold size | 0.9038 | 0.6068 | 22.75 | 87 | 33.08 | 46.27 | 21 |
| Trig 8 two finalists | 0.9041 | 0.6039 | 22.75 | 87 | 33.93 | 46.68 | 21 |

Balanced means `preset="default"`. The three presets have depth 2
and widths 50, 25 and 50 respectively. Minimal retains costs of
0.0003 per forward node and 0.005 per beam node. Trig adds fitted
sine and cosine. E also doubles the default width to 100. See the
[fixed settings](settings.py) and [tuning grids](../refit_size/PROTOCOL.md).

### Paired changes

Each nominee is compared with its own preset. The last two rows
compare the two finalists with tuned v0.9.0. The 95% intervals for
mean ΔR² resample whole laws or datasets 10,000 times. Wins and
losses require an absolute change above 0.005. A positive difference
favours the alternative.

| Alternative | Panel | Mean ΔR² | 95% interval | Median ΔR² | Win / tie / loss | Worst ΔR² |
| :-- | :-- | --: | :-- | --: | --: | --: |
| E | Laws | +0.04765 | −0.00070 to +0.13593 | 0 | 31 / 51 / 14 | −0.04871 |
| E | Real | −0.04773 | −0.13948 to +0.01062 | +0.00818 | 20 / 7 / 8 | −1.80227 |
| Compact with trig | Laws | +0.04363 | +0.00058 to +0.12082 | 0 | 28 / 68 / 0 | −0.00429 |
| Compact with trig | Real | −0.03515 | −0.12686 to +0.01536 | +0.00374 | 17 / 12 / 6 | −1.80227 |
| Minimal with trig | Laws | +0.04995 | +0.00026 to +0.13388 | 0 | 25 / 70 / 1 | −0.00758 |
| Minimal with trig | Real | −0.01183 | −0.04032 to +0.01405 | 0 | 12 / 16 / 7 | −0.62770 |
| Two finalists | Laws | +0.04600 | +0.00122 to +0.12822 | 0 | 32 / 62 / 2 | −0.01779 |
| Two finalists | Real | +0.00965 | +0.00108 to +0.02222 | 0 | 7 / 24 / 4 | −0.03218 |

- **Periodic functions.** On the product of two waves, E raised mean
  R² from 0.0543 to 0.4047. Two finalists reached 0.4880. None
  recovered the product exactly. All six additional clean form matches
  for each nominee came from the exponential of a cosine. Across the
  six nonperiodic laws the three gains over their incumbents averaged
  −0.00001, +0.00140 and +0.00066 respectively.
- **Sample size and inputs.** E gained 0.0157 at 96 training rows,
  0.0640 at 384 and 0.0633 at 1,024. It gained 0.0670 with six inputs
  and 0.0284 with 48. The wider problems also have correlated proxies.
  These comparisons cannot separate dimensionality from redundancy.
- **Real data.** All three nominees lost on earthquake split 3. E and
  Compact with trig made identical predictions there. R² fell from
  −0.2725 to −2.0747 with no undefined rows. The tuned choices retained
  Balanced. Omitting this split would change the three mean differences
  to +0.00388, +0.01683 and +0.00628. Omitting the whole dataset would
  give −0.00425, +0.00963 and −0.00488. All primary results keep the
  full panel. E also lost 0.0642 on average on MathAchSchool and
  Minimal with trig lost 0.0751 on stackloss.
- **Width.** Adding fitted frequencies alone (B) gained 0.04437 on
  the laws and lost 0.03832 on real data against Balanced. Doubling
  its width to obtain E added 0.00328 on the laws and lost another
  0.00941 on real data. It added 90% and 40% CPU respectively.

### Where tuning helps

Trig 8 adds two frequency settings to Shared 6. The highest validation
score alone gained 0.04619 and 0.00905 mean R² over Shared 6. The
[second finalist](../refit_size/FINALISTS.md) has the smallest mean
fold equation within 0.005 of the best validation R². Compare the
two actual full-training equations and retain the score winner on a
size tie. The choices used only training rows and required two distinct
refits on 32 of 131 splits.

Compared with the score winner, the second finalist reduced total nodes
by 4.2% on the laws and 3.2% on real data for 1.7% and 1.5% extra CPU.
It changed mean R² by −0.00019 and +0.00060. Against fold size alone
it lost 0.1027 on stackloss split 0, the only real split with different
predictions. The gain over Shared 6 mainly comes from extending the
grid. The additional refit modestly reduces size.

The two-finalist workflow cost 1.58 and 1.52 times tuned v0.9.0 on
the laws and real data. It reduced total nodes by 29.6% and 2.6%
relative to that reference. The median paired R² difference was zero
on each panel. The small number of datasets limits the precision of
the estimates, especially for rare errors. Intervals are descriptive
and unadjusted for multiple comparisons.

## Secondary fixed settings

These fits used the same outer splits. Depth and width are search
parameters. Trig always includes both fitted frequencies.

| Setting | Depth | Width | Trig | Laws R² | Real R² | Laws nodes | Real nodes | Laws CPU × | Real CPU × | Forms |
| :-- | --: | --: | :-- | --: | --: | --: | --: | --: | --: | --: |
| A | 3 | 50 | No | 0.8566 | 0.4808 | 43 | 98 | 2.49 | 3.33 | 15 |
| B | 2 | 50 | Yes | 0.8823 | 0.5488 | 27.75 | 64 | 1.11 | 1.13 | 15 |
| C | 3 | 50 | Yes | −4.043e23 | 0.1968 | 20.75 | 89 | 2.77 | 3.90 | 21 |
| D, Compact | 3 | 25 | Yes | 0.8974 | 0.5683 | 24 | 91 | 1.37 | 2.22 | 20 |
| F | 3 | 100 | No | 0.8579 | 0.5229 | 45 | 141 | 5.35 | 6.47 | 15 |
| Wide | 2 | 100 | No | 0.8377 | 0.5757 | 26.25 | 53 | 1.83 | 1.42 | 9 |
| Compact | 3 | 25 | No | −1.098e23 | 0.5988 | 40.25 | 97 | 1.23 | 1.80 | 15 |
| Minimal | 3 | 50 | No | 0.8581 | 0.5943 | 19.25 | 32 | 2.51 | 3.31 | 12 |
| Minimal | 3 | 50 | Yes | 0.9051 | 0.5069 | 16.25 | 35 | 2.83 | 3.92 | 18 |

Two depth-3 fits failed on the same measurement-error draw of the
ratio of products. Each used `(x0 / x3) * exp(x5 / (3 * x6))`.
The smallest absolute training value of the proxy x6 was 0.1179. On
test row 283 it was 0.01643. C predicted 3.78 × 10¹⁴ for a target of
5.74, and depth-3 Compact predicted 1.97 × 10¹⁴. Both warned. The
predictions were finite, so neither triggered the training-mean
fallback. Removing the dominant term and refitting gave 0.8820 and
0.8894 R². These [diagnostics](final_errors.csv) used the largest
test error to choose the term. They cannot estimate how a preventive
rule would perform.

## Earlier data

The 270 paper splits and 125 SRBench splits were exploratory. The
paper columns show mean split R², median nodes and total CPU relative
to Balanced. Wide gives mean R² over 45 high-dimensional splits. The
two SRBench columns give median R² across dataset medians, with 60
black-box and 65 first-principles splits. The physics form check has
45 eligible equations. Historical tuned results and their timings
come from the [refit study](../refit_size/README.md). We ran all 5,925
fixed fits again.

| Setting | Paper R² | Nodes | CPU × | Wide R² | Black box | First principles | Physics forms |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| v0.9.0 Shared 6 | 0.8674 | 18.5 | 20.90 | 0.6787 | 0.6707 | 0.9754 | 42 |
| 0.9.1 Shared 6 | 0.8674 | 18.5 | 21.65 | 0.6787 | 0.6707 | 0.9754 | 42 |
| Balanced | 0.8633 | 22.5 | 1.00 | 0.6685 | 0.4989 | 0.9754 | 40 |
| Compact | 0.8600 | 22.5 | 0.78 | 0.6574 | 0.4974 | 0.9739 | 40 |
| Compact with trig | 0.8645 | 22 | 0.82 | 0.6568 | 0.6692 | 0.9654 | 40 |
| Minimal | 0.8599 | 13.5 | 0.95 | 0.6676 | 0.4583 | 0.9632 | 40 |
| Minimal with trig | 0.8653 | 18.5 | 1.04 | 0.6665 | 0.6555 | 0.9719 | 40 |
| A | 0.8520 | 33 | 1.68 | 0.5996 | 0.5225 | 0.9740 | 41 |
| B | 0.8709 | 22.5 | 1.03 | 0.6755 | 0.6728 | 0.9809 | 40 |
| C | 0.8708 | 27 | 1.87 | 0.6682 | 0.7071 | 0.9390 | 41 |
| D | 0.8084 | 25.5 | 1.16 | 0.2989 | 0.6686 | 0.9390 | 40 |
| E | 0.8722 | 21 | 1.47 | 0.6773 | 0.7092 | 0.9809 | 40 |
| F | 0.7972 | 34 | 2.81 | 0.2748 | 0.5665 | 0.9740 | 43 |
| Wide depth 2 | 0.8627 | 21.5 | 1.36 | 0.6688 | 0.4989 | 0.9754 | 40 |
| Compact depth 3 | 0.8099 | 28 | 1.12 | 0.3450 | 0.5689 | 0.9740 | 40 |
| Minimal depth 3 | 0.8602 | 18 | 1.68 | 0.6602 | 0.5049 | 0.9697 | 41 |
| Minimal depth 3 with trig | 0.8678 | 17.5 | 1.79 | 0.6608 | 0.6787 | 0.9692 | 41 |
| Trig 8 score | 0.8734 | 19 | 27.86 | 0.6836 | 0.6854 | 0.9809 | 42 |
| Trig 8 fold size | 0.8733 | 16.5 | 27.74 | 0.6812 | 0.6848 | 0.9809 | 42 |
| Trig 8 two finalists | 0.8733 | 15 | 28.41 | 0.6829 | 0.6848 | 0.9809 | 43 |

- **Kepler.** The median first-principles R² hides large losses.
  E averaged −25.17 over the 65 splits, compared with −2.27 for
  tuned v0.9.0. On seed 11964 adding frequencies increased the
  [number of hypotheses tested](kepler_screen.csv) from two to three.
  The power term's raw p-value stayed at 0.0450 and its adjusted
  value rose from 0.0675 to 0.1237. No term passed. Predicting the
  training mean gave R² −740.09. Seed 21575 held out the same two
  observations. With only four training rows, neither fit carries
  a formal error control guarantee.
- **High dimension.** On eyedata split 4, F lost almost all its
  accuracy on one row, which contributed 99.1% of squared error.
  The absolute divisor fell from a training minimum of 1.3066 to
  0.0385. On BlogFeedback split 4, D and depth-3 Compact each had
  three terms sharing a small denominator. Deleting one still gave
  negative R². The [post hoc refits](wide_errors.csv) removing all
  three gave 0.4552 and 0.4841. All four wide errors below −1 issued
  extrapolation warnings.

## Checks and limitations

Every retained term passed its own fit's screen. At nominal 0.10,
Balanced and Minimal each had a discovery on 2 of 120 pure-noise
problems (95% Wilson interval 0.005 to 0.059). Compact had 4 (0.013
to 0.083). Each nominee had the same count as its incumbent. The
winning two-finalist fit had 3 (0.009 to 0.071). These controls do
not establish FDR control after adaptive tuning or under partial
nulls. The five stackloss fits per setting used only 15 training
rows. The estimator reports no formal guarantee there.

The 12 near-constant controls contained a tiny linear signal. Every
setting found it. On the 51,996 independent test rows the wrapper
replaced four undefined predictions for tuned v0.9.0, one for
Balanced and one for two finalists. It kept all finite errors.
Reported CPU charges every required training, validation and refit
step. Concurrency varied. Small speed differences deserve a dedicated
timing repeat. Peak memory on the new problems covers the worker
holding multiple fits, so it cannot distinguish settings.

See the [reproduction guide](REPRODUCE.md), [individual splits](splits.csv),
[dataset results](datasets.csv), [paired comparisons](contrasts.csv),
[sample size and noise results](strata.csv) and [controls](controls.csv).
