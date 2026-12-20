# Choosing complexity on the refitted equation

> **Note for 0.10.0.** This study ran on the development branch of
> 0.10.0, then numbered 0.9.1.dev0. The presets it names were removed
> before the release (`531ad82`). Balanced is the default; write Compact
> as `beam_width=25` and Minimal as
> `node_penalty=0.0003, beam_penalty=0.005`.

Keep the current regression default. Comparing the actual equations
fixed the size reversals that motivated this experiment. It also
rewarded some fits that lost all their terms when trained on more
rows. No grid passed the [pilot criteria](PROTOCOL.md) on both the
paper data and SRBench.

The best candidate for an independent follow-up is a comparison of
**two finalists**. Take the winners under validation score and mean
fold size, fit both on all training rows and keep the smaller equation.
If they agree, fit once. This was a [secondary analysis](FINALISTS.md).
All datasets have been examined before. The selection rules here are
benchmark code. The estimator and its defaults are unchanged.

## Comparing the rules

We fixed the data partitions, estimator seeds, final fitting procedure
and inner validation results for each grid. Score maximizes mean inner
R². Fold size and refit size compare settings within 0.005 of that
maximum. Fold size counts the mean nodes of the validation models.
Refit size counts the full equation after training on all outer
training rows. Both prefer higher validation R² and then earlier grid
position for size ties. The returned object is the one measured.
Test rows are scored only after the choices are saved.

The table compares **refit size against fold size** on identical
splits. Smaller counts strict decreases. Nodes saved is the fraction
of total nodes removed. W/T/L uses a ±0.005 test R² tolerance.
Fits counts distinct full-training fits per split. Extra CPU includes
all the necessary folds, refits and equation exports.

| Study and grid | Smaller | Nodes saved | Mean ΔR² | W/T/L | Worst ΔR² | Fits per split | Extra CPU |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| Paper Presets 3 | 12/270 | 1.7% | -0.00090 | 3/266/1 | -0.2788 | 2.33 | +2.7% |
| Paper Shared 6 | 19/270 | 1.8% | -0.00036 | 2/262/6 | -0.0388 | 2.36 | +6.2% |
| Paper Trig 8 | 31/270 | 3.9% | -0.00009 | 5/254/11 | -0.0388 | 3.63 | +6.8% |
| Paper Expanded 12 | 30/270 | 3.2% | +0.00014 | 5/257/8 | -0.0388 | 5.86 | +6.1% |
| Paper Shallow 6 | 14/270 | 1.4% | +0.00008 | 3/266/1 | -0.0166 | 3.50 | +4.4% |
| SRBench Presets 3 | 17/125 | 3.5% | +1.39245 | 5/112/8 | -14.9964 | 2.02 | +18.0% |
| SRBench Shared 6 | 6/125 | 0.8% | -0.00828 | 1/122/2 | -1.0080 | 1.84 | +24.7% |
| SRBench Trig 8 | 22/125 | 2.9% | -12.99915 | 4/110/11 | -741.0865 | 2.38 | +23.3% |
| SRBench Expanded 12 | 25/125 | 3.4% | -11.40047 | 4/108/13 | -741.0865 | 3.22 | +19.5% |
| SRBench Shallow 6 | 19/125 | 2.3% | -10.27573 | 4/113/8 | -741.0865 | 2.25 | +22.8% |

Across 1,975 comparisons of grids and splits, 195 equations got
smaller and none got larger, as required by the rule. Predictions
changed in 204 cases. Nine changes came from ties on refitted size.
Median paired ΔR² was zero for every grid on each combined study.
The grids share data and models. Treat these counts as descriptive.

For Trig 8 on the paper tasks, the fold rule returned a larger
equation than the score winner on 18 splits. The refit rule removed
all 18 reversals and found smaller equations on 31 splits relative
to fold size. The change in mean R² on six real datasets was
−0.00109 with a descriptive 95% interval of [−0.00401, +0.00161].
On the wide panel it was +0.00104 [−0.00332, +0.00717]. On the
SRBench black-box panel it was −0.00031 [−0.00146, +0.00054].
These intervals resample whole datasets 10,000 times within a panel.

## Why a smaller refit can fail

Validation measures a fitting procedure. The model it produces on all
training rows can have a different equation, even when every fold fit
looks good. A 0.005 validation allowance cannot bound a change in
held-out R². The [case review](review.csv) lists all prediction changes.

- **Weighted mean.** On draw 0, Trig 8 fold chose a 61-node model
  with test R² 0.9889. Refit picked a 16-node equation that matched
  the reference form at R² 1.0000. On draw 4 it retained the
  16-node match that score alone missed. All the net additional
  form matches in the physics study came from this law.
- **Eyedata.** On split 3 the fold rule chose 206 nodes at R²
  −0.2126. Trig 8 refit returned 191 at −0.1017. Both performed
  poorly. This one split accounts for more than the entire mean
  improvement on the wide panel.
- **Riboflavin.** On split 1, Compact and Minimal had validation
  R² of 0.1431 and 0.1401. Presets 3 refit switched from Compact
  to Minimal, saving 47 nodes and dropping R² from 0.5574 to
  0.2786 on 18 test rows. Over five splits, the fold and refit
  rules averaged 0.4622 and 0.4064.
- **Kepler.** Four training rows left two per inner fit. On seed
  11964 every candidate produced only a constant in both folds.
  The fold winner refit to a seven-node power law at R² 0.9996.
  Trig 8 refit chose the one-node mean at −740.0868 on two test
  rows. The finite constant was the actual predictor. No undefined
  value was replaced. The same loss occurred on seed 21575.
- **Newton.** On seed 21575 a candidate achieved 0.99968 mean
  validation R² with three or four terms on each fold. It kept
  zero terms on all 22 training rows. Shared 6 refit preferred
  that constant to a 14-node equation, reducing test R² from
  0.9999 to −0.0081. Checking for tied or poor validation scores
  alone would have missed this case.
- **Bode.** The opposite effect also occurs. On seed 21575 a
  different refit avoided an undefined prediction and changed R²
  from −199.7706 to 0.9682. This dominates the positive mean for
  Presets 3 on SRBench. Its median paired change was zero.

Of the 23 losses over 0.05, 14 involved changing a model with terms
to an intercept alone. The 23 losses span eight distinct outer
splits. In every case the score and fold rules already agreed.
The full refit search switched to a different setting. Neither
rejecting constants unconditionally nor dropping difficult datasets
is justified. A constant can be appropriate for noise.

## Comparing the two finalists

The two-finalist rule prefers score for equal sizes. Savings retained
is the proportion of nodes saved by the full refit comparison relative
to fold size. R² changes and CPU overhead also use fold size as the
reference. No new threshold was fitted.

| Panel and grid | Smaller | Savings retained | Mean ΔR² | Worst ΔR² | Extra CPU |
| :-- | --: | --: | --: | --: | --: |
| Paper Presets 3 | 7/270 | 24.2% | +0.00013 | -0.0028 | +0.9% |
| Paper Shared 6 | 11/270 | 76.6% | -0.00021 | -0.0388 | +2.2% |
| Paper Trig 8 | 18/270 | 77.1% | +0.00003 | -0.0388 | +2.4% |
| Paper Expanded 12 | 15/270 | 69.7% | +0.00021 | -0.0388 | +1.9% |
| Paper Shallow 6 | 8/270 | 73.3% | +0.00012 | -0.0048 | +1.5% |
| SRBench Presets 3 | 4/125 | 16.9% | +0.00034 | -0.0028 | +15.5% |
| SRBench Shared 6 | 2/125 | 27.0% | -0.00020 | -0.0418 | +13.2% |
| SRBench Trig 8 | 6/125 | 33.1% | -0.00044 | -0.0418 | +6.6% |
| SRBench Expanded 12 | 4/125 | 15.6% | -0.00022 | -0.0280 | +5.3% |
| SRBench Shallow 6 | 4/125 | 38.4% | +0.00076 | -0.0280 | +1.8% |

The two-finalist rule avoided all 23 of those losses but also missed
four of the seven gains over 0.05, including Bode. On Trig 8 it kept
the additional physics match and solved 53 of 60 numerical tests.
Relative to **score alone**, it removed 9.7% of total nodes on the
paper data and 11.7% on SRBench for 2.0% and 2.3% extra CPU. The mean
paired R² changes were −0.00009 and −0.000001. Substantial errors
in the original grid remain. Trig 8 with two finalists still lost
0.4385 against tuned 0.9.0 on one Planck split. An independent study
would need new datasets and families, including very small samples,
weak signals and cases where no variables should be selected.

## Presets and paper results

Balanced is the table label for `preset="default"`. It uses a beam
width of 50. Compact uses 25. Minimal uses 50 with a forward node
penalty of 0.0003 and beam penalty of 0.005. Each fixed preset makes
one fit at depth 2. Presets 3 tunes among them. Trig 8 adds two fitted
frequency settings to Shared 6. Expanded 12 also adds Compact and
Minimal at two depths. Shallow 6 limits deeper searches to one
setting. See the [grid definitions](PROTOCOL.md).

Compact reduced total paper CPU by 22.8% and total nodes by 23.2%
relative to the default. Its mean R² on the real panel was only
0.0010 lower, but it lost more than 0.005 to the default on 49
paper splits and won on 26. Minimal cut total nodes by 45.7% and
lost on 73 splits. Compact and Minimal produced larger equations
than the default on 22 and 17 splits respectively.

Each entry below gives mean test R² with five splits per dataset.

| Tuning (0.9.1 unless marked) | Core | Robustness | Real | Comparison | High dimension | Physics |
| :-- | --: | --: | --: | --: | --: | --: |
| 0.9.0 shared 6 | 0.9994 | 0.9240 | 0.6819 | 0.8150 | 0.6787 | 0.9983 |
| Balanced (default) | 0.9992 | 0.9283 | 0.6852 | 0.8037 | 0.6685 | 0.9944 |
| Compact | 0.9992 | 0.9293 | 0.6842 | 0.7971 | 0.6574 | 0.9945 |
| Minimal | 0.9987 | 0.9268 | 0.6698 | 0.7967 | 0.6676 | 0.9935 |
| Presets 3 score | 0.9993 | 0.9291 | 0.6827 | 0.8008 | 0.6831 | 0.9946 |
| Presets 3 fold | 0.9990 | 0.9291 | 0.6820 | 0.8002 | 0.6825 | 0.9936 |
| Presets 3 refit | 0.9990 | 0.9291 | 0.6824 | 0.8005 | 0.6765 | 0.9936 |
| Shared 6 score | 0.9994 | 0.9240 | 0.6819 | 0.8150 | 0.6787 | 0.9983 |
| Shared 6 fold | 0.9995 | 0.9326 | 0.6795 | 0.8144 | 0.6788 | 0.9978 |
| Shared 6 refit | 0.9995 | 0.9326 | 0.6781 | 0.8142 | 0.6776 | 0.9979 |
| Trig 8 score | 0.9994 | 0.9408 | 0.6791 | 0.8237 | 0.6836 | 0.9983 |
| Trig 8 fold | 0.9995 | 0.9410 | 0.6809 | 0.8243 | 0.6812 | 0.9980 |
| Trig 8 refit | 0.9995 | 0.9410 | 0.6798 | 0.8234 | 0.6823 | 0.9981 |
| Expanded 12 score | 0.9994 | 0.9423 | 0.6803 | 0.8221 | 0.6821 | 0.9983 |
| Expanded 12 fold | 0.9993 | 0.9431 | 0.6801 | 0.8220 | 0.6818 | 0.9980 |
| Expanded 12 refit | 0.9993 | 0.9432 | 0.6801 | 0.8215 | 0.6828 | 0.9982 |
| Shallow 6 score | 0.9994 | 0.9425 | 0.6820 | 0.8171 | 0.6819 | 0.9974 |
| Shallow 6 fold | 0.9993 | 0.9430 | 0.6806 | 0.8168 | 0.6793 | 0.9972 |
| Shallow 6 refit | 0.9994 | 0.9430 | 0.6801 | 0.8173 | 0.6793 | 0.9973 |

Each pair below gives median full equation nodes and CPU seconds,
taking medians within datasets first. Count every node occurrence
in the unrounded wrapper expression, including coefficient products
and intercept.

| Tuning (0.9.1 unless marked) | Core | Robustness | Real | Comparison | High dimension | Physics |
| :-- | --: | --: | --: | --: | --: | --: |
| 0.9.0 shared 6 | 8.5 / 21.8 | 17.5 / 39.1 | 155.5 / 29.6 | 39 / 42.2 | 190 / 179.7 | 10 / 19.5 |
| Balanced (default) | 8.5 / 0.4 | 15.5 / 1.0 | 73 / 0.8 | 27 / 1.0 | 102 / 13.1 | 10 / 0.4 |
| Compact | 8.5 / 0.4 | 15 / 0.5 | 55 / 0.5 | 26 / 0.5 | 75 / 7.7 | 10 / 0.3 |
| Minimal | 8.5 / 0.4 | 6 / 1.0 | 30.5 / 0.8 | 23 / 1.0 | 49 / 14.2 | 10 / 0.4 |
| Presets 3 score | 8.5 / 4.4 | 6 / 7.8 | 49 / 6.2 | 26 / 8.2 | 69 / 76.5 | 10 / 3.2 |
| Presets 3 fold | 8.5 / 4.4 | 6 / 7.9 | 49 / 6.2 | 26 / 8.2 | 59 / 76.6 | 10 / 3.2 |
| Presets 3 refit | 8.5 / 5.2 | 6 / 9.0 | 45 / 7.0 | 26 / 8.8 | 59 / 76.5 | 10 / 3.9 |
| Shared 6 score | 8.5 / 19.8 | 17.5 / 36.2 | 155.5 / 32.3 | 39 / 42.3 | 190 / 227.9 | 10 / 18.5 |
| Shared 6 fold | 8.5 / 19.8 | 15.5 / 34.8 | 114.5 / 32.6 | 39 / 39.3 | 152 / 228.0 | 10 / 18.5 |
| Shared 6 refit | 8.5 / 24.1 | 15.5 / 40.2 | 114.5 / 34.4 | 39 / 47.7 | 152 / 227.9 | 10 / 22.8 |
| Trig 8 score | 8.5 / 27.8 | 19 / 49.4 | 111.5 / 41.5 | 39 / 54.2 | 197 / 344.5 | 10 / 25.5 |
| Trig 8 fold | 8.5 / 27.8 | 15.5 / 47.5 | 125 / 40.3 | 39 / 54.3 | 152 / 344.7 | 9.5 / 25.5 |
| Trig 8 refit | 8.5 / 35.3 | 15 / 56.8 | 109 / 48.3 | 39 / 57.8 | 152 / 344.5 | 9.5 / 32.6 |
| Expanded 12 score | 8.5 / 40.4 | 6 / 64.0 | 79.5 / 56.5 | 37 / 71.0 | 185 / 547.8 | 10 / 34.7 |
| Expanded 12 fold | 8.5 / 40.4 | 6 / 64.9 | 77.5 / 54.1 | 36 / 71.1 | 152 / 548.0 | 9.5 / 34.8 |
| Expanded 12 refit | 8.5 / 50.5 | 6 / 71.8 | 76 / 63.7 | 36 / 75.1 | 152 / 547.8 | 9.5 / 46.0 |
| Shallow 6 score | 8.5 / 12.9 | 6 / 19.1 | 80.5 / 19.1 | 36 / 20.4 | 110 / 199.3 | 10 / 10.6 |
| Shallow 6 fold | 8.5 / 12.9 | 6 / 19.2 | 80.5 / 17.5 | 26 / 20.3 | 97 / 192.5 | 9.5 / 10.6 |
| Shallow 6 refit | 8.5 / 15.2 | 6 / 22.2 | 78.5 / 20.2 | 26 / 22.2 | 97 / 200.9 | 9.5 / 12.0 |

The 270 paper regression splits include the other two synthetic
problems, Friedman 1 and the heavy-tailed regression. The main suite
and the comparison overlap on diabetes and the Friedman 1 family.
These counts compare each method with tuned 0.9.0.

| Tuning | Wins | Ties | Losses | Loss > 0.10 | Worst change | Fallback rows | Total CPU s |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| 0.9.0 shared 6 | 0 | 270 | 0 | 0 | 0.0000 | 0 | 39382 |
| Balanced (default) | 25 | 186 | 59 | 5 | -0.1760 | 0 | 2095 |
| Compact | 26 | 177 | 67 | 12 | -0.2051 | 0 | 1617 |
| Minimal | 25 | 156 | 89 | 5 | -0.2063 | 0 | 1931 |
| Presets 3 score | 28 | 179 | 63 | 5 | -0.1760 | 0 | 13196 |
| Presets 3 fold | 28 | 172 | 70 | 5 | -0.1760 | 0 | 13203 |
| Presets 3 refit | 27 | 173 | 70 | 5 | -0.1760 | 0 | 13558 |
| Shared 6 score | 0 | 270 | 0 | 0 | 0.0000 | 0 | 40801 |
| Shared 6 fold | 6 | 248 | 16 | 0 | -0.0369 | 0 | 40629 |
| Shared 6 refit | 4 | 248 | 18 | 0 | -0.0369 | 0 | 43137 |
| Trig 8 score | 24 | 234 | 12 | 0 | -0.0492 | 1 | 52497 |
| Trig 8 fold | 33 | 213 | 24 | 1 | -0.1109 | 0 | 52269 |
| Trig 8 refit | 29 | 216 | 25 | 0 | -0.0492 | 0 | 55808 |
| Expanded 12 score | 30 | 223 | 17 | 2 | -0.1578 | 0 | 71268 |
| Expanded 12 fold | 43 | 195 | 32 | 3 | -0.1578 | 0 | 71069 |
| Expanded 12 refit | 39 | 199 | 32 | 2 | -0.1578 | 0 | 75372 |
| Shallow 6 score | 35 | 201 | 34 | 2 | -0.1578 | 0 | 28000 |
| Shallow 6 fold | 34 | 193 | 43 | 2 | -0.1578 | 0 | 27872 |
| Shallow 6 refit | 34 | 195 | 41 | 2 | -0.1578 | 0 | 29093 |

Numerical solves require test R² above 0.999 on 500 noiseless
probes. The form check tests proportional terms on the nine laws
with references. It does not certify coefficients or intercepts.

| Tuning | Solved, draw 0 | Exact, draw 0 | Solved, all | Exact, all |
| :-- | --: | --: | --: | --: |
| 0.9.0 shared 6 | 11/12 | 9/9 | 52/60 | 42/45 |
| Balanced (default) | 9/12 | 8/9 | 45/60 | 40/45 |
| Compact | 9/12 | 8/9 | 45/60 | 40/45 |
| Minimal | 9/12 | 8/9 | 45/60 | 40/45 |
| Presets 3 score | 9/12 | 8/9 | 45/60 | 40/45 |
| Presets 3 fold | 9/12 | 8/9 | 45/60 | 40/45 |
| Presets 3 refit | 9/12 | 8/9 | 45/60 | 40/45 |
| Shared 6 score | 11/12 | 9/9 | 52/60 | 42/45 |
| Shared 6 fold | 10/12 | 8/9 | 52/60 | 42/45 |
| Shared 6 refit | 11/12 | 9/9 | 53/60 | 43/45 |
| Trig 8 score | 11/12 | 9/9 | 52/60 | 42/45 |
| Trig 8 fold | 10/12 | 8/9 | 52/60 | 42/45 |
| Trig 8 refit | 11/12 | 9/9 | 53/60 | 43/45 |
| Expanded 12 score | 11/12 | 9/9 | 52/60 | 42/45 |
| Expanded 12 fold | 11/12 | 9/9 | 51/60 | 41/45 |
| Expanded 12 refit | 11/12 | 9/9 | 50/60 | 43/45 |
| Shallow 6 score | 11/12 | 9/9 | 51/60 | 41/45 |
| Shallow 6 fold | 10/12 | 8/9 | 50/60 | 40/45 |
| Shallow 6 refit | 11/12 | 9/9 | 51/60 | 41/45 |

Every method recovered the marked inputs in 50 of 50 eligible
synthetic fits and 25 of 25 robustness fits. No eligible robustness
fit contained a distractor-only term. Every retained term passed
its own fit's screen. These checks cannot establish FDR control
after adaptive configuration selection. The [binary classifier
comparison](../paper_versions/classification.csv) remains separate.
It has no regression presets.

## SRBench

The median and mean R² columns summarize dataset medians, each taken
over five splits. Sizes and CPU are medians of dataset medians.
The [paired changes](changes.csv) instead use individual splits.
The distinction matters when a few fits have extreme losses.

| Tuning | Black-box median | Mean | Nodes / CPU s | First-principles median | Mean | Nodes / CPU s |
| :-- | --: | --: | --: | --: | --: | --: |
| 0.9.0 shared 6 | 0.6707 | 0.6190 | 184.5 / 35.22 | 0.9754 | 0.8393 | 16 / 0.77 |
| Balanced (default) | 0.4989 | 0.5125 | 57 / 0.83 | 0.9754 | 0.8308 | 15 / 0.05 |
| Compact | 0.4974 | 0.5112 | 53.5 / 0.50 | 0.9739 | 0.8299 | 15 / 0.05 |
| Minimal | 0.4583 | 0.4940 | 27 / 0.79 | 0.9632 | 0.7146 | 16 / 0.05 |
| Presets 3 score | 0.4885 | 0.5042 | 40.5 / 6.56 | 0.9754 | 0.8298 | 16 / 0.58 |
| Presets 3 fold | 0.4836 | 0.5032 | 40.5 / 6.65 | 0.9739 | 0.8256 | 16 / 0.60 |
| Presets 3 refit | 0.4836 | 0.5033 | 40 / 6.69 | 0.9632 | 0.7117 | 15 / 0.64 |
| Shared 6 score | 0.6707 | 0.6190 | 184.5 / 41.08 | 0.9754 | 0.8393 | 16 / 1.09 |
| Shared 6 fold | 0.6835 | 0.6233 | 133 / 41.30 | 0.9754 | 0.8378 | 18 / 1.09 |
| Shared 6 refit | 0.6835 | 0.6232 | 133 / 41.08 | 0.9754 | 0.8389 | 16 / 1.26 |
| Trig 8 score | 0.6854 | 0.6346 | 140.5 / 48.12 | 0.9809 | 0.8121 | 18 / 2.06 |
| Trig 8 fold | 0.6848 | 0.6345 | 131 / 48.52 | 0.9809 | 0.8117 | 21 / 2.10 |
| Trig 8 refit | 0.6848 | 0.6346 | 131 / 48.12 | 0.9381 | -9.9653 | 18 / 2.27 |
| Expanded 12 score | 0.6702 | 0.6244 | 137 / 57.24 | 0.9809 | 0.8147 | 18 / 3.17 |
| Expanded 12 fold | 0.6696 | 0.6242 | 114 / 57.43 | 0.9809 | 0.8141 | 17 / 3.36 |
| Expanded 12 refit | 0.6696 | 0.6243 | 114 / 57.24 | 0.9381 | -9.9254 | 17 / 3.37 |
| Shallow 6 score | 0.6370 | 0.6113 | 103.5 / 16.87 | 0.9859 | 0.8384 | 16 / 1.22 |
| Shallow 6 fold | 0.6478 | 0.6132 | 78.5 / 17.15 | 0.9859 | 0.8380 | 16 / 1.24 |
| Shallow 6 refit | 0.6465 | 0.6131 | 78.5 / 17.06 | 0.9632 | 0.7220 | 16 / 1.31 |

## Verification and timing

The 395 matched splits used 11,115 archived 0.9.1 validation fits,
2,797 fresh full fits and 1,810 scored 0.9.1 models. Replaying the
earlier rules reproduced all 3,160 choices and the equations, sizes,
terms and prediction digests for all 1,188 previous full-fit records.
Shared 6 score also reproduced tuned 0.9.0 predictions on every split.
The holdout test changed the test inputs and responses and shuffled
the refit order without changing the decisions or the fitted equations.

The 0.9.1 timings combine earlier validation costs with new refits.
The 0.9.0 timings are from the original comparison. Each method pays
for only the fits and size comparisons needed to run it alone.
Concurrent load, caching and the grouping of refits in one worker
affect CPU measurements. The highest worker RSS was 964 MiB including
data and multiple candidate models. It cannot compare the memory
requirements of individual methods.

See the [replay guide](REPRODUCE.md), [panel summaries](summary.csv),
[dataset results](datasets.csv), [individual splits](splits.csv)
and [training records and equations](results.json.gz).
