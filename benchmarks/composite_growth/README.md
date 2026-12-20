# When a small divisor drives a large prediction

> **Note for 0.10.0.** This study ran on the development branch of
> 0.10.0. The three regression presets it compares were removed before
> the release (`531ad82`). Balanced is the default; write Compact as
> `beam_width=25` and Minimal as
> `node_penalty=0.0003, beam_penalty=0.005`. The numerical repair it
> describes is in 0.10.0.

Keep the fitted equation and the three regression presets unchanged.
The [numerical repair](../../src/beamfeat/_prediction.py) recovers a
finite regression sum when its intermediate arithmetic overflows.
The large extrapolation errors that prompted this study were already
finite. None of the automatic interventions met the
[criteria for changing a default](PROTOCOL.md).

## Reproducing the original failure

Two earlier regressions selected the term
`(x0 / x3) * exp((x5 / x6) / 3)`. On row 283 of the held-out
product-ratio split, the absolute divisor fell from a training minimum
of 0.117884 to 0.016431. The scaled argument rose from a training
maximum of 3.35 to 35.83. The response was 5.744. One model predicted
3.78 × 10¹⁴ and the other 1.97 × 10¹⁴. Both warned.

The change in the exponential factor alone is about 128 trillion
times its previous maximum. For `exp(a / b)`, a change in the
argument of 1 multiplies the value by about 2.72. At fixed positive
`a` and `b`, the relative sensitivity to a change in `b` grows as
`a / b`. Reversing the sign of the exponent can produce decay at
the same boundary. The sign, weight and surrounding terms matter.

| Earlier split and setting | Original R² | Remove exponential ratios and refit | Stress and refit | Backup |
| :-- | --: | --: | --: | --: |
| Product ratio C | −3.88 × 10²⁵ | 0.8820 | −0.0027 | −3.88 × 10²⁵ |
| Product ratio compact3 | −1.05 × 10²⁵ | 0.7861 | −0.0027 | −1.05 × 10²⁵ |
| BlogFeedback A | −2.7899 | −2.7899 | −42.6102 | 0.5752 |
| Eyedata F | −17.8666 | −17.8666 | −17.8666 | 0.7709 |

On the product ratio, the perturbation test flagged every term. The
backup group shared a second divisor with useful terms. Its refit
lost too much training accuracy to qualify. Deleting only terms with
exponential ratios cost 0.00272 and 0.00259 training R². That observation
prompted the [secondary Selective check](SECONDARY.md). The 31 historical
fits were selected for prior failures. All reproduced their saved formulas
and prediction fingerprints. They cannot estimate how often this happens.

## Paired comparisons

We fit each model once and compared predictions on identical rows.
The [protocol](PROTOCOL.md) fixes the seven primary rules, the data,
the thresholds and the acceptance criteria. Selective was recorded
separately while the new fits ran. No rule used held-out responses.

- **Structural** removes terms with an exponential over a division,
  reciprocal, shifted inverse or negative power. **Stress** perturbs
  individual training inputs by up to 10% of their span and removes
  terms whose weighted excursion exceeds four training response SDs
  or whose probes overflow. Both refit coefficients.
- **Protected** accepts Stress only within a training R² loss of 0.005.
  **Selective** applies the same check to Structural.
- The output alarm flags a finite prediction outside the training
  response range extended by four training response SDs on either
  side. On such rows **Switch** uses Protected, **Backup** tries a
  precomputed refit without the most extrapolated term and its
  divisor group, and **Cap** clips the prediction to that interval.

The new panels contain 480 fits on eight synthetic laws and 180 fits on
six real regressions. Each has a separate ordinary test and a shifted
test. A severe error exceeds ten training response SDs in absolute value.
Undefined predictions are counted separately and scored at the training
mean. Every large finite error stays in the scores.

| Rule | Ordinary synthetic mean R² | Shifted synthetic median R² | Synthetic severe / 115,200 | Real severe / 3,030 | Clean forms / 160 |
| :-- | --: | --: | --: | --: | --: |
| Original | 0.9378 | 0.8062 | 13,621 | 534 | 15 |
| Structural | 0.9351 | 0.8024 | 12,925 | 538 | 13 |
| Stress | 0.8997 | 0.6779 | 15,549 | 153 | 9 |
| Protected | 0.9391 | 0.8175 | 13,586 | 454 | 15 |
| Switch | 0.9388 | 0.8062 | 13,584 | 453 | — |
| Backup | 0.9378 | 0.8032 | 13,618 | 430 | — |
| Cap | 0.9441 | 0.4721 | 12,986 | 129 | — |
| Selective, secondary | 0.9441 | 0.8175 | 13,473 | 534 | 15 |

Forms use the [symbolic proportionality check](../feynman_panel.py)
on clean cases. A match allows constant scaling and does not certify
the fitted coefficients. A routed or clipped predictor has no single
equation. The original synthetic and real median node counts were 36
and 21.5 using the full unrounded SymPy sum, including fitted weights
and the intercept. Stress reduced these to 34 and 14.

The original shifted mean R² was −1.56 × 10³⁸ on synthetic data and
−1.10 × 10¹¹ on real data. The real median was −2.5418. Removing
exponential ratios reduced the extreme synthetic mean loss to a mean
R² of −36.83, yet introduced 506 severe errors and left 12,925.
Stress introduced 4,278 synthetic and 77 real severe errors. Even
the better shifted medians for Protected and Selective coincided with
a **zero median paired change**. Most fits did not change.

Stress lost 0.0381 mean R² on ordinary synthetic tests, with a descriptive
95% interval of [−0.0961, −0.0027]. Selective gained 0.0063 [0, 0.0183]
and changed only eight fits. On the offset law one of those refits
gained 2.902 on the ordinary test and lost 0.431 on the shifted test.
A second lost 0.376 on the shifted test. The [split records](scores.csv)
retain all of these comparisons. Intervals resample whole laws or real
datasets 10,000 times. Six or eight independent units leave considerable
uncertainty. There is no adjustment for multiple comparisons.

## When clipping changes the answer

After prediction, we separated rows by the **true** response using
the same band as the alarm. This [breakdown](attribution.csv) is
descriptive. A future input alone cannot supply that label.

| Shifted panel and true response | Rows | Original severe | Structural severe | Cap severe |
| :-- | --: | --: | --: | --: |
| Synthetic within band | 93,735 | 4,160 | 3,304 | 153 |
| Synthetic beyond band | 21,465 | 9,461 | 9,621 | 12,833 |
| Real within band | 2,900 | 478 | 480 | 89 |
| Real beyond band | 130 | 56 | 58 | 40 |

On the bounded oscillation, Cap reduced severe errors from 3,797 to
112. On the pressure law they rose from 2,346 to 4,869. On the thermal
law 7,188 original predictions missed by over ten SDs, but only 116
of those predictions were farther from the training mean than the truth.

A controlled example makes the ambiguity explicit. We fixed two features
for each of 96 fits. One continuation follows the same law. The other
saturates the second feature at its observed extremes. The inputs,
training responses and predictions are identical under both continuations.
Only the held-out responses differ. To separate rounding at very large
magnitudes, the following counts also require an error above 1% of the
true response's distance from the training mean.

| Rule | Growth continues, errors / 19,200 | Growth saturates, errors / 19,200 |
| :-- | --: | --: |
| Original | 0 | 5,241 |
| Structural | 4,126 | 1,141 |
| Stress, Protected or Switch | 0 | 5,241 |
| Backup | 2,906 | 2,348 |
| Cap | 4,673 | 1 |
| Selective | 1,755 | 3,489 |

The original law had 38 errors above the absolute threshold alone.
All were small in relative terms. The local probes never reached the
dangerous tail of these controls. A weak exponential can also contribute
little to training R² and dominate later. This explains why the training
loss check cannot establish safe deletion.

## Which terms drove the errors

For each finite severe original prediction we inspected the term with
the largest absolute standardized contribution. This attribution can
miss cancellations or interactions between terms.

- In 2,498 of 13,621 severe shifted synthetic predictions this term
  contained an exponential over a ratio or inverse power. All 2,498
  had a divisor closer to zero than in training and a larger exponent.
  Only nine exceeded the search threshold of 50. The worst Compact fit
  approximated `x3 * sin(x0 / x1)` with a contribution from
  `exp(2 * (x0 / x1))`. The argument rose from 7.31 to 55.66. The
  prediction was −1.41 × 10²¹ for a response of 0.395.
- Only six of 534 severe shifted real predictions had this dominant
  structure. The worst used a fourth power of a reciprocal. GAGurine
  supplied 468 severe errors and 69 of the 77 undefined predictions.
  Holding out the youngest observations accounted for 449 of those
  errors and all 69 undefined predictions.
  Bigcity supplied 38 severe errors and road 28. Frets, nuclear and
  cabbages had none. Repeated tails and shared inputs mean that these
  counts are dependent. The ordinary tests each had one severe error.
  Both synthetic views had zero undefined original predictions.

| Original setting | Synthetic severe / 23,040 | Real severe / 606 | Real undefined | Synthetic shifted median R² | Clean forms / 32 |
| :-- | --: | --: | --: | --: | --: |
| Balanced | 3,223 | 84 | 12 | 0.6543 | 0 |
| Compact | 2,828 | 87 | 12 | 0.7432 | 1 |
| Minimal | 3,187 | 104 | 12 | 0.7617 | 1 |
| C | 1,682 | 145 | 25 | 0.8865 | 8 |
| compact3 | 2,701 | 114 | 16 | 0.8603 | 5 |

C uses depth 3, width 50 and fitted sine and cosine. Compact3 uses
depth 3, width 25 and Compact settings. The other three are the current
presets. No rule halved severe shifted synthetic errors for any of
these five settings. The synthetic design deliberately shifts divisors
and correlated proxies. The real design holds out one end of the first
predictor, with as few as 15 training observations. Neither estimates
the frequency of errors in routine use.

Across the five settings, severe synthetic errors occurred on 3,125
of 23,040 shifted predictions with 96 training rows and 10,496 of
92,160 with 384 rows (13.6% and 11.4%). The clean, response-noise
and measurement-noise conditions had 3,931, 4,879 and 4,811 errors
out of 38,400 each. Each law has one independent pool per combination
of sample size, dimensionality and noise. These comparisons describe
the sample and mix several sources of variation.

## Warnings and bounds

| Shifted data | Detector | Severe errors found | Missed | Other rows flagged |
| :-- | :-- | --: | --: | --: |
| Synthetic | Existing feature warning | 12,651 | 970 | 25,958 |
| Synthetic | Output alarm | 11,511 | 2,110 | 10,955 |
| Synthetic | Either | 12,707 | 914 | 26,081 |
| Real | Existing feature warning | 524 | 10 | 797 |
| Real | Output alarm | 516 | 18 | 102 |
| Real | Either | 525 | 9 | 800 |

The output alarm concentrates attention on large final predictions.
The existing warning catches more severe errors. A flag can also
identify legitimate growth. The [diagnostic helpers](growth.py) show
the weighted excursion, the closest relative divisor and the scaled
exponent change on flagged rows. These are research tools.

For a supplied input box with `x0` in [0.5, 1.5] and `x1` in
[0.014, 1.5], the domain of `exp(0.5 * x0 / x1)` is clear. Its
argument can still reach 53.57 against 1.40 in training. Reversing
the sign leaves the argument below zero and produces no output alarm
in the [probes](boxes.json). For a computed denominator `x2 - x1`,
the interval check found a zero between probes that no sampled point
exposed. Interval bounds can overestimate ranges under dependencies.
Passing a finite set of probes cannot certify an entire domain.

## Arithmetic, cost and screening

A finite feature may overflow when centered, divided by a small scale
or multiplied by a weight. The regressor now retries the affected
affine sums with exact fractions of the stored numbers. Unrepresentable
results give NaN with a row count. This cannot recover an already
undefined feature or detect every loss of precision in finite arithmetic.

In the [timing example](prediction.csv), ordinary predictions matched
byte for byte on batches of 1, 128 and 4,096 rows. The 4,096-row call
took 1.21 ms before the change and 1.33 ms after. A single scaling
overflow previously aborted that batch. The repair took 1.55 ms with
one retry and 203 ms with retries on every row. Timings on a shared
machine are indicative. The exact path is for exceptional rows.

The post-fit rules added up to 1.7% training CPU on the synthetic panel
and 5.7% on the real panel. Selective's cost omits a loss check.
Prediction costs include evaluating the original feature matrix, even
for refits that use fewer terms. Median peak RSS was 172 MiB on the
synthetic panel. The worker's high water mark includes previous jobs.

All automatic fits shared the original search and screen within each
comparison. The controls used fixed features. Two of 80 independent
pure-noise fits selected a term. This small check cannot certify
calibration or extend a guarantee to a modified subset. Check each
source fit's recorded scope. Some small or empty fits have no guarantee.

For extrapolation, first check the equation on the intended physical
domain. Inspect the signed exponent and the final weighted contribution
at plausible inputs, including values close to the smallest permitted
divisor. If the phenomenon is known to saturate, that scientific
constraint can guide the model choice. The training response range
alone gives insufficient evidence for saturation.

The [reproduction guide](REPRODUCE.md) covers the saved records, fresh
fits and diagnostic examples. See [summary.csv](summary.csv) for all
settings, [datasets.csv](datasets.csv) for individual problems and
[worst.csv](worst.csv) for the largest errors on selected splits.
