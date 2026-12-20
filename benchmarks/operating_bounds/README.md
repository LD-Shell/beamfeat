# Numerical growth on a proposed input range

> **Note for 0.10.0.** This study ran on the development branch of
> 0.10.0. The growth costs it tested (`growth_penalty`, `GrowthPenalty`)
> and the three regression presets were removed before the release
> (`531ad82`), so refitting them needs the source revisions in
> [REPRODUCE.md](REPRODUCE.md). The prediction policies and clipping it
> measured are in 0.10.0.

Keep the three regression presets and the existing warning as defaults.
A bound supplied by the application helped when it described the
response. Automatically preferring terms that grew less on an input
box produced smaller equations with substantial individual losses.
Both forward costs are experimental and zero by default.

See the [user guide](../../docs/guide/data.md#choosing-how-to-handle-extrapolation)
for the API, the [study design](PROTOCOL.md) for the decisions made
before fitting and the [reproduction guide](REPRODUCE.md) for commands.

## What was compared

We refit 608 configurations with the previous source and repeated each
fit under four selection rules. All 608 unpenalized fits reproduced the
earlier formula lists, screening fingerprints, guarantee scopes, node
counts and raw prediction fingerprints. All four rules shared the
same original screen within each comparison. A penalty only changed
how forward selection ranked eligible terms and decided when to stop.

The [new panel](design.py) has eight laws, twelve independent pools
per law and four settings per pool. There are three pools per combination
of 96 or 384 training rows and clean or noisy responses. Six inputs
include a noisy proxy and an irrelevant predictor. The experiments use
the default, compact and minimal presets, plus depth 3 at width 50
with fitted sine and cosine. Each fit has an ordinary test and a test
that shifts the second input and its proxy. The input box was fixed
before drawing the data.

The six [real datasets](../composite_growth/real.R) were previously
examined. We used six repeated splits, holding out one end of the
first predictor and retaining an ordinary interior test. Without known
operating ranges, the experimental box extends each **search** range
by 10% at either end. Its boundaries have no physical interpretation.
The 80 separate noise pools used the default preset.

## Forward selection

Composition charges 0.002 in forward R² once for a term containing an
exponential over a ratio, an inverse power or trigonometry, or a
trigonometric divisor. Interval charges up to 0.002 for extension past
the feature range on the selection rows. For a positive excursion
`g` and observed width `w` its fraction is `g / (w + g)`. A confirmed
domain violation incurs the maximum cost. An unresolved enclosure adds
no interval cost. Combined adds both. No method rejects an otherwise
eligible candidate outright. The usual first term and certification
fallbacks still apply.

| Rule | Ordinary synthetic mean R² | Shifted synthetic median R² | Nodes | Synthetic severe | Real severe | Real undefined |
| :-- | --: | --: | --: | --: | --: | --: |
| Original | 0.9370 | 0.4117 | 29 | 9,833 | 420 | 61 |
| Composition | 0.9370 | 0.4117 | 29 | 9,822 | 416 | 52 |
| Interval | 0.9439 | 0.3815 | 23.5 | 9,983 | 442 | 52 |
| Combined | 0.9432 | 0.3815 | 23 | 9,826 | 443 | 52 |

A severe error exceeds ten training response SDs. Counts cover 92,160
shifted synthetic and 2,424 shifted real predictions per rule. Repeated
fits on the same rows are dependent. Undefined outputs are counted
separately and scored at the training mean in these full-sample metrics.
Finite extremes are retained. Original shifted mean R² was
−6.32 × 10⁸ on synthetic data and −8.60 × 10¹⁰ on real data.
The shifted real median was −2.6124. The deliberately shifted inputs
stress extrapolation. They do not estimate ordinary deployment error.

The node measure is the median full unrounded arithmetic tree, including
intercept, coefficient products and additions. The median number of
synthetic terms fell from three to two for Interval and Combined. Every
rule recovered the same 12 of 192 clean symbolic forms. The
[form check](../feynman_panel.py) allows proportionality of the symbolic
feature. It cannot verify fitted coefficient equality.

### Individual regressions

- Composition changed four synthetic fits and three real fits. Its
  improvement of eleven severe synthetic errors was small relative to
  the 9,833 original errors. Two shifted synthetic splits lost over
  0.05 R².
- Combined changed 224 of 384 synthetic fits. The ordinary mean paired
  gain was 0.00619 with a descriptive 95% interval of [−0.00679, 0.02711].
  Removing its largest improvement, a 3.146 gain on the coupled law
  with Minimal, leaves a mean of −0.00201. This sensitivity check uses
  the same analysis with one fit omitted. All primary tables retain it.
- For Combined on shifted synthetic data, 89 splits improved by over
  0.005, 109 lost over 0.005 and 78 lost over 0.05. The median paired
  change was zero. The difference of the two reported medians is a
  different statistic. On the activation law, Balanced repeat 10 lost
  0.1174 on the ordinary test while the shifted score improved from
  −3.62 × 10⁷ to 0.0297.
- On the real interior samples, Combined lost 0.4533 mean R²
  [−1.4471, 0.0850]. Road repeat 5 with Minimal moved from −0.6043 to
  −70.3816 after a change of terms. That split has 16 training rows and
  five observations per test. On shifted real data GAGurine supplied
  365 of the 420 original severe errors. It accounts for 22 of the
  23 additional severe errors with Combined.

The intervals resample whole laws or real datasets 10,000 times,
retaining all repetitions and settings. Six or eight independent units
give limited precision. There is no multiple-comparison correction.
No cost met the preset acceptance criteria. The [per-problem](problems.csv),
[sample-size](samples.csv) and [individual](splits.csv) tables show
where performance differs.

## Acting on a prediction

These comparisons use the unpenalized fits only. Masks abstain from
predicting. The reported remaining errors count returned predictions,
and coverage includes the cost of all abstentions. The same flags can
raise a batch error. A prediction can be legitimate even when flagged.

| Shifted data | Mask trigger | Returned | Coverage | Severe errors on returned rows |
| :-- | :-- | --: | --: | --: |
| Synthetic | Existing feature warning | 63,763 | 69.2% | 329 |
| Synthetic | Exponent increase above 5 | 90,679 | 98.4% | 8,352 |
| Synthetic | Outside operating inputs | 92,160 | 100% | 9,833 |
| Real | Existing feature warning | 1,320 | 54.5% | 7 |
| Real | Exponent increase above 5 | 2,363 | 97.5% | 417 |
| Real | Outside experimental box | 1,107 | 45.7% | 354 |

All synthetic queries were inside the declared operating box by design.
All original synthetic domain checks were clear. Even so, the equations
could grow rapidly. A domain assessment cannot certify accuracy.
The earlier controlled growth examples also matter. A five-unit budget
would mask 2,697 of 4,800 legitimate exponential predictions under the
continuing laws. The same inputs require the same action under the
saturating continuations.

For saturation and cooling the clean response lies in [0, 1]. For
the damped and coupled oscillations it lies in [−1, 1]. Only those
four families used output clipping. On their 46,080 shifted predictions,
severe errors fell from 2,185 to zero and median R² across 192 fits
rose from 0.4155 to 0.8481. The median paired gain was 0.0573. No split
lost over 0.05. Additive observation noise can cross the physical limits.
These limits are external knowledge of the clean response. They cannot
be inferred from the observed target range or the input box.

### How often did clipping change the prediction?

A [replay](clip_counts.py) of the 192 bounded fits reproduced the
archived raw and clipped predictions on both tests. The feature warning
and the output limits use different criteria. Counts below refer to
rows across fits, including repeated use of the same test inputs.

| Test | Rows | Feature warning | Clipped | Both | Fraction clipped |
| :-- | --: | --: | --: | --: | --: |
| Ordinary | 46,080 | 20 | 364 | 3 | 0.79% |
| Shifted | 46,080 | 9,613 | 13,473 | 8,197 | 29.24% |

On shifted inputs 5,276 predictions exceeded physical limits without
a feature warning. Another 1,416 triggered a warning while staying
inside the output limits. The default policy issued one extrapolation
warning per affected batch. Clipping changed 6,674 cooling predictions,
6,153 coupled oscillations and 646 saturation predictions on the shifted
test. It left every shifted damped oscillation unchanged.

## Replaying the original failures

The [historical check](earlier.csv) matched the saved predictions for
all 31 previously selected failures. In both product-ratio cases the
observed maximum signed exponent was 3.3496. Combining independent
training extrema gives an upper bound of 7.2219. Row 283 increased
the actual argument by 32.4810 above its training maximum. Extending
only the input `x6` to include that row gives the same
upper bound as extending all inputs, 51.8131. The point value and the
enclosure answer different questions. The expanded box was constructed
after prediction for diagnosis only.

At fixed depth 3 and width 50, adding fitted sine and cosine reduced
earlier shifted synthetic severe errors from 2,711 to 1,682 while
increasing real severe errors from 112 to 145. The five-unit budget
found 115 of 1,682 synthetic errors and none of the 145 real errors.
The existing warning already covered all 115. These earlier experiments
are secondary checks and share observations with prior work.

## Cost and limitations

Combined took 2.1% extra training CPU on the synthetic sample and 7.7%
on the real sample relative to the unpenalized run. A complete domain
report took a median 3.43 ms and 2.12 ms respectively. The measured
reports enclosed all 384 synthetic fits and 93 of 144 real fits. The
other 51 real boxes contained a demonstrated domain violation.
Median worker peak RSS on the original fits was about 198 MiB and
187 MiB. Shared workers retain high water marks from previous jobs.

In the [paired arithmetic test](arithmetic.csv), 4,096 distinct inputs
requiring exact retries took 90.9 ms before the change and 45.2 ms
after it. Identical inputs took 87.8 ms and 3.54 ms. The ordinary
batch took 0.54 ms and 0.53 ms. Prediction fingerprints matched in
all timing blocks. The cache lasts one prediction call. No retry can
recover an expression that already failed before standardization.

The derivative checks compare the chain rule against central differences
away from singularities. Sampling a box boundary can miss interior
extrema. The interval check retains uncertainty after a finite subdivision
budget. One of the 80 noise fits selected a term under all four rules.
This small diagnostic cannot establish calibration. Forward selection
does not extend a screen's guarantee to the selected subset. Consult
the original fit's recorded scope, especially with small samples.
