# Three regression presets for 0.9.1

> **Note for 0.10.0.** "0.9.1" was the development name of 0.10.0. The
> `preset` parameter studied here was removed before the release
> (`531ad82`). Write `minimal` as
> `BeamFeatRegressor(node_penalty=0.0003, beam_penalty=0.005)` and
> `compact` as `BeamFeatRegressor(beam_width=25)`; the default is
> unchanged. [REPRODUCE.md](REPRODUCE.md) runs the tests on the study's
> source.

**Keep the existing fit as the default.** For a smaller equation,
compare `minimal` against the default on training folds. For faster
search, try `compact`. Neither option met all the [requirements](decision.csv)
on both independent panels. No user has to tune a penalty or give up
additional training rows to use a preset.

| Call | Beam width | Forward cost per node | Beam cost per node |
| --- | ---: | ---: | ---: |
| `BeamFeatRegressor()` or `preset="default"` | 50 | 0 | 0 |
| `preset="compact"` | 25 | 0 | 0 |
| `preset="minimal"` | 50 | 0.0003 | 0.005 |

The [settings](frozen.json) were fixed at `35a23b2`, before the
independent evaluation. They do not vary by problem. Numeric arguments
overrode each value, including a cost of zero.
[Choosing a setting](../../docs/settings.md) gives the 0.10.0 costs. All three presets
use a single search, screen and forward path. None uses backward
elimination or an additional validation partition. The
[controlled ablation](../complexity_ablation/README.md) separates the
costs of reserving rows, choosing a prefix and deleting terms.
The [follow-up](../penalized_path/README.md) examines how these
interact with node costs.

## Independent evaluation

Each of eight new laws supplied 36 independent pools, with two
overlapping splits per pool. Each of eight additional real datasets
supplied five splits. Within a split, the responses, row partitions
and estimator seed were identical across methods. The plain regressor
and `preset="default"` agreed on all recorded outcomes except timing
and memory on all 616 splits, 144 control pools and 96 extra seed runs.

| Panel | Preset | Mean R² | Mean paired ΔR² and 95% interval | Median paired ΔR² | Median nodes | Median terms | Total node saving |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| New laws | default | 0.84863 | 0 | 0 | 82 | 8 | 0 |
| | compact | 0.83994 | −0.00869 [−0.01446, −0.00436] | 0 | 67 | 6 | 29.1% |
| | minimal | 0.84505 | −0.00358 [−0.00521, −0.00168] | −0.00178 | 34 | 3 | 55.3% |
| Real | default | 0.58773 | 0 | 0 | 76 | 8 | 0 |
| | compact | 0.57746 | −0.01027 [−0.02123, −0.00282] | 0 | 54 | 5.5 | 5.3% |
| | minimal | 0.55478 | −0.03296 [−0.15388, +0.05919] | −0.00390 | 35 | 4 | 50.3% |

Changes are relative to the plain fit. Each interval uses 2,000
bootstrap samples of whole pools within law or whole real datasets.
These intervals condition on the eight chosen laws. The real panel
has only eight independent datasets. Its interval for `minimal`
includes both substantial harm and a benefit. A median change of
zero hides many changes in individual fits.

Sizes include the intercept, coefficients, operations and inputs of
the full-precision equation before factoring. The last column uses
the ratio of sums across splits, so larger equations matter more.
For example, `compact` increased median size on airquality from 116
to 155 and used more nodes than the default on 11 of 40 real splits.
Factoring alone shortened 246 of 576 synthetic and 21 of 40 real
default equations. It left the fitted predictor untouched.

| Panel | Preset | Mean normalized RMSE | Median fit CPU, s | Paired CPU ratio | Median peak MiB | Loss > 0.005 | Loss > 0.05 | Identical predictions |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| New laws | default | 0.3179 | 2.146 | 1.00 | 147.4 | 0 | 0 | 576 |
| | compact | 0.3305 | 1.473 | 0.62 | 128.4 | 171 | 21 | 85 |
| | minimal | 0.3301 | 2.304 | 1.00 | 147.3 | 220 | 5 | 59 |
| Real | default | 0.5278 | 0.219 | 1.10 | 81.2 | 0 | 0 | 40 |
| | compact | 0.5358 | 0.173 | 0.83 | 80.9 | 11 | 5 | 12 |
| | minimal | 0.5398 | 0.209 | 1.02 | 81.1 | 18 | 3 | 0 |

Normalize each RMSE by the test response standard deviation before
averaging. Median paired CPU ratios compare each fit with the
separately timed plain fit. Even the default repeats varied on short
runs. Process memory includes the interpreter and imports. The
[group tables](groups.csv) also give wall time, raw RMSE and MAE,
size intervals, recovery and the worst [individual splits](splits.csv).

### Where accuracy changed

- `minimal` met all prespecified criteria on the new laws. Its
  interval for mean loss still reaches 0.00521. The mean changes
  at noise scales 0, 0.15 and 0.50 were −0.0072, −0.0037 and +0.0002.
  At 96, 384 and 1,536 training rows they were −0.0025, −0.0029
  and −0.0054. With two extra strong terms the loss averaged 0.0084,
  against 0.0010 with weak terms. The worst family mean was −0.0067
  on phase modulation. Disturbances and term strengths rotated across
  cells. These comparisons describe subgroups and cannot identify
  a causal effect of noise or sample size.
- `compact` missed its 30% size goal, mean accuracy limit and worst
  group limit on both panels. The square root of an absolute difference
  accounted for 16 of the 21 synthetic losses over 0.05. Mean ΔR²
  on this law was −0.0524 [−0.0998, −0.0187]. Across the other seven
  laws it was −0.00245. The losses were largest at 96 training rows
  (mean −0.0146), against −0.0060 at 384 and −0.0055 at 1,536.
- On the worst synthetic `compact` split, the default screen rejected
  13 nulls. The narrower search led to no rejections, an intercept
  alone and R² of −0.0165 against 0.9720. On the other split from
  the same pool, `compact` selected four terms, used 46 nodes against
  19, and lost 0.312. Its poor scores cannot be attributed solely to
  shorter equations.
- On the worst synthetic `minimal` split, the default and `minimal`
  each rejected 45 nulls. The lists of screened terms differed.
  They used 23 and 12 terms, scoring 0.512 and 0.395 on the same 384
  test rows. On that split, `compact` also used 12 terms and scored
  0.738. Term count alone does not explain the loss.
- On rock split 3, `compact` lost 0.603. The largest contribution on
  the worst row came from `(x0/x1)/x1`. The divisor was 65% of its
  closest training distance to zero. The five rock splits averaged
  only −0.0062. The largest real mean loss for `compact` was 0.0449
  on airquality.
- On topo split 0, both default and `minimal` warned. R² fell from
  −2.148 to −4.088. A single row contributed 53% of the latter
  squared error. Its leading term was `x1/x0 + (x0-x1)`. This split
  alone changes the real mean ΔR² for `minimal` from +0.0160 without
  it to −0.0330 with it. The mean for topo was −0.400, well outside
  the 0.050 limit, while rock gained 0.176. All observations remain
  in the primary comparison. See the [error audit](final_errors.csv).

No predictions were undefined in 387,072 synthetic test rows per
method. Each method gave three undefined predictions in 830 real
test rows, one each on painters splits 1, 2 and 3. The evaluation
used the training mean for those rows. Large finite errors remain
in the scores even when a warning fired.

### Recovery, screening and stability

| Preset | Structural matches | Exact basis proofs | Exact fitted coefficients proved | Any rejection on 120 null pools | Wilson 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| default | 14 | 19 | 0 | 2 | 0.46–5.87% |
| compact | 14 | 19 | 0 | 1 | 0.15–4.57% |
| minimal | 16 | 24 | 0 | 3 | 0.85–7.09% |

Recovery counts use the 576 synthetic splits. The structural check
compares the selected forms up to scalar factors and offsets.
The [independent algebraic check](../penalized_path/recovery_check.py)
asks whether some coefficients could express the target exactly on
the common domain. It only attempts a proof for models with matching
inputs and no more features than true terms. That gave 67 eligible
fits each for default and `compact`, and 178 for `minimal`. A larger
eligible set gives more opportunities for a proof. All 19 default
proofs recurred for both alternatives. None of the proofs extended
to the actual fitted coefficients, including the intercept. These
counts give little evidence about exact recovery in general.

The screen tests the null that each candidate is independent of the
target. All presets use the same permutation procedure and BY correction
at a target FDR of 0.10. Under the global null the false discovery
rate equals the probability of at least one rejection. The [controls](controls.csv)
showed no evidence of inflation in this experiment. On the mixed
signal problems no rejected candidate used only known independent
inputs. That check misses nulls involving a signal variable. Conversely,
an expression can involve an irrelevant input and still depend on the
response. In 61%, 53% and 40% of synthetic fits respectively, the
selected features used at least one input outside the true formula,
including correlated proxies. The guarantee applies to the screened
set under its assumptions. It does not transfer to every shorter
equation or to choosing a preset after comparing screens.

All three settings recovered the same one-term fit across the 24
near-constant controls with mean test R² above 0.99999. On 48 other
fixed splits with three estimator seeds each, the median within-split
standard deviations of R² were 0.0032, 0.0052 and 0.0052 in table
order. For nodes they were 13.3, 15.0 and 6.8. The median of the
average pairwise Jaccard similarities of selected formula strings
was 0.091, 0.081 and 0.170. Exact string overlap is a strict measure
that misses algebraic equivalences. See the [seed records](stability.csv).

Relative to the default, 32 of 288 synthetic pools for `compact`
and 62 for `minimal` lost more than 0.005 on both splits. At a loss
of 0.05 the counts fell to two and zero. The stronger penalty often
cost a little accuracy. A narrower search had more large losses.

## Why did compact lose accuracy?

When `max_features` is unset, beam width controls two things. It
limits expressions at each depth and caps the score-ranked candidates
before the independent screen. Residual slots can still add terms.
After seeing the results we crossed these limits in 1,232 additional
fits on the same 616 splits. The [paired comparisons](limits.csv)
are diagnostic. They did not enter tuning.

| Beam width | Candidate cap | Synthetic mean ΔR² | Root of absolute difference ΔR² | Real mean ΔR² | Synthetic losses > 0.05 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 50 | 0 | 0 | 0 | 0 |
| 25 | 50 | −0.00601 | −0.04622 | −0.01015 | 22 |
| 50 | 25 | −0.00265 | −0.00884 | −0.00842 | 7 |
| 25 | 25 | −0.00869 | −0.05244 | −0.01027 | 21 |

On the worst synthetic split, changing only the cap left R² at
0.9719 and retained `abs(x0-x1)`. Changing only the width produced
the intercept alone, exactly as in `compact`. On rock split 3,
either change alone reproduced the same poor predictions as
`compact`. Attributing the real loss to either change alone would
miss this overlap.

For every split, subtract the effect of halving width at cap 50
from its effect at cap 25. The [mean interaction](interactions.csv)
was −0.00004 [−0.00160, +0.00148] on the new laws and +0.00829
[−0.00179, +0.01712] on the real datasets. The mean absolute
interactions were 0.00904 and 0.05390. Opposite changes on different
splits can cancel in the mean. Even with a median ΔR² of zero,
`compact` produced exactly the default predictions on only 85 of
576 synthetic splits.

## Search and validation

The [protocol](PROTOCOL.md) was committed at `92d09e2`.
[The search](search_space.py) included 71 candidates, comprising the
original regressor, 38 single-parameter changes, eight pairs of costs
or thresholds and 24 seeded joint draws. The [ranking](select_presets.py)
was committed before opening the development results. It assigns
80% weight to synthetic problems and 20% to real datasets. Its weights
and finite grid are design decisions. The winners are relative to
those choices.

The 5,964 development fits used six laws and four real datasets.
The top four per objective and the reference produced a
[shortlist](shortlist.json) of 13. The 2,665 validation fits used five
different laws and five more datasets. No backward elimination setting
advanced. A wider search and a cost per beam node could improve some
scores. Increasing only the forward tolerance shortened equations but
led to large losses on some small real datasets.

| Validation setting | Synthetic mean ΔR² | Real mean ΔR² | Synthetic node saving | Real node saving |
| --- | ---: | ---: | ---: | ---: |
| Width 100 | +0.00050 | +0.04095 | −29.5% | −0.1% |
| Width 25 | +0.00032 | +0.05181 | 26.9% | 16.5% |
| Forward tolerance 0.0025 | −0.00256 | −0.17017 | 43.2% | 41.5% |
| Both costs in minimal | −0.00277 | −0.04618 | 58.3% | 55.5% |

The best validation rank for prediction went to width 100. It used
1.64 times the default median paired CPU on synthetic data and 1.33
on real data, above the 1.25 limit. Width 25 lost 0.09242 on survey
on average, beyond the 0.01 limit for a new default. Its mean gain
on the five real datasets included +0.33375 on swiss. None of the
settings qualified to replace the default.

Width 25 ranked first for both size objectives. The protocol required
successively smaller settings. The highest ranked choice smaller
than width 25 for the minimal objective was the pair of costs. The
distinct size requirement matters. The results support offering a
choice of tradeoffs. They do not show that three natural groups exist.

Single splits affected the rankings. A 0.01 beam cost gained 0.00607
mean R² on development simulations. Removing its best split changed
this to −0.00036. The pair of costs ranked first for the minimal
objective in all ten development checks omitting one law or real
dataset. On validation, width 25 ranked first for this objective in
eight of ten checks before the distinct size constraint. See the
[split influence](influence.csv), [omissions](omissions.csv),
[development](development.csv) and [validation](validation.csv)
records. Neither sensitivity analysis changed a choice.

## Secondary checks on earlier splits

All 1,640 default fits reproduced the archived R² within the stated
tolerance. The [full comparison](history.csv) includes each dataset,
paired intervals and the three size distributions summarized by
their means and medians. These are previously examined problems.

| Panel | Splits | Mean R², default | Mean ΔR², compact | Mean ΔR², minimal | Median nodes, default / compact / minimal |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wide, 75/25 | 45 | 0.66841 | −0.01104 | −0.00081 | 147 / 107 / 61 |
| Wide, 70/30 | 25 | 0.64332 | −0.00056 | −0.57499 | 148 / 107 / 63 |
| Release, real | 30 | 0.68532 | −0.00113 | −0.01551 | 77 / 70.5 / 46 |
| Earlier independent, real | 20 | 0.61627 | −0.00876 | −0.01177 | 181.5 / 125.5 / 56.5 |
| SRBench black box | 60 | 0.58367 | −0.00128 | +0.02347 | 179.5 / 152.5 / 57 |
| SRBench first principles | 65 | 0.79016 | +0.00329 | −0.25506 | 20 / 20 / 17 |
| Known laws | 60 | 0.99721 | 0 | −0.00066 | 10 / 10 / 10.5 |
| Stress | 180 | 0.99996 | 0 | 0 | 7 / 7 / 7 |
| Signal and null designs | 1,000 | 0.55073 | +0.00135 | +0.00203 | 52 / 33 / 9 |
| Irrelevant inputs | 40 | 0.94168 | +0.00011 | +0.00061 | 17.5 / 16 / 6 |
| Release, synthetic | 90 | 0.96241 | −0.00065 | −0.00061 | 10.5 / 10.5 / 9 |
| Earlier independent, synthetic | 25 | 0.95362 | −0.00486 | −0.00316 | 9 / 9 / 9 |

These are medians over individual splits. Earlier reports sometimes
took the median of dataset medians. The SRBench wrapper retained
the previously chosen training grid on each split. It specified
width 100 on 30 black-box splits and one first-principles split,
overriding the only change in `compact`. The known-law protocol
specified width 40 throughout. All three settings matched the
expected terms up to scale on 40 of 45 checkable known-law splits
and all 180 stress splits. The other 15 known-law cases have no
reference terms. These checks differ from literal coefficient equality.

- On the nine wide datasets, the near-zero mean change of `minimal`
  hides a median change of −0.00663 and 26 losses over 0.005.
  All six real release datasets lost over 0.005 on average.
- [Eyedata split 2](release_errors.csv) dominates the separate
  five-dataset comparison. The default and `minimal` both warned.
  The latter scored −14.159. One finite prediction accounted for
  98.8% of squared error. The leading term was
  `(x181/x41)/(x41-x123)`. Its outer divisor was 5.1% of the closest
  training magnitude to zero. Removing this term retrospectively
  raised R² to 0.715. The diagnostic used the test error and is
  unsuitable for selection.
- On the black-box panel, `minimal` had a mean change of +0.02347
  [−0.01028, +0.06092] and median change of −0.00342. It reached
  the earlier 40–60 node target here. On first principles it missed
  the 8–12 target. The [Kepler audit](panel_errors.csv) found a
  separate failure. On seed 4426, `minimal` replaced a power near
  1.5 with the input alone. R² went from 0.99964 to −13.997.
  On seed 21962, no null was rejected and the fit returned an
  intercept. Neither case involved a denominator.

The [domain study](../domain_stability/README.md) tests whether a
check on shortlisted candidates or a cost for proximity to a
domain boundary would help.

## Large finite errors and poles

A simple stress test uses one term, `0.04977*(x0+x2)/cos(0.72*x1)`.
It illustrates a possible failure mechanism. It does not reconstruct a
full model or establish its test R². With the displayed frequency
taken as exact, the first positive pole is π / 1.44 ≈ 2.181662.

| x1 | Term for x0 + x2 = 1 |
| ---: | ---: |
| 2.0000 | 0.3816 |
| 2.1700 | 5.9277 |
| 2.1800 | 41.6024 |
| 2.1816 | 1122.7972 |
| 2.1820 | −204.2490 |

On 500 equally spaced search inputs starting at 0.25, the evaluator
allowed the quotient when the range ended at 2.00 and excluded it for
endpoints of 2.12 and 2.20. The [existing guard](../denominator_guard/README.md)
measures proximity to zero on the search rows. A new row can be far
outside that experience while all the calculations remain finite.
A node penalty cannot distinguish two frequencies with poles in
different places. Rounding the frequency itself moves the pole.

Two [validation cases](validation_errors.csv) illustrate why a general
penalty needs testing. These are post hoc diagnostics. The feature to
drop was identified using the worst test residual and its largest
absolute contribution. The remaining coefficients were refitted on
training rows. Such a choice cannot serve as a prediction rule.

- On swiss split 1, minimal warned. One row contributed 47.9% of its
  total squared error. The leading term was `x1/x2 + sqrt(x2)`. The
  divisor was half its smallest absolute training value. Dropping
  the term reduced that row's squared error by 94.3% and raised R²
  from −2.422 to −0.354. Even the refit did poorly.
- On USJudgeRatings split 1, minimal used a reciprocal. Its divisor
  on the worst row was 92% of the closest training value to zero.
  Dropping the term improved the error on that row, yet the score
  over the entire split fell from 0.959 to 0.830.

In the independent [real-data audit](final_errors.csv), 14 of 120
batches gave an extrapolation warning. Six of nine negative R²
scores had a warning. A warning is a reason to inspect a prediction.
It does not tell whether the prediction is accurate.

For extrapolation, specify the intended input range before fitting.
When the operating range is known, an interval check can detect zeros
of a cosine even between observations. For correlated inputs the full
rectangle of observed ranges may include impossible combinations.
Validate on realistic boundary regions. Test continuous factors,
input reciprocals and oscillatory denominators separately.

Rounding coefficients and removing a small intercept also change
the fitted function. Whether a coefficient is small depends on units.
A useful experiment would transform units, compare the actual changes
in prediction on training folds, and check the operating domain.
[Algebraic factoring](../symbolic_simplification/README.md) can shorten
an export without making that approximation. No new rounding or pole
penalty enters the presets.

## Using the results

Use the default when prediction takes priority. Try factoring a
finished equation before changing the fit. If the number of terms
matters, compare `minimal` on representative training folds,
including boundary cases when extrapolation is expected. Consider
`compact` when search cost matters. Always retain a separate test
set. None of the size reductions or error limits is a guarantee for
an individual fit.

See [reproduction instructions](REPRODUCE.md) for the environment,
saved records, decisions and interactive split viewer. The viewer
lists the largest losses first. The two width and cap panels isolate
the search changes. Real-data warnings apply to a whole prediction
batch. Historical splits are exploratory. Any future revision needs
new evaluation datasets and laws.
