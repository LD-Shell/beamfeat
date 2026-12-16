# Choosing three fixed regression presets

Revision `dc486fd` is the baseline. Presets are fitted once per call
with ordinary training inputs. Their settings are chosen offline. All
three share the current screen, BY correction, 0.10 target, ridge
procedure and final refit on all training rows. No candidate changes
operators, screening level, correction or input tests. The error rate
applies to the screened set under its assumptions. Choosing a smaller
subset gives no additional control on that subset.

## Separate panels

Use different laws and real datasets at each stage. Fit on exactly
the same training rows and estimator seed across settings. The outer
response, law, noise and data identity never reach fit. Real data come
from R packages datasets, lattice and MASS. Use complete cases and
fixed columns. Hold out a quarter at random. Use one half of each
synthetic pool for testing. Noise is calibrated on independent draws.

| Stage | Synthetic cores | Real datasets |
| --- | --- | --- |
| Development | product, ratio, log of sum, exponential of product, sine of product, sum of square and log | faithful, LifeCycleSavings, cats, ethanol |
| Validation | product of shifted factors, inverse quadratic, sine plus cosine, root of sum of squares, linear times log | USJudgeRatings, quakes, survey, mcycle, swiss |
| Final | sum of cubes, parallel combination, decaying difference of exponentials, phase modulation, log ratio with offsets, bilinear contrast, root of an absolute difference, saturation with a variable power | crabs, airquality, UScereal, rock, trees, snails, painters, topo |

Development uses 96 or 384 training rows, 6 or 48 inputs, three noise
levels and one outer split. Validation and final use 96, 384 or 1,536
training rows and 6 or 96 inputs. Each pool supplies two overlapping
outer splits. Validation uses one independent pool per cell and final
uses two. Rotate sparsity, interaction strength, correlated proxies,
measurement noise, outliers and heteroscedasticity. Use three real
splits for development and five thereafter. Separate null and
near-constant controls and additional estimator seeds are for
evaluation only. Use all previous SRBench, wide and release studies
only after the settings are frozen. Never tune on their scores.

## Search and decision

Use fixed single-parameter alternatives and a seeded joint search.
Include beam width 25–200, depth 1–3, forward tolerance 0.0001–0.02,
node cost 0–0.001, beam cost 0–0.01, all three equation choices,
validation fractions 0.1–0.3, equation tolerances 0–0.02, redundancy
0.90–0.99, 0–20 residual slots and optional forward tests at 0.01–0.10.
The search samples this space. It does not enumerate the Cartesian product.

Give synthetic and real panels weights of 0.8 and 0.2 in each ranking.
Measure changes from the paired baseline within each panel. Combine
mean and median R² loss, worst family or dataset mean, lower-tail
loss, split variability, structural recovery, undefined predictions,
fit CPU and distance from the desired total node ratio. Use all
splits, including negative scores. Promote the four best distinct
settings per objective from development plus the baseline. Rank them
again on validation alone. The two size objectives require decreasing
total size. Penalize missing a size band and exceeding a loss limit.
Freeze one setting per preset before any final scoring.

| Preset | Desired reduction | Median R² loss limit | Mean loss limit | Worst family or dataset mean loss |
| --- | ---: | ---: | ---: | ---: |
| default | no constraint | 0 | 0 | 0.01 |
| compact | 30–50% | 0.005 | 0.005 | 0.025 |
| minimal | 50–75% | 0.015 | 0.015 | 0.050 |

Keep the original default unless validation shows a positive mean gain
on both panels, no median loss, no structural loss, no rise in
undefined predictions, at most 25% extra median CPU and no excessive
family or dataset regressions. A replacement also needs a positive
lower 95% bound on the independent synthetic mean gain, and must
repeat the validation checks on final data. If evidence falls short,
retain the original. Do not replace either optional choice after the
freeze. Report missed targets and label the options experimental.

Evaluate each panel separately. The lower end of each reduction band
is the minimum saving. Further savings are welcome if accuracy holds.
For either shorter preset also require no more than one percentage
point of lost structural recovery, no higher rate of undefined
predictions, median paired CPU and memory ratios at most 1.25, and
no detected inflation on independent global-null pools (lower Wilson
95% bound no greater than 0.10). No claim of a general-purpose
improvement if any requirement is missed.

Use the full unrounded symbolic tree including coefficients and
intercept. Report exact basis matches separately from literal fitted
coefficient agreement. Use a training-mean fallback for undefined
predictions and count them. Report per-split changes, clustered 95%
intervals resampling whole pools within laws or whole real datasets,
seed stability, runtime and process peak memory. Secondary historical
checks cannot revise these choices.
