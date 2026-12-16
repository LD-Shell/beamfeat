# Separate preset check

The assignments, equations, settings, ranking and thresholds here are
fixed before the new panel runs. Only development and validation outcomes
may nominate challengers. Never read the historical test tables in that
decision. The independent data are defined in [panels_single.py](panels_single.py)
and [fresh.R](fresh.R). Use complete cases and a numeric target in the
last column. The synthetic and real problems differ between stages.

| Stage | Synthetic laws | Real datasets |
| --- | --- | --- |
| Development | Difference of cubes, shifted product ratio, amplitude modulation, exponential of a contrast | attitude, Rubber |
| Validation | Root of an offset product, square over sum, log of an offset product, modulated ratio | stormer, gilgais, cloth |
| Final | Four-factor product, ratio of two products, angle of a contrast, log of summed squares plus one, product of two waves, exponential of cosine, squared positive part, reciprocal square root of one plus a product | stackloss, Cars93, fgl, attenu, whiteside, MathAchSchool, nlschools |

Each development and validation law uses six pools. Each final law
uses twelve, with 96, 384 or 1,024 training rows, 6 or 48 inputs and
an equal number of independent test rows. At width 48 include four
correlated proxy columns. Cross the final designs with clean and
corrupted responses or inputs. Rotate Gaussian noise, heteroscedasticity,
outliers and predictor error. Set noise scales on separate draws.
Keep additional 120 independent pure-noise and 12 near-constant problems
outside the ranking. Check global-null rejections at 0.10 with Wilson
intervals. No post-selection guarantee is assumed for tuned models.

Use three random real splits for development and validation, five for
final. Hold out 25% of rows or groups. Keep classrooms together for
nlschools and earthquake events for attenu, in the inner and outer
partitions. Drop the group identifier before fitting.

## Choosing challengers

Fit all settings on development. Rank challengers by average change
in test R² from their own incumbent, with equal weight on synthetic
and real means. Break ties by lower total nodes and then label.
Shortlist two per role. For Balanced include A–F and wide2. For Compact
include compact3, compact2t and D. For Minimal include minimal3,
minimal2t and minimal3t. Apply the same ranking within each shortlist
on validation. Record a single challenger in each role even if neither
improves on the incumbent. Lock the nominees before final evaluation.
Timing is a separate acceptance measure so timing noise cannot change
the ranking. Report all other fixed settings as secondary diagnostics.

Use the [single-fit targets](PROTOCOL.md). In addition require Compact
to keep a CPU advantage and Minimal to remove at least 25% of total
nodes relative to Balanced. Look for positive gains over each incumbent
on both validation and final panels and a positive lower 95% confidence
limit for the final synthetic gain before suggesting a change. Test each
role separately. The data are insufficient to justify changing a
default solely on a high-ranking point estimate.

## Tuned reference

For the final tasks run the actual v0.9.0 Shared 6 score and the
0.9.1 Shared 6 and Trig 8 scores, Trig 8 fold size and Trig 8 two
finalists. Use inner three-fold validation exclusively on the training
split. Resolve duplicate category settings on the current fit's rows.
Use the same 0.005 eligibility rule, tie order and full-precision
wrapper nodes as the [refit study](../refit_size/PROTOCOL.md).
Compare the two finalists within Trig 8, with Shared 6 as the reference
for adoption. Count every required distinct validation fit, score,
size comparison and refit as if the method ran alone. Do not charge
test prediction to fitting time.

Measure on all test rows, replacing undefined predictions with the
training target mean and recording them. Retain extreme scores.
Use exact proportional-term checks for clean synthetic cases after
scoring. These checks do not certify coefficient values. For intervals,
resample entire laws or real datasets with all their splits together.
Small numbers of families limit precision. Treat these data as a
separate check of generalization, not proof of universal performance.
