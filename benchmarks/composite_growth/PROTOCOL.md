# Growth of fitted expressions

Use the regression code at 830e39b with the numerical overflow repair
in this branch. Keep fitted frequencies, support constraints, candidate
generation, permutation tests, BY adjustment and forward selection fixed.
This study concerns finite predictions after that pipeline. A retry of
the final affine sum on floating-point overflow is a separate correctness
check. It must leave ordinary outputs alone.

## Decisions fixed before new outcomes

Measure the whole expression in target units. For a training target with
population SD s, the prediction alarm is a finite prediction outside
[min(y) − 4s, max(y) + 4s]. Compare its detection and false alarms with
the estimator's existing feature-range warnings, down to individual rows.
Keep undefined values separate. A large value alone cannot tell us
whether the response really grows.

Use identical fitted models for the following comparisons.

| Rule | Intervention |
| :-- | :-- |
| Original | Unmodified predictions |
| Structural | Delete terms containing an exponential whose argument includes division, reciprocal, inverse shift or negative power |
| Stress | Delete all terms whose training perturbations exceed the contribution limit below |
| Protected | Accept Stress only if training R² falls by at most 0.005 |
| Switch | Use Protected only on alarm rows |
| Backup | On alarm rows use a precomputed alternative omitting the most extrapolated term and terms sharing its divisors, subject to the same training loss limit |
| Cap | Project the prediction onto the alarm interval |

For each fitted term, perturb one contributing input at a time by
±1/80, ±2/80, …, ±8/80 of its training span. Use at most 256 evenly
spaced training rows plus the rows where each input is smallest
and largest and each absolute divisor is smallest. Reuse each
perturbed value throughout the tree. A finite term moving past its
training range by more than 4s in absolute weighted contribution, or
an overflow on a probe, triggers Stress. Ignore undefined probe points
such as log of a negative number. A probe can break a correlation and
does not define the physical support. This is a sensitivity experiment.

All refits keep the surviving standardized columns and clone the original
ridge or ridge CV procedure. With no columns use the training mean.
Recompute every group refit on the training rows before testing. For
Backup measure each term's distance outside its training range times
the absolute unstandardized coefficient. Break ties by original order.
If none extrapolates or the chosen refit fails the loss check, retain
the original. A test input can only route its own prediction through an
already fitted rule. No test response or test batch statistic may enter
that decision. Never rescue an undefined original by a conditional rule.
Switch, Backup and Cap are prediction policies with no single symbolic
equation. The original screening statement is about the original screen.
No stronger claim follows from these post-fit decisions.

## Panels

- Develop and debug on separate fixtures. Reproduce the six previously
  observed extreme fits on the product ratio, BlogFeedback and eyedata.
  Include all earlier fixed fits below −1 on the independent panel and
  the paired incumbents and nominees with losses above 0.05. These
  selected cases are forensic and give no estimate of incidence.
- Use constructed equations to isolate growth mechanisms under two
  alternative continuations of the same observations. Compare strong
  and weak exponential ratios, a negative exponential, reciprocal,
  computed divisor, power, positive denominator and bounded oscillation.
  These fixtures exercise fixed expressions without automatic selection.
- Reserve eight new laws, twelve independent pools per law and six real
  regressions with six splits each. Use the three existing presets and
  both depth-3 configurations implicated in the extreme exponential
  errors. Assess in-range and shifted rows separately. Use the law and
  dataset as the independent units. Controls use 80 independent
  pure-noise pools. Definitions are in [samples.py](samples.py).
- On each law cross 96 or 384 training rows with 6 or 12 predictors
  and clean, noisy or measured inputs. The shifted panel lowers an input
  or its proxy. For the six real problems use 60% training, 20% random
  interior and 20% at one end of the first predictor, alternating ends.
  Repeated tails can include the same observations. Fit one ordinary
  default per pure-noise pool. Use 12 pairs per fixed mechanism.
- Freeze all thresholds and code before the independent runs. No method
  is selected by these test scores. Paired comparisons use identical
  models and rows. Check that the screen and term list are unchanged
  and that all surviving terms came from the original selection.

## Evaluation

Report mean and median test R², paired changes, normalized RMSE, negative
and below −1 scores, errors larger than ten training response SDs,
undefined counts, worst errors, node counts, form matches on clean
problems, fit and prediction CPU, and the proportion changed. Score
undefined results at the original training mean and retain large finite
errors. Record per-split changes. Use descriptive 95% bootstrap intervals
with 10,000 draws of whole tasks and keep every repeat of each task
together. Count repeated splits, model variants and overlapping real
tails as dependent. Use row-level warning counts on this same test set.
For very large lawful responses, a small relative rounding error can exceed
ten training SDs. Also count the subset of severe errors exceeding 1% of
the absolute response distance from the training mean. This secondary
measure leaves the primary errors unchanged.

For changing a default require at least a 50% reduction in severe errors
on independent shifted data, no new severe failures on legitimate growth,
no lost clean form matches, no mean in-range R² loss over 0.002 or median
loss over 0.005, no new individual loss over 0.05 and at most 20% extra
training CPU. Check the three presets separately. Sparse events leave the
decision open. No clipped or routed prediction can silently replace the
printed equation. Keep all safeguards experimental unless supported by
fresh evidence and an explicit API decision.
