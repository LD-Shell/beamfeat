# Domain checks on shortlisted expressions

This is an exploratory study. No option is eligible to become a
default in this study. The earlier examples motivated the cases.
Do not use those scores or the evaluation rows for selection.

| Variant | Remove proven violations inside the required box | Charge 0.005 forward R² for a violation in a larger box |
| --- | --- | --- |
| A | no | no |
| B | yes | no |
| C | no | yes |
| D | yes | yes |

The expanded box adds 10% of each side length at both ends. It
includes the required box. The charge applies once per feature,
regardless of the number of problems in it. Uncertain cases are
recorded and incur no automatic action. No per-problem thresholds.
All operators including fitted sine and cosine remain available
on the same terms in every run. Use full precision, preserve search
order and repeat the independent screen and ridge refit. Apply the
penalty only to forward ranking and stopping. The first term is
always chosen if any null is rejected.

Use 16 independent pools for each of six laws. Generate three
independent inputs in [0.5, 2], 240 training rows and 512 fresh
rows each for interpolation and extrapolation. For extrapolation
draw one random input from [0.2, 0.5] or [2, 2.35]. Declare
[0.2, 2.35] for all three inputs before drawing any observations.
Alternate noiseless and 10% noise trials, scaled using independent
calibration samples. Include periodic, shifted logarithmic, root,
bounded oscillating quotient, product over sum and near-pole cases.
The last case has a real pole outside the required box but inside
the enlarged box. A penalty could hurt.

On cars, hills, Animals and cpus hold out the upper fifth by the
first input and a random quarter of the rest. Use five seeds.
For this sensitivity check assume the full search-row rectangle is
required. That assumption can be wrong. The real extrapolation
rows are shared across seeds. They assess a shift in inputs,
without any guarantee that a given response will extrapolate.

Compare each variant on identical rows and seeds. Report test R²,
normalized RMSE, counts of R² below zero and below −1, undefined
predictions, errors above ten training response standard deviations,
full symbolic node counts, terms, sufficient proofs of exact recovery
on the common domain, fit CPU and screening outcomes. Score undefined
values at the training mean and count them separately. Resample
independent pools within law or entire real datasets for uncertainty.
Do not tune on these observations. A larger independent comparison
would be needed to choose a policy.
