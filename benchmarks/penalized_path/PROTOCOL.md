# Penalized forward path, fixed comparison

The previous [ablation](../complexity_ablation/README.md) raised a
specific question. Do the two fixed costs with validation of forward
prefixes preserve the structural recovery of backward elimination
while improving its test accuracy? P is the sole candidate. There is
no parameter search. Freeze the comparison, laws and code before any
new evaluation. The earlier panels remain exploratory.

| Equation choice | No costs | Light node and beam costs |
| --- | --- | --- |
| Ordinary forward fit on the full allocation | A | J |
| Reserve 20%, ignore its scores | B | Q |
| Reserve 20%, validate prefixes | C | P |
| Also search refitted deletions | D | H |

Use the same BeamFeatRegressor defaults, outer halves and model seed
within each comparison. The two costs are 0.0001 per forward node and
0.002 per beam node. The validation tolerance is 0.005. Every final
fit uses all outer training rows. Preserve BY screening at 0.10 on
separate rows. Hold features and targets of the outer test partition
out of every choice. The reference law is available to evaluation only.

The primary accuracy contrast is P − H. Measure P − J as the sum of
Q − J (reserve and reassignment) and P − Q (prefix validation).
Compare P − C to assess the cost pair on the same rows. Report the
unpenalized parallels and interactions, including (P − H) − (C − D).
Assert equal partitions across both columns, and identical screens
and ordinary forward stops within B/C/D and within Q/P/H. Trace
individual changes and validation scores. Repeat a subset with only
the estimator seed changed.

## Fresh laws

Generate new independent pools for each of the following core targets.
Letters a through f denote the first six input columns.

| Name | Core |
| --- | --- |
| Imbalance | (a − b) / (a + b) |
| Entropy terms | −a log(a) − b log(b) |
| Discriminant | b² − 4ac |
| Log cusp | abs(log(ab)) |
| Exposure | a(1 − exp(−bc)) |
| Damped wave | exp(−a) cos(4b) |
| Resonance | 1 / (1 + 4(ab − 1)²) |
| Reciprocal roots | sqrt(a) / b + sqrt(b) / a |

Cross each law with 96, 384 and 1,536 training rows, 6 or 96 columns,
noise scales 0, 0.15 and 0.50, and three strengths. The sparse target
is the core. In weak and strong targets add e sqrt(d) and subtract
log(f), each scaled on independent calibration draws to 0.1 or 1.0
times the standard deviation of the core. Inputs start uniform on
[0.5, 2]. Balance proxies and rotate disturbances in noisy pools as
in the first study. Use two random half splits per independent pool.
These give 432 pools and 864 paired splits. Separately use 120 new
global-null and 24 near-constant pools with one split each. The six
and 96 column cases include all inputs required by the densest laws.

## Reading the results

Use the earlier [measures and limitations](../complexity_ablation/METHODS.md).
All individual scores use the training mean for undefined predictions.
Count the entire unrounded export. Report structural recovery and exact
coefficient agreement separately. Use 2,000 paired bootstrap samples of
whole pools within fixed law and training size for overall and law
intervals, 500 for smaller groups. Report individual losses over 0.10
and repeats within pools. Measure fit CPU, wall time and peak process
RSS on one split per law, size and width with uncached fresh workers.

Call P a supported compact alternative only if all three conditions hold.

1. The lower 95% bound for mean P − H in R² is above zero and the
   structural recovery rate falls by at most one percentage point.
2. P uses at least 20% fewer total nodes than J without a larger median.
3. P passes all the [original independent criteria](../complexity_ablation/PROTOCOL.md)
   against A, including the mean loss limit of 0.002, median limit of
   0.005 and lower confidence bound of −0.005.

These are deliberately stronger criteria than simply finding a smaller
median. Other contrasts are descriptive. Report the original 120 real
splits as a secondary check using the same earlier definitions. Keep
the estimator and defaults unchanged. Any further proposal requires
new independent evidence.
