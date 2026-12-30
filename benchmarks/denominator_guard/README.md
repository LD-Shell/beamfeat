# The denominator guard's rule for input columns

beamfeat 0.7.0 added a guard on denominators: the search rules out a
quotient or reciprocal whose denominator comes within a margin of zero on
the search rows. In small samples it also ruled out input columns that never
come near zero, so laws such as V²/R, ln 2 / ln(1 + g), 1/n² and 1/S could
not be built. This study measured a narrower rule on beamfeat 0.8.2, switched
at run time: an input column on one side of zero needs only the floor
margin, and a computed denominator keeps the full one. It brings all four
laws back and leaves tecator's raw-spectra fits, the case the guard was
added for, unchanged. On the release comparison it gives no gain and no
loss: no real dataset moves by more than 0.005. Removing the guard instead
costs real data clearly.

This rule shipped in 0.8.3. 0.9.0 replaces it: an input column needs twice
the mean gap between its ten values nearest zero, and at least the floor,
which keeps the four laws and restores PMLB's Kepler law on 4 training rows
(`../denominator_gaps/`).

0.8.3 made the rule the default. On all 1,430 items of
`benchmarks/release_comparison/` and all 20 tecator fits here, 0.8.3 gave
this study's records for the rule, equation and score; the released rule's
records are 0.8.2's (`results/reproduction.md`).

## The rules

`guard.py` switches the rule at run time and leaves beamfeat unchanged;
`PROVENANCE.md` has the details. The guard applies on the search rows, half
the training rows by default.

| rule | denominator that is an input column | any other denominator |
| :-- | :-- | :-- |
| released (0.7.0 to 0.8.2) | on one side of zero, at least max(1% of its range, twice the range of its 10 values nearest zero) from it | the same |
| fix (0.8.3) | on one side of zero, at least 1% of its range from it | the same as released |
| none (0.6.x) | reciprocal: no exact zero; division: no check | the same |

## Release comparison: fix against released

| study | items | equations changed | released → fix |
| :-- | --: | --: | :-- |
| stress | 180 | 0 | exact recovery 1.000 → 1.000 |
| Feynman | 60 | 0 | solved 0.833 → 0.833; exact form 0.889 → 0.889 |
| junk columns | 40 | 0 | equation with a junk column 0.675 → 0.675 |
| calibration designs | 1,000 | 91, all in proxy cells | term outside x0, x1, x2: 0.684 → 0.683; power 0.945 → 0.944; global null: 2/200 → 2/200 |
| suite, synthetic | 90 | 8 | recovered 1.000 → 1.000; false-feature rate 0 → 0 |
| real datasets | 60 fits | 23 | below |

Real data, held-out score averaged over 5 splits (R²; accuracy for
breast_cancer):

| dataset | released | fix, Δ | splits changed |
| :-- | --: | --: | --: |
| breast_cancer | 0.9708 | +0.0047 | 5 |
| tips | 0.4723 | −0.0021 | 4 |
| california_housing | 0.6900 | −0.0042 | 4 |
| communities | 0.6468 | −0.0023 | 4 |
| superconduct | 0.7466 | −0.0010 | 5 |
| riboflavin | 0.5165 | −0.0036 | 1 |
| the other six | | 0 | 0 |

Of the 23 changed real fits, 8 score higher, 14 lower and 1 the same. The
mean over all 60 real fits is −0.0007. A sign-flip test on the changed fits
fails to reject the null of equal means (p = 0.40). On the high-dimensional
sets the fix prints 0.48 fewer terms on average. Every table:
`results/summary.md`.

## tecator

The documented split, five seeds. E1 holds 8 samples with more fat than any
training sample (54.7 to 58.5%). Errors are in percentage points of fat.

| spectra | rule | seeds changed | RMSE T | RMSE E1, mean (worst) | RMSE E2 | E1 predictions |
| :-- | :-- | --: | --: | --: | --: | --: |
| raw | released | | 1.33 | 1.99 (3.29) | 1.17 | 53 to 63 |
| raw | fix | 0 | 1.33 | 1.99 (3.29) | 1.17 | 53 to 63 |
| raw | none | 3 | 1.21 | 4.09 (13.04) | 1.19 | 26 to 62 |
| 2nd derivative | released | | 0.64 | 1.74 (2.21) | 0.43 | 52 to 60 |
| 2nd derivative | fix | 4 | 0.62 | 1.87 (2.46) | 0.53 | 53 to 63 |
| 2nd derivative | none | 4 | 0.62 | 1.79 (2.46) | 0.50 | 53 to 63 |

The fix keeps the guard where it mattered: without any guard, one
raw-spectra seed predicts 26% fat for samples with at least 54.7%. On
second-derivative spectra the fix allows further channels as denominators
(x31, x32, x56, x81). E1 error falls on two seeds and rises on two. On the
five random 75/25 splits the derivative fits score R² 0.9959 released and
0.9949 with the fix; the raw fits are unchanged (0.9898).

## Laws that divide by an input column

Each case is fitted with its example's data, settings and seed
(`cases.py`; the same fits are tests in
`tests/test_estimators.py::TestInputColumnDenominators`).

| case | released | fix | none |
| :-- | :-- | :-- | :-- |
| electrical power, V²/R (300 rows) | `(exp(-0.045*R) * (V)^2)`, … | `((V / R) * V)` | `((V / R) * V)` |
| doubling time, ln 2 / ln(1 + g) (300 rows) | `exp(-63.2*g)`, `g` | `1/(g)` | `1/(g)` |
| Balmer series, 1/n² (28 rows) | `exp(-2*log(x0))` | `(1/(x0))^2` | `(1/(x0))^2` |
| Lineweaver–Burk coordinate, 1/S (120 rows) | `exp(-log(S))`, … | `1/(S)`, `(1/(S))^2` | `1/(S)`, … |

On its 60 search rows, S comes no closer to zero than 1.41. The released
margin there is 9.42; the fix's floor is 0.29. Releases 0.3.0 to 0.6.0
printed V²/R.

## Without the guard

- eyedata: −0.216 on average; split 2 falls from 0.016 to −0.996.
- california_housing split 4 has no score. The fit keeps
  `((x0 / x5) / log(x2))`, and log(AveRooms) is zero on one held-out row.
- The other 31 real fits whose score changed average −0.0070 (sign-flip
  p = 0.02).
- tecator raw spectra: the 26% prediction above.

The fix keeps each of these protections. eyedata and the tecator raw fits do
not change, and `log(x2)` is a computed denominator, so it keeps the full
margin.

## Why 0.8.3 makes the fix the default

- No real-data cost: the release comparison counts a real dataset as better
  or worse only when its mean held-out score moves by more than 0.005. By
  that measure the fix is 0 better, 12 same, 0 worse. The guard itself
  shipped always on at 3 better, 9 same, 0 worse.
- A clear gain where it is aimed: 4 of 4 laws, against 0 of 4. The release
  comparison has no small sample with a reciprocal law, so it cannot show
  this gain.
- It undoes a regression of 0.7.0 and keeps every protection the guard was
  added for.

What gives pause: on second-derivative spectra the fix is slightly worse on
three of four tecator measures (random-split RMSE 0.89 → 0.99, E1 1.74 →
1.87, E2 0.43 → 0.53). These come from five fits, and E1 and E2 hold 8 and
17 samples.

One risk the comparison cannot rule out: a new row at or near zero in an
input column used as a denominator, such as a [0, 1] column whose training
rows start at 0.01. The fix allows more such denominators than 0.8.2. None
of the 1,430 items met one. `ExtrapolationWarning` flags a new row where
such a quotient goes more than one width of its training range beyond it.

## In 0.8.3

An operator with a pole names the operand it divides by
(`OperatorSpec.denominator`) and the domain that applies when that operand
is an input column (`OperatorSpec.input_domain`); `reciprocal` and `div`
set both. `Evaluator.evaluate` and the planned batches of the search decide
from the expression's node whether the denominator is an input column.
`guard.py` tells them apart by array identity, which is enough to measure
the rule on 0.8.2 but not a design for the package. The fitted shifts
(`inv_shift`, `log_shift`) and negative powers in `pow` keep the full
margin; this study did not measure them.

## Limits

- Five splits per real dataset, too few to test each dataset's difference
  on its own.
- tecator's E1 has 8 samples.
- Four laws, all of one pattern: a few hundred rows or fewer, and a column
  whose values near zero are spread out.
- beamfeat at its defaults only.

## Files

| file | content |
| :-- | :-- |
| `guard.py`, `check_guard.py` | the run-time rules on beamfeat 0.8.2, and 16 checks of them |
| `harness.py`, `run_release.sh` | the release comparison under the three rules |
| `tecator.py`, `cases.py` | tecator, and the four laws |
| `check_reproduction.py`, `report.py` | the arms against 0.8.2's and 0.8.3's records (tecator's as of commit 7b42a91), and the tables |
| `results/` | records, `reproduction.md`, `summary.md` |
| `environment.txt` | the packages of the run's environment |
| `PROVENANCE.md` | sources, environment, rerun |
