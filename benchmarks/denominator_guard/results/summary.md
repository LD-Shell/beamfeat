# Denominator guard: released, fixed, removed

beamfeat 0.8.2 from PyPI; the rules are switched at run time by guard.py.

## Release comparison, item by item

1430 items, 4290 fits, 0 errors. Each row pairs the same items fitted with the guard as released and under another rule; a changed equation means the printed formulas differ. Δ score is the held-out score (R², accuracy for breast_cancer) minus the released guard's, over the items where both are defined; a score is undefined when the model's held-out predictions are not all finite.

### `fix` against the released guard

| study | items | equation changed | Δ score, mean | Δ score, worst | Δ score, best | score undefined, released → fix | Δ terms | measures, released → fix |
| -- | --: | --: | --: | --: | --: | --: | --: | -- |
| designs | 1000 | 91 | -0.0000 | -0.0327 | 0.0227 | 0 → 0 | -0.01 | printed equation has a term outside x0, x1, x2: 0.684 → 0.683; power: x0*x1/x2 printed: 0.945 → 0.944 |
| stress | 180 | 0 | 0.0000 | 0.0000 | 0.0000 | 0 → 0 | 0.00 | exact recovery: 1.000 → 1.000 |
| feynman | 60 | 0 | 0.0000 | 0.0000 | 0.0000 | 0 → 0 | 0.00 | solved (R² > 0.999): 0.833 → 0.833; exact form: 0.889 → 0.889 |
| suite | 125 | 21 | 0.0001 | -0.0271 | 0.0483 | 0 → 0 | -0.02 | recovered (synthetic): 1.000 → 1.000; false-feature rate: 0.000 → 0.000 |
| highdim | 25 | 10 | -0.0014 | -0.0181 | 0.0051 | 0 → 0 | -0.48 | – |
| junk | 40 | 0 | 0.0000 | 0.0000 | 0.0000 | 0 → 0 | 0.00 | equation with a junk column: 0.675 → 0.675 |

### `none` against the released guard

| study | items | equation changed | Δ score, mean | Δ score, worst | Δ score, best | score undefined, released → none | Δ terms | measures, released → none |
| -- | --: | --: | --: | --: | --: | --: | --: | -- |
| designs | 1000 | 145 | 0.0000 | -0.0327 | 0.0227 | 0 → 0 | -0.03 | printed equation has a term outside x0, x1, x2: 0.684 → 0.682; power: x0*x1/x2 printed: 0.945 → 0.944 |
| stress | 180 | 2 | 0.0000 | 0.0000 | 0.0000 | 0 → 0 | 0.00 | exact recovery: 1.000 → 1.000 |
| feynman | 60 | 4 | 0.0001 | -0.0000 | 0.0074 | 0 → 0 | 0.05 | solved (R² > 0.999): 0.833 → 0.833; exact form: 0.889 → 0.889 |
| suite | 125 | 38 | -0.0003 | -0.0271 | 0.0173 | 0 → 1 | -0.34 | recovered (synthetic): 1.000 → 1.000; false-feature rate: 0.000 → 0.000 |
| highdim | 25 | 16 | -0.0479 | -1.0120 | 0.0033 | 0 → 0 | -0.08 | – |
| junk | 40 | 3 | 0.0001 | -0.0004 | 0.0051 | 0 → 0 | -0.05 | equation with a junk column: 0.675 → 0.650 |

### Real datasets: held-out score, mean of 5 splits

Δ is the mean over splits of the rule's score minus the released guard's. In brackets: splits whose printed equation differs from the released guard's, and splits whose held-out predictions are not all finite (score undefined, left out of Δ).

| dataset | released guard | fix, Δ | none, Δ |
| -- | --: | --: | --: |
| diabetes | 0.4328 | 0.0000 (0 of 5) | -0.0016 (2 of 5) |
| breast_cancer | 0.9708 | 0.0047 (5 of 5) | 0.0035 (5 of 5) |
| mpg | 0.8677 | 0.0000 (0 of 5) | 0.0006 (2 of 5) |
| diamonds | 0.8522 | 0.0000 (0 of 5) | 0.0003 (1 of 5) |
| penguins | 0.8032 | 0.0000 (0 of 5) | 0.0000 (0 of 5) |
| tips | 0.4723 | -0.0021 (4 of 5) | -0.0117 (4 of 5) |
| california_housing | 0.6900 | -0.0042 (4 of 5) | 0.0029 (5 of 5; 1 undefined) |
| communities | 0.6468 | -0.0023 (4 of 5) | -0.0023 (4 of 5) |
| superconduct | 0.7466 | -0.0010 (5 of 5) | -0.0065 (5 of 5) |
| tecator | 0.9919 | 0.0000 (0 of 5) | -0.0004 (4 of 5) |
| eyedata | 0.3212 | 0.0000 (0 of 5) | -0.2159 (2 of 5) |
| riboflavin | 0.5165 | -0.0036 (1 of 5) | -0.0145 (1 of 5) |

### Calibration designs

Largest share, over the 20 cells of 50 fits, of fits whose printed equation has a term outside x0, x1, x2; the global null's fits printing any term; mean power over the cells with a generating term.

| rule | largest share | in cell | global null: fits printing a term | power |
| -- | --: | -- | --: | --: |
| default | 1.000 | planted_snr1_n1000_k20 | 2/200 | 0.945 |
| fix | 1.000 | planted_snr1_n1000_k20 | 2/200 | 0.944 |
| none | 1.000 | planted_snr1_n1000_k20 | 2/200 | 0.944 |

## tecator

The documented split: train on samples 1 to 172, test on T (173 to 215) and on the extrapolation sets E1 (216 to 223, more fat than any training sample) and E2 (224 to 240); five seeds. RMSE in percentage points of fat; the E1 range is the lowest and highest prediction on E1 over the seeds (true fat there: 54.7 to 58.5%).

| method | rule | RMSE T | RMSE E1, mean | RMSE E1, worst seed | RMSE E2, mean | E1 predictions | largest excursion on E1 (widths) | seeds whose equation changed |
| -- | -- | --: | --: | --: | --: | --: | --: | --: |
| beamfeat | default | 1.33 | 1.99 | 3.29 | 1.17 | 53 to 63 | 0.53 | 0 |
| beamfeat, derivative | default | 0.64 | 1.74 | 2.21 | 0.43 | 52 to 60 | 0.20 | 0 |
| beamfeat | fix | 1.33 | 1.99 | 3.29 | 1.17 | 53 to 63 | 0.53 | 0 |
| beamfeat, derivative | fix | 0.62 | 1.87 | 2.46 | 0.53 | 53 to 63 | 0.28 | 4 |
| beamfeat | none | 1.21 | 4.09 | 13.04 | 1.19 | 26 to 62 | 2.09 | 3 |
| beamfeat, derivative | none | 0.62 | 1.79 | 2.46 | 0.50 | 53 to 63 | 0.28 | 4 |

The five random 75/25 splits:

| method | rule | held-out R² | RMSE |
| -- | -- | --: | --: |
| beamfeat | default | 0.9898 | 1.44 |
| beamfeat, derivative | default | 0.9959 | 0.89 |
| beamfeat | fix | 0.9898 | 1.44 |
| beamfeat, derivative | fix | 0.9949 | 0.99 |
| beamfeat | none | 0.9907 | 1.37 |
| beamfeat, derivative | none | 0.9947 | 1.01 |

## Laws that divide by an input column

Each case is fitted with its example's data, settings and seed; ✓ means the law is printed.

| case | law | released guard | fix | none |
| -- | -- | -- | -- | -- |
| electrical power, P = V^2/R | `((V / R) * V)` | ✗ `(exp(-0.045*R) * (V)^2), (sqrt(V) / log(R))` | ✓ `((V / R) * V)` | ✓ `((V / R) * V)` |
| doubling time, ln 2 / ln(1 + g) | `1/(g)` | ✗ `exp(-63.2*g), g` | ✓ `1/(g)` | ✓ `1/(g)` |
| Balmer series, 1/n^2 | `(1/(x0))^2` | ✗ `exp(-2*log(x0))` | ✓ `(1/(x0))^2` | ✓ `(1/(x0))^2` |
| Lineweaver-Burk coordinate, 1/S | `1/(S)` | ✗ `exp(-log(S)), (exp(-0.0517*S) * S)` | ✓ `1/(S), (1/(S))^2` | ✓ `1/(S), (exp(-0.0517*S) * S)` |

