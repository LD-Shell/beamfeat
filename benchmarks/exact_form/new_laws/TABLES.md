# exact_form on new laws: tables

Written by `report.py`; `README.md` reads them.

## 1,000 rows, the default search, five seeds

243 laws and 3,639 splits. In 51 more splits, of 5 laws, the law itself is not finite on the training rows.

| Exact formula printed | noise 0 | noise 0.01 | noise 0.1 |
| :-- | --: | --: | --: |
| `exact_form=False` | 8.9% | 3.2% | 0.3% |
| whole equation only | 18.2% | 4.2% | 0.4% |
| rounding only | 9.3% | 5.9% | 4.1% |
| `exact_form` | 18.5% | 10.6% | 6.5% |

| Right terms, whatever their constants | noise 0 | noise 0.01 | noise 0.1 |
| :-- | --: | --: | --: |
| `exact_form=False` | 9.5% | 7.9% | 5.7% |
| whole equation only | 19.1% | 14.0% | 9.6% |
| rounding only | 9.5% | 7.9% | 5.7% |
| `exact_form` | 19.1% | 14.0% | 9.6% |

Exact formulas, points gained by `exact_form` (95% interval over laws): +7.7 (5.3 to 10.5) over the noise levels; noise 0 +9.6 (6.3 to 13.4); noise 0.01 +7.4 (4.6 to 10.6); noise 0.1 +6.2 (3.5 to 9.2).

Splits that gained the exact formula: 285; that lost it: 3 (0.08%).

| Laws whose mean test R² moved by more than 0.005 | up | down | largest fall |
| :-- | --: | --: | --: |
| noise 0 | 39 | 2 | -0.088 (Livermore2-Vars3-23) |
| noise 0.01 | 32 | 4 | -0.343 (Korns-2) |
| noise 0.1 | 33 | 3 | -0.094 (Keijzer-1) |

Fit time: median 1.43 times, at most 5.7; median seconds 0.30 and 0.49.

| Exact formula, `exact_form=False` / `exact_form` | noise 0 | noise 0.01 | noise 0.1 |
| :-- | --: | --: | --: |
| ODEBench (31 laws) | 21.9 / 54.8% | 13.5 / 33.5% | 1.9 / 18.7% |
| classic (68 laws) | 16.5 / 27.1% | 4.7 / 15.0% | 0.3 / 9.4% |
| random formulas (144 laws) | 2.5 / 6.7% | 0.3 / 3.6% | 0.0 / 2.5% |

## 200 rows, the default search, three seeds

243 laws and 2,184 splits. In 30 more splits, of 4 laws, the law itself is not finite on the training rows.

| Exact formula printed | noise 0 | noise 0.01 | noise 0.1 |
| :-- | --: | --: | --: |
| `exact_form=False` | 8.5% | 2.9% | 0.1% |
| whole equation only | 17.4% | 3.6% | 0.1% |
| rounding only | 9.1% | 4.9% | 2.6% |
| `exact_form` | 18.3% | 7.7% | 4.1% |

| Right terms, whatever their constants | noise 0 | noise 0.01 | noise 0.1 |
| :-- | --: | --: | --: |
| `exact_form=False` | 8.9% | 7.3% | 5.1% |
| whole equation only | 18.5% | 12.8% | 8.1% |
| rounding only | 8.9% | 7.3% | 5.1% |
| `exact_form` | 18.5% | 12.8% | 8.1% |

Exact formulas, points gained by `exact_form` (95% interval over laws): +6.2 (4.2 to 8.4) over the noise levels; noise 0 +9.7 (6.2 to 13.6); noise 0.01 +4.8 (2.9 to 7.1); noise 0.1 +4.0 (2.1 to 6.3).

Splits that gained the exact formula: 135; that lost it: 0 (0.00%).

| Laws whose mean test R² moved by more than 0.005 | up | down | largest fall |
| :-- | --: | --: | --: |
| noise 0 | 35 | 4 | -0.083 (Keijzer-1) |
| noise 0.01 | 31 | 2 | -3.692 (Livermore2-Vars2-13) |
| noise 0.1 | 23 | 5 | -0.146 (Keijzer-1) |

Fit time: median 1.38 times, at most 5.2; median seconds 0.18 and 0.28.

| Exact formula, `exact_form=False` / `exact_form` | noise 0 | noise 0.01 | noise 0.1 |
| :-- | --: | --: | --: |
| ODEBench (31 laws) | 20.4 / 54.8% | 11.8 / 25.8% | 1.1 / 11.8% |
| classic (68 laws) | 16.7 / 25.5% | 4.9 / 11.8% | 0.0 / 6.4% |
| random formulas (144 laws) | 2.1 / 7.0% | 0.0 / 1.9% | 0.0 / 1.4% |

## 1,000 rows, SRBench's search settings (`max_depth=3`, fitted frequencies), three seeds

243 laws and 2,181 splits. In 33 more splits, of 5 laws, the law itself is not finite on the training rows.

| Exact formula printed | noise 0 | noise 0.01 | noise 0.1 |
| :-- | --: | --: | --: |
| `exact_form=False` | 10.2% | 5.8% | 0.6% |
| whole equation only | 19.1% | 6.2% | 0.6% |
| rounding only | 10.2% | 8.0% | 6.1% |
| `exact_form` | 19.1% | 11.1% | 6.9% |

| Right terms, whatever their constants | noise 0 | noise 0.01 | noise 0.1 |
| :-- | --: | --: | --: |
| `exact_form=False` | 10.3% | 8.5% | 6.9% |
| whole equation only | 19.7% | 13.9% | 9.4% |
| rounding only | 10.3% | 8.5% | 6.9% |
| `exact_form` | 19.7% | 13.9% | 9.4% |

Exact formulas, points gained by `exact_form` (95% interval over laws): +6.9 (4.8 to 9.2) over the noise levels; noise 0 +8.9 (5.5 to 12.8); noise 0.01 +5.3 (3.0 to 8.1); noise 0.1 +6.3 (3.6 to 9.5).

Splits that gained the exact formula: 151; that lost it: 1 (0.05%).

| Laws whose mean test R² moved by more than 0.005 | up | down | largest fall |
| :-- | --: | --: | --: |
| noise 0 | 20 | 3 | -0.154 (Livermore2-Vars3-23) |
| noise 0.01 | 15 | 3 | -0.152 (Livermore2-Vars3-23) |
| noise 0.1 | 13 | 3 | -0.416 (Livermore2-Vars2-22) |

Fit time: median 1.08 times, at most 1.6; median seconds 1.79 and 1.98.

| Exact formula, `exact_form=False` / `exact_form` | noise 0 | noise 0.01 | noise 0.1 |
| :-- | --: | --: | --: |
| ODEBench (31 laws) | 19.4 / 54.8% | 15.1 / 34.4% | 2.2 / 19.4% |
| classic (68 laws) | 22.1 / 28.4% | 7.8 / 16.2% | 0.5 / 9.8% |
| random formulas (144 laws) | 2.6 / 7.0% | 2.8 / 3.7% | 0.2 / 2.8% |

## PMLB regression tables with more than seven inputs, five splits

| tables | number | mean held-out R² up / down by 0.005 | largest change |
| :-- | --: | --: | --: |
| others | 32 | 2 / 0 | 1.3e-01 |
| Friedman simulations (`fri`) | 46 | 4 / 0 | 3.8e-01 |

Fit time: median 1.00 times, at most 2.02.
