# exact_form on new laws: tables

Written by `report.py`; `README.md` reads them.

## 1,000 rows, the default search, five seeds

246 laws and 3,690 splits.

| Exact formula printed | noise 0 | noise 0.01 | noise 0.1 |
| :-- | --: | --: | --: |
| `exact_form=False` | 8.8% | 3.2% | 0.3% |
| whole equation only | 18.0% | 4.1% | 0.4% |
| rounding only | 9.2% | 5.9% | 4.1% |
| `exact_form` | 18.3% | 10.5% | 6.4% |

| Right terms, whatever their constants | noise 0 | noise 0.01 | noise 0.1 |
| :-- | --: | --: | --: |
| `exact_form=False` | 9.3% | 7.8% | 5.6% |
| whole equation only | 18.9% | 13.8% | 9.5% |
| rounding only | 9.3% | 7.8% | 5.6% |
| `exact_form` | 18.9% | 13.8% | 9.5% |

Exact formulas, points gained by `exact_form` (95% interval over laws): +7.6 (5.2 to 10.4) over the noise levels; noise 0 +9.5 (6.3 to 13.3); noise 0.01 +7.3 (4.6 to 10.4); noise 0.1 +6.1 (3.5 to 9.2).

Splits that gained the exact formula: 285; that lost it: 3 (0.08%).

| Laws whose mean test R² moved by more than 0.005 | up | down | largest fall |
| :-- | --: | --: | --: |
| noise 0 | 39 | 2 | -0.088 (Livermore2-Vars3-23) |
| noise 0.01 | 32 | 4 | -0.343 (Korns-2) |
| noise 0.1 | 33 | 3 | -0.094 (Keijzer-1) |

Fit time: median 1.42 times, at most 5.7; median seconds 0.30 and 0.48.

| Exact formula, `exact_form=False` / `exact_form` | noise 0 | noise 0.01 | noise 0.1 |
| :-- | --: | --: | --: |
| ODEBench (31 laws) | 21.9 / 54.8% | 13.5 / 33.5% | 1.9 / 18.7% |
| classic (68 laws) | 16.5 / 27.1% | 4.7 / 15.0% | 0.3 / 9.4% |
| random formulas (147 laws) | 2.4 / 6.5% | 0.3 / 3.5% | 0.0 / 2.4% |

## 200 rows, the default search, three seeds

246 laws and 2,214 splits.

| Exact formula printed | noise 0 | noise 0.01 | noise 0.1 |
| :-- | --: | --: | --: |
| `exact_form=False` | 8.4% | 2.8% | 0.1% |
| whole equation only | 17.2% | 3.5% | 0.1% |
| rounding only | 8.9% | 4.9% | 2.6% |
| `exact_form` | 18.0% | 7.6% | 4.1% |

| Right terms, whatever their constants | noise 0 | noise 0.01 | noise 0.1 |
| :-- | --: | --: | --: |
| `exact_form=False` | 8.8% | 7.2% | 5.0% |
| whole equation only | 18.3% | 12.6% | 8.0% |
| rounding only | 8.8% | 7.2% | 5.0% |
| `exact_form` | 18.3% | 12.6% | 8.0% |

Exact formulas, points gained by `exact_form` (95% interval over laws): +6.1 (4.2 to 8.4) over the noise levels; noise 0 +9.6 (6.2 to 13.4); noise 0.01 +4.7 (2.8 to 7.0); noise 0.1 +3.9 (2.0 to 6.2).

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
| random formulas (147 laws) | 2.0 / 6.8% | 0.0 / 1.8% | 0.0 / 1.4% |

## 1,000 rows, SRBench's search settings (`max_depth=3`, fitted frequencies), three seeds

246 laws and 2,214 splits.

| Exact formula printed | noise 0 | noise 0.01 | noise 0.1 |
| :-- | --: | --: | --: |
| `exact_form=False` | 10.0% | 5.7% | 0.5% |
| whole equation only | 18.8% | 6.1% | 0.5% |
| rounding only | 10.0% | 7.9% | 6.0% |
| `exact_form` | 18.8% | 11.0% | 6.8% |

| Right terms, whatever their constants | noise 0 | noise 0.01 | noise 0.1 |
| :-- | --: | --: | --: |
| `exact_form=False` | 10.2% | 8.4% | 6.8% |
| whole equation only | 19.4% | 13.7% | 9.2% |
| rounding only | 10.2% | 8.4% | 6.8% |
| `exact_form` | 19.4% | 13.7% | 9.2% |

Exact formulas, points gained by `exact_form` (95% interval over laws): +6.8 (4.7 to 9.1) over the noise levels; noise 0 +8.8 (5.6 to 12.5); noise 0.01 +5.3 (3.0 to 8.0); noise 0.1 +6.2 (3.5 to 9.3).

Splits that gained the exact formula: 151; that lost it: 1 (0.05%).

| Laws whose mean test R² moved by more than 0.005 | up | down | largest fall |
| :-- | --: | --: | --: |
| noise 0 | 20 | 3 | -0.154 (Livermore2-Vars3-23) |
| noise 0.01 | 15 | 3 | -0.152 (Livermore2-Vars3-23) |
| noise 0.1 | 13 | 3 | -0.416 (Livermore2-Vars2-22) |

Fit time: median 1.08 times, at most 1.6; median seconds 1.78 and 1.97.

| Exact formula, `exact_form=False` / `exact_form` | noise 0 | noise 0.01 | noise 0.1 |
| :-- | --: | --: | --: |
| ODEBench (31 laws) | 19.4 / 54.8% | 15.1 / 34.4% | 2.2 / 19.4% |
| classic (68 laws) | 22.1 / 28.4% | 7.8 / 16.2% | 0.5 / 9.8% |
| random formulas (147 laws) | 2.5 / 6.8% | 2.7 / 3.6% | 0.2 / 2.7% |

## PMLB regression tables with more than seven inputs, five splits

| tables | number | mean held-out R² up / down by 0.005 | largest change |
| :-- | --: | --: | --: |
| others | 32 | 2 / 0 | 1.3e-01 |
| Friedman simulations (`fri`) | 46 | 4 / 0 | 3.8e-01 |

Fit time: median 1.00 times, at most 2.02.
