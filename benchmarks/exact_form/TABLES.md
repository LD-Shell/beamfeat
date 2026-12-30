# exact_form: tables

Written by `report.py`; `README.md` reads them.

## Exact formulas, SRBench 2021's 130 ground-truth problems, ten seeds

**all 130**

| setting | noise 0 | noise 0.001 | noise 0.01 | noise 0.1 |
| :-- | --: | --: | --: | --: |
| `exact_form=False` | 43.3% | 42.6% | 40.6% | 20.3% |
| whole equation only | 60.5% | 57.2% | 47.8% | 22.4% |
| `exact_form` | 60.5% | 57.8% | 54.8% | 49.9% |

**116 Feynman**

| setting | noise 0 | noise 0.001 | noise 0.01 | noise 0.1 |
| :-- | --: | --: | --: | --: |
| `exact_form=False` | 47.6% | 46.9% | 44.7% | 22.1% |
| whole equation only | 57.5% | 55.7% | 49.9% | 24.2% |
| `exact_form` | 57.5% | 56.5% | 53.9% | 51.0% |

**14 Strogatz**

| setting | noise 0 | noise 0.001 | noise 0.01 | noise 0.1 |
| :-- | --: | --: | --: | --: |
| `exact_form=False` | 7.9% | 7.1% | 7.1% | 5.7% |
| rounding only | 7.9% | 7.1% | 7.1% | 7.1% |
| whole equation only | 85.0% | 69.3% | 30.7% | 7.1% |
| `exact_form` | 85.0% | 69.3% | 62.9% | 40.7% |

Gain of `exact_form` over `exact_form=False`, points, 95% interval over laws: noise 0 +11.2 to +23.7; noise 0.001 +9.6 to +21.3; noise 0.01 +9.0 to +19.9; noise 0.1 +23.2 to +36.1.

Of 5,200 splits, `exact_form` won the exact formula on 991 and lost it on 0; its R² was more than 0.001 higher on 1,272 and lower on 4.

## The same laws with three junk inputs, three seeds

Junk: equations that read a junk input. Found: the law's inputs that the equation reads. Clean: every input of the law and no other.

| noise, setting | junk | found | clean | exact |
| :-- | --: | --: | --: | --: |
| 1%, `exact_form=False` | 22.1% | 98.8% | 74.6% | 32.6% |
| 1%, `exact_form` | 11.5% | 99.1% | 85.9% | 53.6% |
| 1%, rounding only, `input_test="equation"` | 2.1% | 98.3% | 91.5% | 41.8% |
| 1%, `exact_form`, `input_test="equation"` | 0.5% | 99.1% | 95.6% | 53.8% |
| 1%, `exact_form`, `input_test="equation"`, `parsimony_alpha=0.05` | 0.0% | 98.7% | 94.9% | 53.8% |
| 10%, `exact_form=False` | 33.8% | 98.8% | 64.1% | 10.8% |
| 10%, `exact_form` | 20.8% | 98.6% | 75.9% | 45.6% |
| 10%, rounding only, `input_test="equation"` | 2.3% | 97.2% | 89.2% | 33.1% |
| 10%, `exact_form`, `input_test="equation"` | 0.8% | 97.2% | 90.8% | 46.2% |
| 10%, `exact_form`, `input_test="equation"`, `parsimony_alpha=0.05` | 0.0% | 96.9% | 90.5% | 46.4% |
| 100%, `exact_form=False` | 95.4% | 97.7% | 3.1% | 0.0% |
| 100%, `exact_form` | 95.1% | 97.6% | 3.1% | 0.0% |
| 100%, rounding only, `input_test="equation"` | 22.1% | 90.8% | 56.7% | 0.3% |
| 100%, `exact_form`, `input_test="equation"` | 11.8% | 85.3% | 59.7% | 0.3% |
| 100%, `exact_form`, `input_test="equation"`, `parsimony_alpha=0.05` | 4.1% | 84.6% | 64.1% | 3.8% |

## 43 PMLB regression datasets with at most seven inputs

Better / worse: datasets whose mean held-out R² over the splits moves by more than 0.005 from that of `exact_form=False`. Worst: the largest fall.

| junk inputs added, splits, setting | mean R² | better / worse | worst | junk in equation |
| :-- | --: | --: | --: | --: |
| 0 junk, splits 0-19, `exact_form=False` | 0.570 | — | — | — |
| 0 junk, splits 0-19, rounding only | 0.570 | 0 / 0 | -0.001 | — |
| 0 junk, splits 0-19, whole equation only | 0.627 | 14 / 0 | -0.000 | — |
| 0 junk, splits 0-19, `exact_form` | 0.627 | 14 / 0 | -0.001 | — |
| 0 junk, splits 0-19, rounding only, `input_test="equation"` | 0.136 | 5 / 12 | -17.648 | — |
| 0 junk, splits 0-19, `exact_form`, `input_test="equation"` | 0.220 | 21 / 7 | -17.648 | — |
| 0 junk, splits 0-19, `exact_form`, `input_test="equation"`, `parsimony_alpha=0.05` | 0.583 | 19 / 14 | -0.798 | — |
| 0 junk, splits 0-9, `exact_form=False` | 0.586 | — | — | — |
| 0 junk, splits 0-9, rounding only | 0.586 | 0 / 0 | -0.005 | — |
| 0 junk, splits 0-9, whole equation only | 0.643 | 14 / 0 | +0.000 | — |
| 0 junk, splits 0-9, `exact_form` | 0.643 | 14 / 0 | -0.003 | — |
| 0 junk, splits 0-9, rounding only, `input_test="equation"` | -0.264 | 5 / 14 | -35.307 | — |
| 0 junk, splits 0-9, `exact_form`, `input_test="equation"` | -0.179 | 19 / 9 | -35.307 | — |
| 0 junk, splits 0-9, `exact_form`, `input_test="equation"`, `parsimony_alpha=0.05` | 0.605 | 17 / 17 | -0.255 | — |
| 0 junk, splits 10-19, `exact_form=False` | 0.555 | — | — | — |
| 0 junk, splits 10-19, rounding only | 0.555 | 0 / 0 | -0.001 | — |
| 0 junk, splits 10-19, whole equation only | 0.610 | 11 / 1 | -0.068 | — |
| 0 junk, splits 10-19, `exact_form` | 0.610 | 11 / 1 | -0.068 | — |
| 0 junk, splits 10-19, rounding only, `input_test="equation"` | 0.535 | 6 / 12 | -0.839 | — |
| 0 junk, splits 10-19, `exact_form`, `input_test="equation"` | 0.620 | 17 / 8 | -0.115 | — |
| 0 junk, splits 10-19, `exact_form`, `input_test="equation"`, `parsimony_alpha=0.05` | 0.560 | 17 / 17 | -1.452 | — |
| 3 junk, splits 0-19, `exact_form=False` | 0.570 | — | — | 81.2% |
| 3 junk, splits 0-19, rounding only | 0.570 | 0 / 0 | -0.001 | 81.2% |
| 3 junk, splits 0-19, whole equation only | 0.627 | 14 / 0 | +0.000 | 65.1% |
| 3 junk, splits 0-19, `exact_form` | 0.627 | 14 / 0 | -0.001 | 65.1% |
| 3 junk, splits 0-19, rounding only, `input_test="equation"` | 0.456 | 8 / 22 | -4.090 | 22.9% |
| 3 junk, splits 0-19, `exact_form`, `input_test="equation"` | 0.513 | 18 / 18 | -4.090 | 17.0% |
| 3 junk, splits 0-19, `exact_form`, `input_test="equation"`, `parsimony_alpha=0.05` | 0.595 | 19 / 18 | -0.190 | 6.3% |

## False discoveries, 600 replicates of each design

FDR of the certified set, at `target_fdr=0.1`; the share of fits with a false whole-equation term; of equations that read the unrelated column; and of fits that used the whole equation.

| design, setting | FDR | a false whole-equation term | junk in equation | whole equation used |
| :-- | --: | --: | --: | --: |
| curved, `exact_form=False` | 0.8% | 0.0% | 11.2% | 0.0% |
| curved, whole equation only | 0.6% | 0.0% | 4.7% | 71.2% |
| curved, `exact_form`, `input_test="equation"` | 0.6% | 0.0% | 0.5% | 71.7% |
| linear, `exact_form=False` | 1.3% | 0.0% | 75.8% | 0.0% |
| linear, whole equation only | 1.1% | 0.0% | 74.2% | 4.0% |
| linear, `exact_form`, `input_test="equation"` | 1.1% | 0.0% | 4.2% | 8.8% |
| none, `exact_form=False` | 2.8% | 0.0% | 2.2% | 0.0% |
| none, whole equation only | 2.3% | 0.5% | 2.0% | 0.2% |
| none, `exact_form`, `input_test="equation"` | 2.3% | 0.5% | 1.8% | 0.2% |
| skewed, `exact_form=False` | 1.0% | 0.0% | 82.2% | 0.0% |
| skewed, whole equation only | 0.8% | 0.0% | 80.0% | 4.7% |
| skewed, `exact_form`, `input_test="equation"` | 0.8% | 0.0% | 4.8% | 15.2% |
