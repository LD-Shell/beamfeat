# exact_form: tables

Written by `report.py`; `README.md` reads them.

## Exact formulas, SRBench 2021's 130 ground-truth problems, ten seeds

**all 130**

| setting | noise 0 | noise 0.001 | noise 0.01 | noise 0.1 |
| :-- | --: | --: | --: | --: |
| `exact_form=False` | 43.3% | 42.6% | 40.6% | 20.3% |
| whole equation only | 60.5% | 57.2% | 48.0% | 22.5% |
| `exact_form` | 60.5% | 57.8% | 55.0% | 50.4% |

**116 Feynman**

| setting | noise 0 | noise 0.001 | noise 0.01 | noise 0.1 |
| :-- | --: | --: | --: | --: |
| `exact_form=False` | 47.6% | 46.9% | 44.7% | 22.1% |
| whole equation only | 57.5% | 55.7% | 49.9% | 24.4% |
| `exact_form` | 57.5% | 56.5% | 53.9% | 51.4% |

**14 Strogatz**

| setting | noise 0 | noise 0.001 | noise 0.01 | noise 0.1 |
| :-- | --: | --: | --: | --: |
| `exact_form=False` | 7.9% | 7.1% | 7.1% | 5.7% |
| rounding only | 7.9% | 7.1% | 7.1% | 7.1% |
| whole equation only | 85.7% | 69.3% | 32.1% | 7.1% |
| `exact_form` | 85.7% | 69.3% | 64.3% | 42.1% |

Gain of `exact_form` over `exact_form=False`, points, 95% interval over laws: noise 0 +11.2 to +23.8; noise 0.001 +9.6 to +21.4; noise 0.01 +9.1 to +20.2; noise 0.1 +23.6 to +36.6.

Of 5,200 splits, `exact_form` won the exact formula on 1,000 and lost it on 0; its R² was more than 0.001 higher on 1,270 and lower on 5.

## The same laws with three junk inputs, three seeds

Junk: equations that read a junk input. Found: the law's inputs that the equation reads. Clean: every input of the law and no other.

| noise, setting | junk | found | clean | exact |
| :-- | --: | --: | --: | --: |
| 1%, `exact_form=False` | 22.1% | 98.8% | 74.6% | 32.6% |
| 1%, `exact_form` | 19.5% | 99.4% | 78.7% | 44.6% |
| 1%, rounding only, `input_test="equation"` | 2.1% | 98.3% | 91.5% | 41.8% |
| 1%, `exact_form`, `input_test="equation"` | 0.8% | 98.6% | 93.8% | 45.1% |
| 1%, `exact_form`, `input_test="equation"`, `parsimony_alpha=0.05` | 0.3% | 97.9% | 92.8% | 45.1% |
| 10%, `exact_form=False` | 33.8% | 98.8% | 64.1% | 10.8% |
| 10%, `exact_form` | 27.2% | 98.8% | 70.5% | 40.8% |
| 10%, rounding only, `input_test="equation"` | 2.3% | 97.2% | 89.2% | 33.1% |
| 10%, `exact_form`, `input_test="equation"` | 0.8% | 96.9% | 90.0% | 41.3% |
| 10%, `exact_form`, `input_test="equation"`, `parsimony_alpha=0.05` | 0.0% | 96.2% | 89.0% | 41.5% |
| 100%, `exact_form=False` | 95.4% | 97.7% | 3.1% | 0.0% |
| 100%, `exact_form` | 95.4% | 97.7% | 3.1% | 0.0% |
| 100%, rounding only, `input_test="equation"` | 22.1% | 90.8% | 56.7% | 0.3% |
| 100%, `exact_form`, `input_test="equation"` | 13.6% | 87.6% | 60.8% | 0.3% |
| 100%, `exact_form`, `input_test="equation"`, `parsimony_alpha=0.05` | 5.4% | 86.1% | 65.1% | 3.6% |

## 43 PMLB regression datasets with at most seven inputs

Better / worse: datasets whose mean held-out R² over the splits moves by more than 0.005 from that of `exact_form=False`. Worst: the largest fall.

| junk inputs added, splits, setting | mean R² | better / worse | worst | junk in equation |
| :-- | --: | --: | --: | --: |
| 0 junk, splits 0-19, `exact_form=False` | 0.566 | — | — | — |
| 0 junk, splits 0-19, rounding only | 0.565 | 0 / 0 | -0.001 | — |
| 0 junk, splits 0-19, whole equation only | 0.592 | 8 / 0 | -0.001 | — |
| 0 junk, splits 0-19, `exact_form` | 0.592 | 8 / 0 | -0.001 | — |
| 0 junk, splits 0-19, rounding only, `input_test="equation"` | 0.539 | 5 / 13 | -0.888 | — |
| 0 junk, splits 0-19, `exact_form`, `input_test="equation"` | 0.572 | 12 / 13 | -0.888 | — |
| 0 junk, splits 0-19, `exact_form`, `input_test="equation"`, `parsimony_alpha=0.05` | 0.521 | 12 / 19 | -0.887 | — |
| 0 junk, splits 0-9, `exact_form=False` | 0.585 | — | — | — |
| 0 junk, splits 0-9, rounding only | 0.585 | 0 / 0 | -0.005 | — |
| 0 junk, splits 0-9, whole equation only | 0.617 | 8 / 0 | +0.000 | — |
| 0 junk, splits 0-9, `exact_form` | 0.617 | 8 / 0 | -0.003 | — |
| 0 junk, splits 0-9, rounding only, `input_test="equation"` | 0.552 | 6 / 15 | -0.937 | — |
| 0 junk, splits 0-9, `exact_form`, `input_test="equation"` | 0.588 | 13 / 14 | -0.937 | — |
| 0 junk, splits 0-9, `exact_form`, `input_test="equation"`, `parsimony_alpha=0.05` | 0.545 | 12 / 23 | -0.934 | — |
| 0 junk, splits 10-19, `exact_form=False` | 0.546 | — | — | — |
| 0 junk, splits 10-19, rounding only | 0.546 | 0 / 0 | -0.001 | — |
| 0 junk, splits 10-19, whole equation only | 0.567 | 5 / 1 | -0.006 | — |
| 0 junk, splits 10-19, `exact_form` | 0.567 | 5 / 1 | -0.006 | — |
| 0 junk, splits 10-19, rounding only, `input_test="equation"` | 0.525 | 5 / 13 | -0.839 | — |
| 0 junk, splits 10-19, `exact_form`, `input_test="equation"` | 0.556 | 10 / 14 | -0.839 | — |
| 0 junk, splits 10-19, `exact_form`, `input_test="equation"`, `parsimony_alpha=0.05` | 0.497 | 10 / 23 | -1.452 | — |
| 3 junk, splits 0-19, `exact_form=False` | 0.569 | — | — | 80.9% |
| 3 junk, splits 0-19, rounding only | 0.569 | 0 / 0 | -0.001 | 80.9% |
| 3 junk, splits 0-19, whole equation only | 0.591 | 4 / 2 | -0.013 | 76.0% |
| 3 junk, splits 0-19, `exact_form` | 0.591 | 4 / 2 | -0.013 | 76.0% |
| 3 junk, splits 0-19, rounding only, `input_test="equation"` | 0.456 | 8 / 22 | -4.090 | 23.0% |
| 3 junk, splits 0-19, `exact_form`, `input_test="equation"` | 0.478 | 10 / 22 | -4.090 | 22.4% |
| 3 junk, splits 0-19, `exact_form`, `input_test="equation"`, `parsimony_alpha=0.05` | 0.553 | 12 / 26 | -0.190 | 7.7% |

## False discoveries, 600 replicates of each design

FDR of the certified set, at `target_fdr=0.1`; the share of fits with a false whole-equation term; of equations that read the unrelated column; and of fits that used the whole equation.

| design, setting | FDR | a false whole-equation term | junk in equation | whole equation used |
| :-- | --: | --: | --: | --: |
| curved, `exact_form=False` | 0.8% | 0.0% | 11.2% | 0.0% |
| curved, whole equation only | 0.6% | 0.0% | 4.2% | 85.7% |
| curved, `exact_form`, `input_test="equation"` | 0.6% | 0.0% | 0.5% | 85.7% |
| linear, `exact_form=False` | 1.3% | 0.0% | 75.8% | 0.0% |
| linear, whole equation only | 1.1% | 0.0% | 73.5% | 6.0% |
| linear, `exact_form`, `input_test="equation"` | 1.1% | 0.0% | 4.2% | 11.8% |
| none, `exact_form=False` | 2.8% | 0.0% | 2.2% | 0.0% |
| none, whole equation only | 2.3% | 0.3% | 2.0% | 0.2% |
| none, `exact_form`, `input_test="equation"` | 2.3% | 0.3% | 1.8% | 0.2% |
| skewed, `exact_form=False` | 1.0% | 0.0% | 82.2% | 0.0% |
| skewed, whole equation only | 0.8% | 0.0% | 80.8% | 4.7% |
| skewed, `exact_form`, `input_test="equation"` | 0.8% | 0.0% | 4.7% | 11.0% |
