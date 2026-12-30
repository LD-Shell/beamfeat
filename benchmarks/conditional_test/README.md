# The test of a term given the others, on few rows

The default fit tests each term of a whole equation given its other terms (`exact_form`), and so do
`certify_test="conditional"`, `fit_report(X_new, y_new)` and `screen_equation(test="conditional")`. The test, a Freedman-Lane
permutation test with an HC3 statistic, is exact only as rows grow. `run.py` measures how far off it is: the target is twice one
column plus noise, the tested column's true coefficient is zero, and the table gives the share of its p-values at most 0.05 over
4,000 data sets, with a standard error of 0.3 to 0.6 points.

**`fit_report` and `screen_equation` keep the p-value at or above Student's for the same statistic, on one degree of freedom less
than the rows the coefficient rests on.** That brings every design but one to 4 to 6%. Each cell is the permutations alone, which
the fit uses / with that floor:

| rows | noise of constant size | noise growing with the tested column | tested column nonzero on a tenth of the rows | the same, skewed noise | lognormal column, noise growing with it |
| --: | --: | --: | --: | --: | --: |
| 50 | 4.9 / 4.0% | 5.7 / 4.6% | 7.7 / 4.8% | 15.0 / 10.1% | 15.9 / 4.9% |
| 100 | 4.7 / 4.0% | 5.2 / 4.4% | 5.5 / 4.3% | 10.9 / 8.8% | 13.7 / 5.2% |
| 200 | 4.5 / 4.2% | 4.8 / 4.1% | 5.1 / 4.2% | 8.2 / 7.3% | 11.5 / 5.5% |
| 500 | 5.0 / 4.6% | 5.3 / 4.8% | 5.3 / 4.8% | 5.8 / 5.5% | 9.3 / 5.1% |
| 1,000 | 5.1 / 4.5% | 5.1 / 4.5% | 5.3 / 4.8% | 5.0 / 4.8% | 8.3 / 5.2% |

In the third and fourth designs the noise is five times larger on the rows where the tested column is nonzero.

The fit keeps the permutations alone (`in_the_fit.py`). On 984 fits of the laws in [`../exact_form/new_laws/`](../exact_form/new_laws/README.md) the
floor changed no count of exact formulas and lowered test R² by more than 0.005 on 6, and in 900 simulated fits with a lognormal
input that does nothing, a whole equation that read it was printed in 1 without the floor and 0 with it: every one of the
equation's nulls must be rejected at the level of the whole screen, and it must also win by BIC.

## Two designs where it fails

**An outcome that hangs on a rare event** (`rare_outcome.py`, `rare_outcome.csv`). `x` is 0 or 1, `b` is 1 on 1% of rows and
`y = x*(0.01 - b)` plus tiny noise, so the mean of `y` is zero whatever `x` is. Most samples of 100 selection rows hold no row with
`x = b = 1`, and there `y` looks like `0.01*x`. The mean share of false discoveries among the default's rejections, over 400 fits
at a nominal 10%:

| rows | share of rows with the event | default | `exact_form=False` |
| --: | --: | --: | --: |
| 200 | 1% | 30.9 ± 1.2% | 0% |
| 1,000 | 1% | 14.5 ± 1.1% | — |
| 200 | 50% | 3.4 ± 0.6% | — |

**Skewed errors on few rows** (`concentrated_errors.py`, `concentrated_errors.csv`). The tested column is uniform, and the errors are
twenty times larger on the 5% of rows where it is above 0.9. With normal errors `fit_report`'s test at 10% rejected a true null in 9.7%
of 2,000 samples of 200 rows and 8.9% of 500 rows; with lognormal errors, in 19.4% and 16.9%. The report marked the term as resting
on few rows in none: that mark looks at the column, which here varies on every row, and not at the errors.
