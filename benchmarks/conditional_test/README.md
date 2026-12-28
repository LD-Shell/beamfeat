# The test of a term given the others, on few rows

The default fit tests each term of a whole equation given its other terms (`exact_form`), and so does
`certify_test="conditional"`. The test, a Freedman-Lane permutation test with an HC3 statistic, is exact only as rows grow.
`run.py` measures how far off it is: the target is twice one column plus noise, the tested column's true coefficient is zero, and the
table gives the share of its p-values at most 0.05 over 4,000 data sets, with a standard error of 0.3 to 0.6 points.

| selection rows | noise of constant size | noise growing with the tested column | tested column nonzero on a tenth of the rows | the same, skewed noise |
| --: | --: | --: | --: | --: |
| 50 | 4.9% | 5.7% | 7.7% | 15.1% |
| 100 | 4.7% | 5.2% | 5.5% | 10.9% |
| 200 | 4.5% | 4.8% | 5.1% | 8.3% |
| 500 | 5.0% | 5.4% | 5.3% | 5.8% |
| 1,000 | 5.1% | 5.1% | 5.4% | 5.0% |

In the last two columns the noise is five times larger on the rows where the tested column is nonzero.
