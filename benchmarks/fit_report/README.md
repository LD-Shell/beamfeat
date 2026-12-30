# fit_report on new rows

**The 95% intervals of `fit_report(X_new, y_new)` covered the true coefficient 94 to 99% of the time in fitted equations, and its
tests held their level except for a term that few rows determine, under skewed noise.** `fit_report` marks such terms.

## A term that does nothing

One term fixed beforehand, tested on 2,000 samples of new rows that it does not explain: the share of tested nulls rejected at `q = 0.1`,
the share of 95% intervals that cover 0, and the mean number of rows the coefficient rests on.

| column | rejected, 50 new rows | 200 | 1,000 | interval covers, 50 | 200 | 1,000 | rows it rests on, 50 | 200 | 1,000 |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| uniform, normal noise | 8.5% | 10.0% | 10.3% | 96.2% | 94.9% | 94.9% | 27 | 111 | 555 |
| lognormal, noise growing with it | 9.4% | 10.6% | 10.8% | 95.5% | 93.8% | 94.7% | 6 | 12 | 32 |
| 1 on a tenth of the rows, normal noise | 7.3% | 8.8% | 11.2% | 97.2% | 95.2% | 94.5% | 6 | 25 | 124 |
| the same, skewed noise that is larger there | 14.7% | 10.7% | 9.8% | 89.9% | 92.3% | 94.0% | 6 | 25 | 124 |

Below 50 such rows the report calls a rejection `rejected (few rows)` and says that it does not confirm the term. The last design is
why: at 50 new rows 15% of its nulls are rejected and 90% of its intervals cover. In about 3% of the samples of 50 rows the column of
the last two designs was 1 on too few rows to test. Their intervals are unbounded and count as covering. The test and the interval already allow for the few
rows, by Student's t; [`../conditional_test/`](../conditional_test/README.md) compares that with the permutations alone.

## Whole equations

The rows are 500 to fit a default `BeamFeatRegressor`, then 10 new samples of 50, 200 and 1,000 rows for each of 60 fits per design.
A coefficient's true value is that of the equation's least-squares fit to the noiseless signal on 200,000 rows, an estimate: a slope
that is zero in the population but not on those rows counts as needed. That is 8,990 samples: one equation of 43 terms cannot be
tested on 50 rows.

| signal and noise | terms | interval covers, 50 new rows | 200 | 1,000 | needed term rejected, 50 | 200 | 1,000 |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| a product, constant noise | 8.8 | 97.9% | 96.1% | 94.6% | 4% | 10% | 25% |
| a product, noise growing with it | 16.2 | 98.6% | 96.2% | 95.8% | 0% | 1% | 4% |
| a product, skewed noise | 9.7 | 98.2% | 95.2% | 95.0% | 2% | 9% | 20% |
| three terms that cancel | 2.6 | 95.3% | 94.6% | 94.7% | 84% | 97% | 99% |
| a law the search cannot write | 14.5 | 97.8% | 96.7% | 94.6% | 23% | 57% | 76% |

A default equation often holds near-copies of one term. Each can then be spared given the others, which is why few of the products'
terms are rejected however good the equation is. In the design that cancels, every term is needed, and nearly all are rejected.

```bash
python run.py --fits 60 --workers 5      # about five minutes; level.csv and results.csv.gz
```

The records are of 0.11.0 at commit ad90d49.
