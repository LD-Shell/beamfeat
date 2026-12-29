# fit_report on new rows

**The 95% intervals of `fit_report(X_new, y_new)` covered the true coefficient 94 to 98% of the time.** The rows are 500 to fit a default `BeamFeatRegressor`, then 10 new samples of 50, 200 and
1,000 rows for each of 60 fits per design. A coefficient's true value is that of the equation's least-squares fit to the noiseless
signal.

| signal and noise | terms | interval covers, 50 new rows | 200 | 1,000 | needed term rejected, 50 | 200 | 1,000 |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| a product, constant noise | 8.8 | 97.0% | 95.5% | 94.5% | 5% | 10% | 26% |
| a product, noise growing with it | 16.2 | 98.2% | 95.8% | 95.7% | 0% | 2% | 5% |
| a product, skewed noise | 9.7 | 97.5% | 94.9% | 94.9% | 3% | 10% | 20% |
| three terms that cancel | 2.5 | 94.1% | 94.1% | 94.0% | 88% | 97% | 100% |
| a law the search cannot write | 19.4 | 98.3% | 96.4% | 95.4% | 23% | 47% | 67% |

A default equation often holds near-copies of one term. Each can then be spared given the others, which is why few of the products'
terms are rejected however good the equation is. In the design that cancels, every term is needed, and nearly all are rejected.

A term is truly unneeded, its coefficient 0 given the others, only when the others hold the whole signal. That happened in 9 of the
300 fits, too few to measure a false discovery rate; on them the average share of false rejections was at most 5% at a nominal 10%.
[`../conditional_test/`](../conditional_test/README.md) measures the level of the same test directly.

```bash
python run.py --fits 60 --workers 5
```
