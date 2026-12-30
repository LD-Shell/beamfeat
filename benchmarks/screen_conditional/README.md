# The two tests of `screen_equation`

`screen_equation(test="marginal")`, the default, tests each term against the target alone;
`test="conditional"` tests it given the equation's other terms. `run.py` screens five equations whose
answer is known, 300 data sets at each of 50, 100, 200 and 500 rows, with uniform inputs, noise at half
the signal's standard deviation, the Benjamini-Yekutieli correction and `q = 0.1`. It takes about a
minute on six cores and writes `results/screen.csv`.

Share of runs in which the screen kept exactly the law's terms, lowest to highest over the four numbers
of rows:

| equation screened | law | marginal | conditional |
| :-- | :-- | --: | --: |
| `3*x0 - x0**2 - 2*x0*x1` | the same | 3 to 6% | 99.3 to 100% |
| `3*x0 - x0**2 - 2*x0*x1 + 0.3*x2` | without `x2` | 1 to 4% | 95 to 96% |
| `x0 + x1**2 + x2` | without `x2` | 76 to 95% | 94 to 95% |
| `x0 + x1 + 0.1*x0**3` | without `x0**3` | 0% | 94 to 96% |

The last row is not an error of the marginal test: `x0**3` is associated with the target, through `x0`,
so its marginal null is false. The conditional null, that it adds nothing linear given `x0` and `x1`, is
true.

On pure noise of unit variance, with the terms of the first equation, some term's null was rejected in 4.3 to
6.0% of runs with the marginal test and 3.0 to 5.0% with the conditional one, against the nominal 10%. The
marginal test's p-values are exact when rows are independent. The conditional test's become exact as rows
grow, for a correctly specified equation with errors of finite fourth moment and no row of dominant leverage.
