# The conditional re-test, studentised with HC3

`certify_test="conditional"` re-tests each term of the printed equation
given the others, with a Freedman–Lane permutation test. Up to 0.8.3 its
statistic was the partial correlation of the target and the term. When the
variance of the errors depends on a term, the residuals it permutes are not
exchangeable, and that statistic's p-values come out too small: with three
null terms and errors whose scale grows with one of them, 0.8.3 rejected at
least one null in 16.0% of data sets at q = 0.1 with Benjamini–Hochberg.
0.8.4 divides each term's coefficient by its HC3 standard error (MacKinnon
& White, 1985). Studentising is what keeps a permutation test of this kind
valid as the rows grow when the errors are heteroscedastic (DiCiccio &
Romano, 2017).

0.8.4, named here and below, was not released: its changes ship in 0.9.0.

## What was measured

`study.py` runs the re-test's selector, `_ConditionalPermutationSelector`,
on fixed terms: 138 cells of 2,000 data sets each. None has an outcome or an
error that a few rows dominate, where this statistic can still reject too
often ([`../conditional_test/`](../conditional_test/README.md)). The cells and seeds are
those of an earlier study of the step-up corrections, run on 0.8.2, whose
records are not in this repository; 0.8.3 reproduces all 138 of its cells
exactly. A cell has m = 2 to 12 equicorrelated Gaussian terms (correlation
0, 0.6 or 0.9) on 45 or 150 rows, the rows the re-test gets at n = 300 and
1,000 in the release comparison, s of them true with coefficient 3/sqrt(n).
In 126 cells the errors are Gaussian with constant variance. In 12 (m = 3
and 6, correlation 0.6) they are Student-t with 3 degrees of freedom,
scaled by 0.5 + |x0|, so that their variance depends on the first term,
which is null when no term is true. Each data set is tested once with 2,000
permutation draws, and Benjamini–Yekutieli (the default) and
Benjamini–Hochberg are applied to the same p-values at q = 0.1. A third run
swaps HC3's weights for HC2's, to separate the cost of studentising from
that of HC3's correction for leverage.

Beside the cells:

- `real_fallback.py` refits the release comparison's 11 real regression
  datasets, 5 splits each, at its two re-test settings, and records how
  many terms the re-test certified. When the re-test rejects no null,
  beamfeat returns the screened set.
- The designs of `benchmarks/parsimony_holdout/` were rerun on 0.8.4 with
  `benchmarks/rerun_0.8.3/parsimony_alpha_archived.py`
  (`results/parsimony_alpha_0.8.4/`), against 0.8.3's records in
  `benchmarks/rerun_0.8.3/results/0.8.3/parsimony_alpha/`.
- `timing.py` times the selector alone.
- The release comparison ran both releases at the two re-test settings
  (`../release_comparison/REPORT.md`).

Three conditions for adopting the statistic were set before the runs: a
rate of about 0.10 with Benjamini–Hochberg in the heteroscedastic cells,
power that holds under Gaussian errors, and no real dataset worse by more
than 0.005.

## Results

From `report.py --markdown` on the three runs; 0.8.4.dev0 has 0.8.4's
selector. "Any rejection" is the share of data sets in which at least one
null was rejected, which in a cell with no true term is also its FDR, and
power is the share of true terms selected.

| measure | 0.8.3 | 0.8.4.dev0 | 0.8.4.dev0 (HC2 weights) |
| :-- | --: | --: | --: |
| heteroscedastic errors, no true term: any rejection with BH, worst of 4 cells | 0.160 | 0.104 | 0.106 |
| &nbsp;&nbsp;the same with BY | 0.102 | 0.061 | 0.062 |
| &nbsp;&nbsp;the first term alone rejected at 0.1, worst of 4 | 0.200 | 0.118 | 0.119 |
| &nbsp;&nbsp;cells whose BH FDR exceeds 0.1 by more than 2 SE, of 12 | 4 | 0 | 0 |
| &nbsp;&nbsp;power with BH, mean of 8 cells | 0.573 | 0.509 | 0.514 |
| Gaussian errors: largest FDR with BH, of 126 cells | 0.110 | 0.108 | 0.110 |
| &nbsp;&nbsp;power with BH, mean of 90 cells | 0.426 | 0.409 | 0.410 |
| &nbsp;&nbsp;on 45 rows, 45 cells | 0.398 | 0.372 | 0.374 |
| &nbsp;&nbsp;on 150 rows, 45 cells | 0.455 | 0.446 | 0.446 |
| &nbsp;&nbsp;power with BY, mean of 90 cells | 0.319 | 0.298 | 0.299 |
| &nbsp;&nbsp;largest loss of BH power in a cell, against 0.8.3 | — | -0.066 | -0.057 |

The 12 cells with heteroscedastic errors, each entry 0.8.3 / HC3 / HC2:

| terms | true | rows | BH FDR | BY FDR | BH power |
| --: | --: | --: | :-- | :-- | :-- |
| 3 | 0 | 45 | 0.145 / 0.104 / 0.106 | 0.080 / 0.057 / 0.058 | — / — / — |
| 3 | 0 | 150 | 0.160 / 0.100 / 0.102 | 0.102 / 0.061 / 0.062 | — / — / — |
| 3 | 1 | 45 | 0.066 / 0.060 / 0.064 | 0.042 / 0.032 / 0.034 | 0.599 / 0.498 / 0.508 |
| 3 | 1 | 150 | 0.063 / 0.059 / 0.059 | 0.034 / 0.029 / 0.029 | 0.582 / 0.444 / 0.450 |
| 3 | 2 | 45 | 0.031 / 0.026 / 0.028 | 0.017 / 0.014 / 0.015 | 0.660 / 0.632 / 0.641 |
| 3 | 2 | 150 | 0.036 / 0.035 / 0.035 | 0.017 / 0.018 / 0.018 | 0.661 / 0.603 / 0.606 |
| 6 | 0 | 45 | 0.121 / 0.086 / 0.090 | 0.054 / 0.036 / 0.039 | — / — / — |
| 6 | 0 | 150 | 0.136 / 0.096 / 0.101 | 0.061 / 0.040 / 0.040 | — / — / — |
| 6 | 1 | 45 | 0.077 / 0.064 / 0.065 | 0.030 / 0.023 / 0.022 | 0.424 / 0.345 / 0.351 |
| 6 | 1 | 150 | 0.086 / 0.079 / 0.080 | 0.032 / 0.029 / 0.028 | 0.456 / 0.332 / 0.333 |
| 6 | 5 | 45 | 0.019 / 0.015 / 0.017 | 0.008 / 0.005 / 0.006 | 0.596 / 0.600 / 0.607 |
| 6 | 5 | 150 | 0.016 / 0.015 / 0.016 | 0.006 / 0.007 / 0.007 | 0.603 / 0.615 / 0.618 |

**The level.** Under the global null, the rate of any rejection with
Benjamini–Hochberg fell from 14.5% and 16.0% on 45 and 150 rows to 10.4%
and 10.0% with three terms, and from 12.1% and 13.6% to 8.6% and 9.6% with
six. Four of 0.8.3's 12 heteroscedastic cells exceeded 0.1 by more than two
standard errors, and none of 0.8.4's. With Gaussian errors both statistics
held the level: no cell exceeded 0.1 by more than two standard errors under
either, with either correction.

**Power.** Studentising costs power under Gaussian errors. It fell by more
than 0.01 in 53 of the 90 cells with a true term and rose by more than 0.01
in none. The loss is largest on 45 rows with one true term among many: 0.066
with eight uncorrelated terms (0.557 to 0.491), 0.064 with six. HC2 lost
nearly as much, so the cost comes from studentising, not from HC3's
correction. In the heteroscedastic cells with a true term, mean power with
Benjamini–Hochberg fell from 0.573 to 0.509.

**Real data.** The release comparison's 11 real regression datasets, 5
splits each, against 0.8.3 at the same setting. Better or worse means a
change of more than 0.005 in mean held-out R²; riboflavin's splits have too
few rows for the re-test under either release, which leaves 50 fits that
run it.

| re-test | better / same / worse | worst change | fits returning the screened set, of 50 |
| :-- | --: | :-- | --: |
| the whole screened set (`parsimony=None`) | 4 / 7 / 0 | none | 39 → 43 |
| after the forward step, with `parsimony_alpha=0.05` | 3 / 6 / 2 | California housing −0.017 | 1 → 5 |

With `parsimony_alpha`, 0.8.4 certified 6.0 terms on California housing
against 7.2, and 5.8 on superconduct against 6.8, which lost 0.006. The
extra returns of the screened set raised diabetes, tips and eyedata by 0.013
to 0.044. Real data have no truth to tell which certification is right.
`real_fallback.py`'s 220 fits printed the release comparison's equations and
scores.

**The designs.** Rerun on 0.8.4, the designs of
`benchmarks/parsimony_holdout/` gave 0.8.3's results in every cell and
setting but one. In `proxy_snr1_n300_k20` with the re-test, 0.8.3 returned
the screened set for 1 of 50 seeds and 0.8.4 for none: 1.0 terms printed
on average against 2.0, and a conditional FDR of 0.220 against 0.218
(standard error 0.059).

**Speed.** On an idle machine, in two passes of `timing.py` (the median of
five runs at each of six sizes, from 3 terms on 45 rows to 24 terms on
1,000), 0.8.4's selector took 1.02 to 1.15 times as long as 0.8.3's: 4 ms
against 4 ms at the smallest size, and 1.06 s against 1.04 s at the
largest. A whole fit with the re-test took 1.01 times as long in the
release comparison's seventh timing pass. The `seconds` in the cells'
records are not timings, since those runs shared the machine with other
jobs.

## Decision

Two of the three conditions were missed: power fell under Gaussian errors,
and with `parsimony_alpha` two real datasets lost more than 0.005. 0.8.4
adopts the statistic all the same. The re-test is optional, and what it is
for is a certification of the printed equation; under heteroscedastic
errors 0.8.3's certification exceeded its level, and 0.8.4's holds it. The
default fit does not run the re-test and is unchanged.

## Rerun

From this folder, with the release comparison's environments
(`../release_comparison/PROVENANCE.md`):

```bash
../release_comparison/venvs/0.8.3/bin/python -I -B study.py --out results/cells_0.8.3.json --workers 6
../release_comparison/venvs/0.8.4/bin/python -I -B study.py --out results/cells_0.8.4.dev0.json --workers 6
../release_comparison/venvs/0.8.4/bin/python -I -B study.py --out results/cells_0.8.4_hc2.json --weights hc2
python -I -B report.py --markdown results/cells_0.8.3.json results/cells_0.8.4.dev0.json \
    results/cells_0.8.4_hc2.json
for v in 0.8.3 0.8.4; do
  ../release_comparison/venvs/$v/bin/python -I -B real_fallback.py --version $v \
      --out results/real_fallback_$v.jsonl --workers 4
  ../release_comparison/venvs/$v/bin/python -I -B timing.py --out results/timing_$v.json
done
```

Each run of the cells took about 20 minutes here. `PROVENANCE.md` records
what each run used.

## References

- DiCiccio, C. J., & Romano, J. P. (2017). Robust permutation tests for
  correlation and regression coefficients. *Journal of the American
  Statistical Association*, 112(519), 1211–1220.
  https://doi.org/10.1080/01621459.2016.1202117
- MacKinnon, J. G., & White, H. (1985). Some heteroskedasticity-consistent
  covariance matrix estimators with improved finite sample properties.
  *Journal of Econometrics*, 29(3), 305–325.
  https://doi.org/10.1016/0304-4076(85)90158-7
