# The split between search and screen

By default the estimators search on half the training rows and screen the
search's expressions on the other half, the selection rows
(`selection_holdout=0.5`). This is the data splitting of Cox (1975): the
first portion of the data chooses the hypothesis to test, and the second
evaluates its significance. More rows for the search might find better
expressions, but they leave fewer for the screen and for the forward step,
which ranks the screened terms and decides where to stop on the selection
rows; fewer rows for the search do the reverse. This study measures the
trade at 30/70, 40/60, 60/40, 70/30 and 80/20 against 50/50.

## What was measured

0.9.0.dev0 (commit af22bd8, the code of 0.8.4, a release planned and then
folded into 0.9.0) ran with `selection_holdout` at
0.7, 0.6, 0.5, 0.4, 0.3 and 0.2, each at the default and with
`parsimony_alpha=0.05`. That is 17,160 fits, six splits and two settings on each of the 1,430 items of the
release comparison's harness, every item but the knockoff designs
(`../release_comparison/PROVENANCE.md`). Each split has its own search, on
its own search rows, and its two settings share that search through the
harness's memo.

- The 50/50 arm gave 0.8.4's equation and score on all 1,430 items.
- No fit fell back to same-data selection, which the estimators do when
  either side of the split has fewer than 10 rows. The fewest rows on a side
  were riboflavin's, of 49 training rows: 10 selection rows at 80/20 and 15
  search rows at 30/70.

The criteria for replacing 50/50 were set before the run of 60/40, 70/30 and
80/20; 40/60 and 30/70 were judged by the same criteria, fixed before their
run. A split had to meet all of them at both settings:

- no real dataset's mean held-out score is worse by more than 0.005;
- in the calibration designs, no cell's marginal or conditional FDR rises by
  more than two standard errors, and power falls by no more than two;
- the global null, the stress laws, the Feynman laws and the junk columns
  are no worse;
- more real datasets are better than worse.

Had several qualified, the one with the most datasets better at the two
settings together would have been chosen, a tie going to the split closer to
50/50.

## Results

No split meets the criteria at either setting, so 50/50 stays the default.
`TABLES.md` has every design cell and dataset.

| split | setting | design cells beyond 2 SE, of 20 | real datasets better / same / worse | global null fits printing a term, of 200 | stress laws exact, of 180 | equations with a junk column, of 40 |
| :-- | :-- | --: | --: | --: | --: | --: |
| 30/70 | default | 2 | 3 / 5 / 4 | 3 | 180 | 20 |
| 40/60 | default | 0 | 1 / 8 / 3 | 6 | 180 | 16 |
| 50/50 | default | | | 2 | 180 | 27 |
| 60/40 | default | 5 | 1 / 8 / 3 | 1 | 179 | 29 |
| 70/30 | default | 7 | 2 / 3 / 7 | 0 | 177 | 35 |
| 80/20 | default | 9 | 1 / 7 / 4 | 2 | 165 | 37 |
| 30/70 | `parsimony_alpha=0.05` | 2 | 2 / 9 / 1 | 3 | 180 | 11 |
| 40/60 | `parsimony_alpha=0.05` | 0 | 4 / 6 / 2 | 6 | 180 | 8 |
| 50/50 | `parsimony_alpha=0.05` | | | 2 | 180 | 6 |
| 60/40 | `parsimony_alpha=0.05` | 0 | 1 / 6 / 5 | 1 | 179 | 3 |
| 70/30 | `parsimony_alpha=0.05` | 4 | 2 / 5 / 5 | 0 | 177 | 3 |
| 80/20 | `parsimony_alpha=0.05` | 6 | 0 / 4 / 8 | 2 | 172 | 2 |

40/60 came closest. No design cell moved beyond two standard errors at
either setting, and with `parsimony_alpha` 4 datasets were better and 2
worse. It falls short on three counts: at the default 1 dataset was better
and 3 worse; the global null printed a term in 6 fits of 200 against 2; and
with `parsimony_alpha` 8 equations of 40 used a junk column against 6. On
the global null, 5 fits printed a term at 40/60 only and 1 at 50/50 only,
and an exact paired test does not reject equal rates (p = 0.22).

The Feynman laws (50 of 60 solved, 40 in exact form) did not move at any
split. The synthetic suite recovered every law at every split, with held-out
scores within 0.0025 of 50/50; its false-feature rate rose from 0.000 to
0.003 at 30/70 and 0.004 at 40/60. Each stress law lost at a split was
printed with one more term beside it.

### Calibration designs

Planted and proxy designs together, 8 cells and 400 fits per signal-to-noise
ratio. Conditional FDR is the share of printed terms that are riders, terms
using a column outside the generating formula; power is the share of fits
that print the generating term.

| setting | signal to noise | measure | 30/70 | 40/60 | 50/50 | 60/40 | 70/30 | 80/20 |
| :-- | --: | :-- | --: | --: | --: | --: | --: | --: |
| default | 1 | terms printed | 14.2 | 16.3 | 18.4 | 21.6 | 25.4 | 30.5 |
| | | conditional FDR | 0.726 | 0.712 | 0.723 | 0.713 | 0.717 | 0.728 |
| | | power | 0.833 | 0.900 | 0.887 | 0.897 | 0.892 | 0.902 |
| default | 3 | terms printed | 2.9 | 3.4 | 4.0 | 5.2 | 7.1 | 10.5 |
| | | conditional FDR | 0.345 | 0.361 | 0.425 | 0.496 | 0.562 | 0.654 |
| | | power | 0.993 | 0.993 | 1.000 | 1.000 | 0.995 | 1.000 |
| `parsimony_alpha=0.05` | 1 | terms printed | 1.1 | 1.1 | 1.1 | 1.1 | 1.0 | 1.0 |
| | | conditional FDR | 0.073 | 0.060 | 0.061 | 0.070 | 0.135 | 0.180 |
| | | power | 0.825 | 0.882 | 0.870 | 0.845 | 0.743 | 0.640 |
| `parsimony_alpha=0.05` | 3 | terms printed | 1.1 | 1.1 | 1.1 | 1.1 | 1.1 | 1.0 |
| | | conditional FDR | 0.025 | 0.021 | 0.020 | 0.021 | 0.019 | 0.015 |
| | | power | 0.993 | 0.993 | 1.000 | 1.000 | 0.995 | 1.000 |

- The search on half the rows already found the generating term: power at a
  ratio of 3 was 0.993 to 1.000 at every split. The marginal FDR, the
  guarantee's, rose beyond two standard errors in no cell at any split. Its
  two nonzero entries come from two fits that printed a term of the proxy, a
  column associated with the target.
- At the default, the more rows the search had, the more terms the forward
  step printed, most of them riders: at a ratio of 3, from 2.9 at 30/70 to
  10.5 at 80/20. Against 50/50, 80/20 printed 6.5 more terms, 5.2 of them
  riders. The step ranks on the selection rows, and its default stop is a
  fixed gain in R², which a rider's chance gain exceeds more often on fewer
  rows (the guarantees page, on the forward step's chance check).
- With `parsimony_alpha` the chance check holds the equation to about one
  term at every split, but at a ratio of 1 the generating term was printed
  less often as the selection rows shrank: 0.870 at 50/50 against 0.845,
  0.743 and 0.640 at 60/40, 70/30 and 80/20.
- At 30/70, with 30% of the rows for the search, the generating term was
  also printed less often at a ratio of 1: 0.833 against 0.887 at the
  default and 0.825 against 0.870 with `parsimony_alpha`, beyond two
  standard errors in two cells under both.

### Real datasets

Mean held-out score over the 5 splits of each of the 12 datasets (the
suite's 7 and the five high-dimensional ones); changes beyond 0.005 against
50/50.

| split | setting | better | worse | mean terms printed |
| :-- | :-- | :-- | :-- | --: |
| 30/70 | default | eyedata +0.041, diabetes +0.012, California housing +0.008 | riboflavin −0.130, tips −0.023, breast cancer −0.011, communities −0.010 | 13.6 → 13.1 |
| 40/60 | default | eyedata +0.150 | riboflavin −0.023, diabetes −0.011, mpg −0.010 | 13.6 → 14.2 |
| 60/40 | default | eyedata +0.182 | tips −0.013, California housing −0.009, diabetes −0.008 | 13.6 → 13.4 |
| 70/30 | default | eyedata +0.158, communities +0.0055 | riboflavin −0.202, California housing −0.012, diabetes −0.010, breast cancer −0.008, tips −0.006, superconduct −0.006, tecator −0.0052 | 13.6 → 13.0 |
| 80/20 | default | riboflavin +0.008 | eyedata −0.134, tips −0.021, California housing −0.016, breast cancer −0.011 | 13.6 → 12.8 |
| 30/70 | `parsimony_alpha=0.05` | eyedata +0.052, diabetes +0.045 | riboflavin −0.375 | 3.5 → 3.4 |
| 40/60 | `parsimony_alpha=0.05` | eyedata +0.018, tips +0.014, diabetes +0.008, mpg +0.0054 | riboflavin −0.172, California housing −0.010 | 3.5 → 3.3 |
| 60/40 | `parsimony_alpha=0.05` | eyedata +0.039 | riboflavin −0.173, tips −0.043, penguins −0.013, California housing −0.008, superconduct −0.008 | 3.5 → 2.9 |
| 70/30 | `parsimony_alpha=0.05` | eyedata +0.091, diabetes +0.008 | riboflavin −0.376, superconduct −0.022, California housing −0.013, communities −0.007, tecator −0.006 | 3.5 → 2.5 |
| 80/20 | `parsimony_alpha=0.05` | none | eyedata −0.217, superconduct −0.037, riboflavin −0.036, diabetes −0.025, tips −0.020, communities −0.019, California housing −0.013, breast cancer −0.009 | 3.5 → 1.9 |

- The largest changes, in both directions, are on the two smallest datasets:
  eyedata, with 84 training rows, from +0.182 to −0.217, and riboflavin,
  with 49, from +0.008 to −0.376. Riboflavin was worse in 8 of the 10
  comparisons.
- Tips, where the question arose, was better by more than 0.005 only at
  40/60 with `parsimony_alpha`: 0.419 against 0.405. From 30/70 to 80/20 it
  scored 0.447, 0.468, 0.470, 0.457, 0.464 and 0.449 at the default, and
  0.402, 0.419, 0.405, 0.362, 0.407 and 0.385 with `parsimony_alpha`. On its
  split 1 with `parsimony_alpha`, the one-term equation was `sqrt(1/(x0))`,
  written `1/(sqrt(x0))` at 30/70 and 40/60, with a held-out R² of 0.262 at
  every split but 80/20, where it was `(sqrt(x1) - (x1 / x0))`, with 0.275.

### Cox's setting

Cox's setting is simpler: the largest of m normal means is chosen on the
first portion of the data and tested on the second. His table of effective
power, as Vovk (2020) reproduces it, gives the first portion 0.2, 0.4 or 0.6
of the data, in 14 combinations of m (2 or 10), effect size and level (0.1
or 0.01). A first portion of 0.6, the analogue of 60/40 here, has the
highest power of the three in 2 of them, both with ten means, a large effect
and level 0.1, and ties in one more; 0.4 has it in 6 and ties in 2, and 0.2
in 4 and ties in 1. Here a small share for the search cost power instead: at
30/70 the generating term was printed less often at a ratio of 1.

## Rerun

The harness skips fits whose records are in `results/`, so move those away
first. From `benchmarks/release_comparison/`, with `venvs/0.9.0` installed from
the commit (`git archive af22bd8`, as `PROVENANCE.md` here describes):

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for part in 1/4 2/4 3/4 4/4; do echo "designs $part"; done > jobs.txt
for s in stress suite highdim; do echo "$s 1/2"; echo "$s 2/2"; done >> jobs.txt
for s in feynman junk; do echo "$s 1/1"; done >> jobs.txt
# This study's settings; the harness lists later ones under 0.9.0 that this commit cannot fit.
export CONFIGS=default,holdout_0.4,holdout_0.3,holdout_0.2,parsimony_alpha,alpha_holdout_0.4,alpha_holdout_0.3,alpha_holdout_0.2,holdout_0.6,holdout_0.7,alpha_holdout_0.6,alpha_holdout_0.7
xargs -P 12 -L 1 sh -c 'venvs/0.9.0/bin/python -I harness.py --version 0.9.0 --study $0 --part $1 --configs $CONFIGS' < jobs.txt
venvs/0.9.0/bin/python -I rescore.py fit 0.9.0 $CONFIGS
venvs/0.9.0/bin/python -I rescore.py combine   # needs every release's saved predictions
cd ../split_fraction && python -I -B report.py > TABLES.md
```

## References

- Cox, D. R. (1975). A note on data-splitting for the evaluation of
  significance levels. *Biometrika*, 62(2), 441–444.
  https://doi.org/10.1093/biomet/62.2.441
- Vovk, V. (2020). A note on data splitting with e-values: online appendix
  to my comment on Glenn Shafer's "Testing by betting". arXiv:2008.11474.
  https://arxiv.org/abs/2008.11474
