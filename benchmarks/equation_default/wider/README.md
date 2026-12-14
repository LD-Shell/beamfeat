# input_test="equation" as the regression default: the wider check

The release comparison's 25 items (`../README.md`)
left the choice close: false terms fell sharply, at a small cost in score on
some real data and in power in one design. Before deciding, this check runs
the two settings on many more datasets, all of PMLB's regression sets.

Both settings are beamfeat 0.9.0.dev0 as merged on feature/0.9.0 (commit
4ab637b, `../../release_comparison/venvs/0.9.0-merged`):
`default` (`input_test=False`) and `equation` (`input_test="equation"`),
otherwise at the defaults. One BLAS thread per fit.

## Parts

1. **Black-box.** The 138 PMLB regression datasets that are not Feynman or
   Strogatz laws. A 75/25 train/test split, training rows
   capped at 10,000 by a seeded subsample, 5 seeds. Rows with a missing value
   are dropped after dropping columns missing in more than a tenth of rows.
   Measure: test R², terms printed, fit time.
2. **Ground truth.** PMLB's 119 Feynman and 14 Strogatz laws. Up to 10,000
   rows drawn by seed, split 75/25; Gaussian noise of standard deviation
   0 or 0.1 × the RMS of the training target added to the training target
   only; 3 seeds. Measure: R² against the noise-free test target, and
   "solved" when that R² exceeds 0.999.

## Criteria, fixed before the run (2026-12-13)

`input_test="equation"` becomes the regression default only if:

A. **Black-box score holds.** Over the black-box datasets (each one's mean
   test R² over its seeds), the median change is no worse than −0.005, and
   no more than one dataset in ten is worse by more than 0.02.
B. **Laws are still found.** At each noise level, over the Feynman and
   Strogatz (law, seed) pairs, the equation test does not solve fewer: an
   exact paired (McNemar) test of the pairs solved by one setting only does
   not reject equal rates at 0.05, or the equation test solves more.
C. **Small datasets hold.** On 25 small datasets in another benchmark's
   harness, neither group's median R² falls by more than 0.01, untuned or
   tuned.

These are in addition to what `equation_default/` already showed (false terms
27 → 1 of 40 junk equations, conditional FDR down in every law cell, two
narrow misses), which the owner has seen and is weighing.

## Results, parts 1 and 2 (run 2026-12-13, 12:11 to 13:01)

2,976 fits, none with an error; `REPORT_PMLB.md` has every table
(`report.py` writes it from `results.jsonl`; `fetch.sh` fetches the data,
`run.py` fits).

- **A, black-box score: not met.** The median dataset does not move
  (+0.0000) and the median R² over datasets rises 0.554 → 0.567, but 20 of
  138 datasets fall by more than 0.02, against 13 allowed (26 better, 82
  within 0.005, 30 worse). The losses sit on small data: 16 of the 20 have
  fewer than 200 training rows (fri_c1_100_5 −0.210, USCrime −0.095,
  election2000 −0.095, pollution −0.064); above 1,000 training rows no
  dataset moves by more than 0.005 but one. Terms printed fall 11.6 → 7.8.
- **Time.** The geometric mean ratio is 2.1×, but on the 10,000-row sets the
  test is up to 24× slower (201_pol 21 s → 498 s a fit, 574_house_16H
  18 s → 361 s), with no gain in score there. Total fit time 1,977 s →
  14,764 s.
- **B, laws are found: met.** No Feynman or Strogatz law is solved by one
  setting and not the other, at either noise level: 134 of 399 (law, seed)
  pairs at no noise and 131 at 0.1, with the same median R².

Criterion C was met (no median moved by more than 0.001). Its harness and
records are not part of this repository, and it does not bear on the
verdict.

## Verdict

Criterion A is not met, so `input_test="equation"` stays an option and the
default stays `input_test=False`. The test finds every law the default finds
(B), but on PMLB's small
datasets it costs score: 20 of 138 sets fall by more than 0.02, 16 of them
with under 200 training rows. On the largest sets it is up to 24× slower with
no gain in score. A default for every user would need both fixed, and a fix
chosen on these datasets would have to be confirmed on others.

## Found on the way: 0.8.3's denominator rule on small data

On 25 small PMLB datasets, 5 splits each (`../../denominator_gaps/`, part
2), 0.8.2 → 0.8.3 changed 49 of the 125 default fits. 0.8.3's only change in
the code lets an input column be a denominator when it keeps the floor
margin from 0 (commit ac7caad). Median R² over splits, 0.8.2 → 0.8.3:
kepler 1.000 → −0.662 (4 training rows; 0.8.2 printed `x0*sqrt(x0)`, 0.8.3
prints no term), leavitt 0.862 → 0.666, hubble 0.581 → 0.455, cloud 0.823 →
0.766, pm10 0.220 → 0.176, USCrime 0.778 → 0.763, vineyard 0.648 → 0.631,
absorption 0.985 → 0.970; planck 0.896 → 0.996 is the one gain. The release
comparison's items, larger, did not show it. `../../denominator_gaps/`
takes it up: 0.9.0 asks an input column for two mean gaps instead, which
finds kepler's law again.
