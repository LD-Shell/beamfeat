# Releases compared: 0.4.2, 0.5.0, 0.6.0, 0.6.1, 0.7.0, 0.8.0, 0.8.2, 0.8.3, 0.9.0, 0.10.0 and 0.11.0

The same benchmarks, data, splits and seeds, run through eleven releases of
beamfeat, each in its own environment with the same numpy, scipy and
scikit-learn. 0.4.2 is the release the TMLR paper describes. Each release is
measured at its defaults, and the options 0.6.0, 0.6.1, 0.7.0, 0.8.0,
0.8.2, 0.10.0 and 0.11.0 add or change, and the conditional re-test whose statistic 0.9.0
changes, are measured beside them; 0.9.0's own options have their own
studies (`benchmarks/categorical_columns/`, `benchmarks/equation_default/`),
as do 0.10.0's diagnostics, prediction policies and equation factoring
(`benchmarks/domain_stability/`, `benchmarks/operating_bounds/`,
`benchmarks/symbolic_simplification/`). About 50,000 fits, none of which raised.
Each signal-to-noise ratio of the calibration designs has 200 draws, each
fitted without and with a proxy column, so its 400 fits are 200 pairs.
`TABLES.md` has every table and `PROVENANCE.md` how the run was made and how
to repeat it.

Releases run here at their defaults over five splits, so the figures differ
from the paper's, which come from other settings. Run with the paper
scripts' own settings, 0.4.2 reproduces the archived Feynman panel and 19 of
the 25 `run_benchmarks.py` datasets exactly (`PROVENANCE.md`, Against the
paper's numbers).

## In short

- **Fits.** 0.5.0 gives the same fits as 0.4.2 on 1,415 of 1,430 items. The
  rest are near-ties, mostly on riboflavin (49 training rows, 4,088 columns).
  0.6.0 changes fits only through `fitted_ops`, now on by default: with
  `fitted_ops=()` it reproduces 0.5.0 on all 1,430. 0.6.1 gives the same fits
  as 0.6.0 on all 1,430. 0.7.0 changes fits in two ways: `magnitude_slots`,
  now 10 for regression by default, and a guard that rules out a quotient
  whose denominator comes within the pole margin of zero on the search rows.
  With `magnitude_slots=0` it gives 0.6.1's fits on 1,243 of 1,430 items; the
  others are fits whose search met such a quotient. 0.8.0 gives 0.7.0's fits
  on all 1,430: its new options are off by default. 0.8.2 gives 0.8.0's fits
  on all 1,430 as well: `sin` and `cos` are off by default. 0.8.3 gives
  0.8.2's fits on 1,308 of 1,430 items; on the others the search met an
  input column as a denominator, for which 0.8.3 asked only 1% of its range
  from zero. 0.9.0 gives 0.8.3's fits on 1,428 of 1,430: it asks such a
  column for twice the mean gap between its ten values nearest zero, which
  changed two fits; its other changes act on the conditional re-test, which
  the default does not run, on what `predict` warns about, and on options
  that are off by default. 0.10.0 gives 0.9.0's fits on all 1,430 items: its
  new options are off by default and its default prediction policy warns as
  0.9.0 did. 0.11.0 turns `exact_form` on for regression: with
  `exact_form=False` it gives 0.10.0's fits on 1,429; the other, penguins 1, is
  one on which least squares had lost a term to its units. At its default 1,001
  items keep 0.10.0's formulas and score; on 356 only the constants differ,
  rounded to the simplest values the data do not rule out, and on 73 the
  formulas do.
- **Accuracy.** Between releases at their defaults, held-out accuracy moves
  little. `fitted_ops` solves three more of the 60 Feynman-panel fits,
  slightly lowers the conditional false rate (riders), and gains on
  friedman1, superconduct and riboflavin; it loses a little on breast_cancer
  and threshold_step. 0.7.0's magnitude slots recover every search stress law
  (0.883 → 1.000 exact). Its denominator guard raised the held-out score on 3
  of 12 real datasets and lowered it on none, most on eyedata (0.110 →
  0.312), whose default had a split ruined by a quotient near its pole.
  0.8.3's narrower rule for input columns moved no real dataset by more than
  0.005 (california_housing −0.004 the most); what it is for, laws that
  divide by an input column in a small sample, this comparison does not
  contain (`benchmarks/denominator_guard/`). 0.9.0's margin changed one
  threshold_step split (0.887 → 0.851) and one communities split (+0.003);
  what it is for, small first-principles samples such as PMLB's Kepler
  data, is measured in `benchmarks/denominator_gaps/`. 0.11.0's default solves
  all 60 Feynman-panel fits, against 50, raised friedman1 (0.796 → 0.867) and
  threshold_step (0.838 → 0.901), both simulated, and moved no other dataset
  by more than 0.005 (tips −0.003 the most).
- **Speed and memory.** 0.5.0 fits 3.2 times faster than 0.4.2, with a fifth
  of its memory. 0.6.0 and 0.6.1 take 1.5 times 0.5.0's time and about 10%
  more memory, the cost of `fitted_ops`; 0.7.0 takes 1.25 times 0.6.1's time
  with about the same memory: 1.19 times for the magnitude slots and 1.05
  times for the denominator guard. 0.8.0 takes 0.7.0's time and memory
  (1.02 and 1.00 times, timed beside it), 0.8.2 takes 0.8.0's (0.99
  and 0.99 times), 0.8.3 takes 0.8.2's (0.99 and 1.00 times), 0.9.0
  takes 1.02 times 0.8.3's time (1.07 on riboflavin, the most) with the
  same memory, and 0.10.0 takes 1.03 times 0.9.0's time (1.09 on diabetes,
  1.07 on tecator) with the same memory. On the eight items
  timed here 0.11.0 takes 1.01 times 0.10.0's time and 0.86 times its memory.
  Over 70 datasets it takes 1.09 times 0.10.0's time: 1.16 times with one to
  four inputs at the default search, and 0.90 times with 81 or more
  (`benchmarks/speed_by_dataset/`).
- **Fixed along the way.** 0.4.2 replaced a formula that fails on any
  prediction row with zeros on every row (fixed in 0.5.0); on one California
  split that cost it 0.045 of R². 0.6.0's `input_test` ran out of memory on
  large data (over 7 GB on California housing); 0.6.1 needs 0.55 GB, with the
  same fits.
- **Guarantee.** No design fit at the defaults printed a term outside the
  generating columns' set (marginal FDR 0 everywhere), and under the global
  null every release printed a term in 2 of 200 fits, 0.11.0 in 1, against
  q = 0.1. 0.11.0's false-feature rate of 0.006 on the known formulas is
  `log_linear` alone, `5*log(x0) + x1`, whose record names only `x0` as a true
  column: two of its five fits print `x1` as a term. At a signal-to-noise
  ratio of 3 its power on the designs is 0.995, where it was 1.000.
- **0.8.0's options.** `sign_shift` builds a switch at a fitted threshold:
  on `threshold_step` it raised held-out score from 0.841 to 0.999, and it
  changed the other datasets little. `residual_slots` keeps a weak term
  beside a dominant one; on its own it adds terms from outside the law (in
  19 of 800 design fits, 8 of them from noise alone and 11 from the proxy,
  which is associated with the target), and beside `parsimony_alpha` it scores
  as that option does. Neither did better than the default across the
  board, so both are off by default; their use is measured in
  `benchmarks/weak_terms_and_switches/`.
- **0.8.2's option.** `sin` and `cos` listed in `unary_ops` apply to every
  expression. On the real data, 32 of the 35 suite fits printed them around
  columns that are not angles in radians, such as longitude in degrees, and
  held-out score fell by more than 0.005 on 5 of 12 datasets, eyedata's by
  0.31; under the global null, 2 of 200 fits printed a term, as at the
  default. They are off by default. `angle_columns`, which applies them to
  the columns it names only, is measured on laws with an angle in
  `benchmarks/angles/`.
- **0.9.0's re-test.** `certify_test="conditional"` now divides each term's
  coefficient by its HC3 standard error, so that the re-test keeps its level
  when the variance of the errors depends on a term
  (`benchmarks/conditional_hc3/`). Against 0.8.3's re-test with the same
  settings, it certified fewer terms on California housing and
  superconduct, whose scores fell by 0.017 and 0.006 with
  `parsimony_alpha`, and more often certified none and returned the
  screened set, which raised the scores of three other datasets with
  `parsimony_alpha` and of four re-testing the whole screened set. On the
  designs, whose errors are Gaussian, nothing moved beyond its standard
  error, and a fit took 1.03 times as long.
- **0.10.0's options.** `node_penalty=0.0001, beam_penalty=0.002` cut mean
  terms on real data from 12.6 to 9.3, lowered equations with a junk column
  from 27 to 4 of 40 and riders at signal to noise 1 by 0.071, and ran at
  0.99 times the default's time; held-out score fell by more than 0.005 on
  5 of 11 real regression datasets (one eyedata split fell from 0.016 to
  −15.10). `sin_scaled` and `cos_scaled` in `fitted_ops` raised `friedman1`
  from 0.796 to 0.906, `threshold_step` from 0.838 to 0.915, and 3 of 12
  real datasets (lowering 1, riboflavin −0.023), at 1.10 times the default's
  fit time. Both are off by default.
- **0.11.0's default.** `exact_form` solved all 60 Feynman-panel fits against
  50 without it. The panel checks the form of 45 of them and counts 40 as
  exact, as before: the other five print the weighted mean as two fractions
  whose sum is the law. It raised friedman1
  by 0.071 and threshold_step by 0.063, with fewer terms, moved no other
  dataset by more than 0.005, and took equations with a junk column from 27 to
  22 of 40, at 1.11 times the time (1.60 on
  california_housing, the most). Most data here have
  more columns than its term lists cover; `benchmarks/exact_form/` measures it
  on laws of a few inputs. With `input_test="equation"` as well, equations with
  a junk column fell to 1 of 40 and riders at signal to noise 1 by 0.612;
  held-out score fell by more than 0.005 on 3 of 11 real regression datasets
  (diabetes, mpg and tips),
  and a fit took 1.91 times as long, up to 8 times on california_housing.

## The releases at their defaults

| measure | 0.4.2 | 0.5.0 | 0.6.0 | 0.6.1 | 0.7.0 | 0.8.0 | 0.8.2 | 0.8.3 | 0.9.0 | 0.10.0 | 0.11.0 |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| Calibration designs, snr 1: terms printed | 18.6 | 18.6 | 18.2 | 18.2 | 18.5 | 18.5 | 18.5 | 18.4 | 18.4 | 18.4 | 18.4 |
| &nbsp;&nbsp;conditional FDR (riders) | 0.736 | 0.736 | 0.720 | 0.720 | 0.722 | 0.722 | 0.722 | 0.723 | 0.723 | 0.723 | 0.723 |
| &nbsp;&nbsp;power (generating term printed) | 0.895 | 0.895 | 0.892 | 0.892 | 0.890 | 0.890 | 0.890 | 0.887 | 0.887 | 0.887 | 0.887 |
| &nbsp;&nbsp;held-out R² | 0.481 | 0.481 | 0.481 | 0.481 | 0.481 | 0.481 | 0.481 | 0.481 | 0.481 | 0.481 | 0.481 |
| Calibration designs, snr 3: terms printed | 3.9 | 3.9 | 3.9 | 3.9 | 3.9 | 3.9 | 3.9 | 4.0 | 4.0 | 4.0 | 4.0 |
| &nbsp;&nbsp;conditional FDR | 0.437 | 0.437 | 0.424 | 0.424 | 0.428 | 0.428 | 0.428 | 0.425 | 0.425 | 0.425 | 0.423 |
| Global null: fits printing any term | 2/200 | 2/200 | 2/200 | 2/200 | 2/200 | 2/200 | 2/200 | 2/200 | 2/200 | 2/200 | 1/200 |
| Search stress laws: exact | 0.883 | 0.883 | 0.883 | 0.883 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Feynman panel: solved, of 60 / exact form, of the 45 it checks | 47 / 40 | 47 / 40 | 50 / 40 | 50 / 40 | 50 / 40 | 50 / 40 | 50 / 40 | 50 / 40 | 50 / 40 | 50 / 40 | 60 / 40 |
| Suite, 18 synthetic datasets: mean score | 0.9625 | 0.9625 | 0.9627 | 0.9627 | 0.9626 | 0.9626 | 0.9626 | 0.9628 | 0.9624 | 0.9624 | 0.9700 |
| Suite, 7 real datasets: mean score | 0.7246 | 0.7259 | 0.7263 | 0.7263 | 0.7270 | 0.7270 | 0.7270 | 0.7268 | 0.7268 | 0.7268 | 0.7260 |
| High-dimensional, 5 datasets: mean R² | 0.609 | 0.585 | 0.600 | 0.600 | 0.645 | 0.645 | 0.645 | 0.644 | 0.644 | 0.644 | 0.644 |
| Junk-column equations (of 40) | 21 | 21 | 23 | 23 | 27 | 27 | 27 | 27 | 27 | 27 | 22 |
| Fit time (× 0.5.0, geometric mean of 8 items) | 3.18 | 1.00 | 1.53 | 1.54 | 1.93 | 1.97 | 1.95 | 1.92 | 1.96 | 2.02 | 2.04 |
| Peak fit memory (× 0.5.0) | 5.27 | 1.00 | 1.08 | 1.10 | 1.07 | 1.08 | 1.07 | 1.07 | 1.07 | 1.07 | 0.92 |

The high-dimensional means differ mostly through riboflavin, whose five
splits swing by up to 0.35 between near-tied fits (its mean runs from 0.405
to 0.526 by release), and, for 0.7.0, through eyedata. 0.7.0's ratios to
0.5.0 are chained through 0.6.1, which its own speed pass shares with the
main one, 0.8.0's through 0.7.0 as well, 0.8.2's through 0.8.0, 0.8.3's
through 0.8.2, 0.9.0's through 0.8.3, 0.10.0's through 0.9.0, and
0.11.0's through 0.10.0.

Held-out score by dataset (R², accuracy for breast_cancer; mean of 5 splits):

| dataset | 0.4.2 | 0.5.0 | 0.6.0 | 0.6.1 | 0.7.0 | 0.8.0 | 0.8.2 | 0.8.3 | 0.9.0 | 0.10.0 | 0.11.0 |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| diabetes | 0.430 | 0.430 | 0.430 | 0.430 | 0.433 | 0.433 | 0.433 | 0.433 | 0.433 | 0.433 | 0.433 |
| breast_cancer | 0.979 | 0.979 | 0.974 | 0.974 | 0.971 | 0.971 | 0.971 | 0.975 | 0.975 | 0.975 | 0.975 |
| mpg | 0.864 | 0.864 | 0.868 | 0.868 | 0.868 | 0.868 | 0.868 | 0.868 | 0.868 | 0.868 | 0.868 |
| diamonds | 0.850 | 0.850 | 0.853 | 0.853 | 0.852 | 0.852 | 0.852 | 0.852 | 0.852 | 0.852 | 0.852 |
| penguins | 0.797 | 0.797 | 0.803 | 0.803 | 0.803 | 0.803 | 0.803 | 0.803 | 0.803 | 0.803 | 0.801 |
| tips | 0.462 | 0.462 | 0.461 | 0.461 | 0.472 | 0.472 | 0.472 | 0.470 | 0.470 | 0.470 | 0.467 |
| california_housing | 0.691 | 0.699 | 0.695 | 0.695 | 0.690 | 0.690 | 0.690 | 0.686 | 0.686 | 0.686 | 0.686 |
| communities | 0.644 | 0.646 | 0.648 | 0.648 | 0.648 | 0.648 | 0.648 | 0.646 | 0.647 | 0.647 | 0.647 |
| superconduct | 0.738 | 0.738 | 0.746 | 0.746 | 0.747 | 0.747 | 0.747 | 0.746 | 0.746 | 0.746 | 0.746 |
| tecator | 0.991 | 0.991 | 0.991 | 0.991 | 0.992 | 0.992 | 0.992 | 0.992 | 0.992 | 0.992 | 0.992 |
| eyedata (84 training rows) | 0.145 | 0.145 | 0.110 | 0.110 | 0.321 | 0.321 | 0.321 | 0.321 | 0.321 | 0.321 | 0.321 |
| riboflavin (49 training rows) | 0.526 | 0.405 | 0.506 | 0.506 | 0.516 | 0.516 | 0.516 | 0.513 | 0.513 | 0.513 | 0.513 |
| friedman1 | 0.786 | 0.786 | 0.798 | 0.798 | 0.796 | 0.796 | 0.796 | 0.796 | 0.796 | 0.796 | 0.867 |
| threshold_step | 0.849 | 0.849 | 0.841 | 0.841 | 0.841 | 0.841 | 0.841 | 0.845 | 0.838 | 0.838 | 0.901 |
| distractors_noise50 | 0.811 | 0.811 | 0.811 | 0.811 | 0.808 | 0.808 | 0.808 | 0.808 | 0.808 | 0.808 | 0.808 |

The other 15 synthetic suite datasets score the same in every release.
eyedata and riboflavin have standard errors of 0.04 to 0.30 over their
splits.

## Speed and memory

Each fit in a fresh process on one core, median of 3; memory is the peak
added by the fit. 0.4.2 was timed in a second pass beside 0.5.0, whose
control matched the main pass to within 0.09 s, and 0.7.0 in a third beside
0.6.1, which ran 7 to 12% slower throughout; 0.7.0's seconds below are scaled,
item by item, by the ratio of 0.6.1's seconds in the main pass to those in
its own. 0.8.0 was timed in a fourth pass beside 0.7.0, on a machine then
busy with other work and about twice as slow; its seconds are 0.7.0's scaled
ones times its ratio to 0.7.0 in that pass, a ratio that varied by item
more than the code did (the same fits differ by 5 to 25% from one run to the
next there). 0.8.2 was timed in a fifth pass beside 0.8.0, on a quieter
machine, where 0.8.0 ran 1.7 to 2.3 times as fast as in the fourth pass; its
seconds are 0.8.0's above times its ratio to 0.8.0 in that pass. 0.8.3 was
timed in a sixth pass beside 0.8.2, which ran 3 to 9% faster than in the
fifth pass; its seconds are 0.8.2's above times its ratio to 0.8.2 in that
pass. 0.9.0 was timed in a seventh pass beside 0.8.3, which ran within 5%
of the sixth pass; its seconds are 0.8.3's above times its ratio to 0.8.3 in
that pass. 0.10.0 was timed in an eighth pass beside 0.9.0, which ran 8 to
18% slower than in the seventh pass; its seconds are 0.9.0's above times its
ratio to 0.9.0 in that pass. 0.11.0 was timed in a ninth pass beside 0.10.0,
and its seconds are 0.10.0's above times its ratio to 0.10.0 in that pass.

| item | 0.4.2 (s) | 0.5.0 (s) | 0.6.0 (s) | 0.6.1 (s) | 0.7.0 (s) | 0.8.0 (s) | 0.8.2 (s) | 0.8.3 (s) | 0.9.0 (s) | 0.10.0 (s) | 0.11.0 (s) | 0.4.2 (MB) | 0.5.0 (MB) | 0.6.0 (MB) | 0.6.1 (MB) | 0.7.0 (MB) | 0.8.0 (MB) | 0.8.2 (MB) | 0.8.3 (MB) | 0.9.0 (MB) | 0.10.0 (MB) | 0.11.0 (MB) |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| planted design, n = 1,000 | 0.99 | 0.28 | 0.61 | 0.62 | 0.77 | 0.68 | 0.68 | 0.67 | 0.68 | 0.71 | 0.66 | 260 | 50 | 52 | 52 | 53 | 52 | 54 | 52 | 53 | 54 | 41 |
| stress law, p = 100 | 3.92 | 0.75 | 1.00 | 1.01 | 1.21 | 1.21 | 1.18 | 1.20 | 1.20 | 1.20 | 1.05 | 315 | 57 | 66 | 66 | 61 | 61 | 61 | 61 | 61 | 61 | 54 |
| Feynman, coulomb | 0.59 | 0.24 | 0.45 | 0.45 | 0.52 | 0.54 | 0.54 | 0.54 | 0.52 | 0.52 | 0.53 | 102 | 41 | 49 | 50 | 45 | 45 | 45 | 45 | 46 | 46 | 35 |
| diabetes | 0.55 | 0.16 | 0.24 | 0.24 | 0.33 | 0.42 | 0.43 | 0.42 | 0.43 | 0.47 | 0.43 | 75 | 35 | 35 | 35 | 31 | 30 | 31 | 32 | 31 | 30 | 23 |
| california_housing | 3.46 | 1.78 | 2.84 | 2.83 | 3.08 | 2.86 | 2.66 | 2.64 | 2.67 | 2.68 | 3.43 | 2,571 | 88 | 99 | 99 | 101 | 99 | 100 | 104 | 104 | 103 | 102 |
| tecator | 2.94 | 1.26 | 1.47 | 1.47 | 2.19 | 2.72 | 2.72 | 2.59 | 2.74 | 2.94 | 2.84 | 120 | 44 | 44 | 49 | 52 | 52 | 52 | 52 | 52 | 52 | 43 |
| superconduct | 5.00 | 1.36 | 2.44 | 2.47 | 3.02 | 2.94 | 2.83 | 2.86 | 2.93 | 2.99 | 2.73 | 1,462 | 61 | 67 | 67 | 73 | 72 | 72 | 71 | 72 | 70 | 71 |
| riboflavin | 19.57 | 4.87 | 5.45 | 5.46 | 6.92 | 6.34 | 6.42 | 6.13 | 6.57 | 6.72 | 6.31 | 338 | 167 | 172 | 173 | 173 | 171 | 170 | 171 | 172 | 172 | 168 |

## The options

Each option against its own release's default. Real datasets: the 12 above
other than friedman1 and threshold_step; "better / same / worse" means the
mean held-out score moved by more than 0.005. Time and memory are geometric
means over the 8 items, where the option was timed.

| option | real datasets: better / same / worse | worst real change (R²) | mean terms on real data | riders at snr 1 (Δ conditional FDR) | time (× default) | memory (× default) |
| :-- | --: | :-- | --: | --: | --: | --: |
| `fitted_ops=()` (0.5.0's search, in 0.6.1) | 1 / 8 / 3 | riboflavin -0.101 | 13.3 → 13.9 | +0.016 | 0.66 | 0.93 |
| `magnitude_slots=10` (0.7.0's default) | 1 / 10 / 1 | riboflavin -0.011 | 13.8 → 13.8 | +0.004 | 1.19 | 1.07 |
| denominator guard (0.7.0, always on) | 3 / 9 / 0 | california_housing -0.005 | 13.3 → 13.8 | -0.002 | 1.05 | 0.91 |
| `input_test=True` (0.6.1) | 0 / 5 / 7 | riboflavin -0.065 | 13.3 → 10.5 | -0.541 | 5.2 | 1.6 |
| conditional re-test (0.6.0) | 1 / 4 / 6 | riboflavin -1.428 | 12.7 → 23.9 | -0.025 | 1.02 | 0.99 |
| conditional re-test with `parsimony_alpha` (0.7.0) | 1 / 2 / 8 | tips -0.046 | 12.7 → 6.9 | -0.642 | — | — |
| `selection_correction="bh"` (0.6.1) | 1 / 11 / 0 | none | 13.3 → 13.3 | 0.000 | 0.97 | 0.98 |
| `parsimony_alpha=0.05` (0.6.1) | 1 / 3 / 8 | riboflavin -0.200 | 13.3 → 3.4 | -0.657 | 1.00 | 0.99 |
| `parsimony_alpha` + `input_test` (0.6.1) | 1 / 1 / 10 | riboflavin -0.226 | 13.3 → 3.4 | -0.673 | 5.2 | 1.6 |
| `residual_slots=10` (0.8.0) | 1 / 8 / 2 | eyedata -0.886 | 12.7 → 12.5 | +0.007 | 1.00 | 1.02 |
| `residual_slots=10` with `parsimony_alpha`, against `parsimony_alpha` alone (0.8.0) | 0 / 10 / 1 | california_housing -0.012 | 3.5 → 3.7 | +0.003 | — | — |
| `sign` (0.8.0) | 0 / 11 / 1 | diabetes -0.015 | 13.8 → 13.8 | 0.000 | — | — |
| `sign_shift` (0.8.0) | 1 / 10 / 1 | breast_cancer -0.022 | 13.8 → 12.7 | -0.016 | — | — |
| `sin`, `cos` in `unary_ops` (0.8.2) | 1 / 6 / 5 | eyedata -0.313 | 13.8 → 13.9 | -0.034 | 1.01 | 1.00 |
| input columns need only the guard's 1% (0.8.3, always on) | 0 / 12 / 0 | california_housing -0.004 | 13.8 → 13.6 | +0.001 | 0.99 | 1.00 |
| input columns need two mean gaps (0.9.0, always on) | 0 / 12 / 0 | none | 13.6 → 13.6 | 0.000 | 1.02 | 1.00 |
| HC3 statistic, re-testing the whole screened set (0.9.0, against 0.8.3's) | 4 / 7 / 0 | none | 33.9 → 36.9 | 0.000 | — | — |
| HC3 statistic, re-testing with `parsimony_alpha` (0.9.0, against 0.8.3's) | 3 / 6 / 2 | california_housing -0.017 | 6.8 → 9.1 | +0.001 | 1.03 | 1.00 |
| `node_penalty=0.0001, beam_penalty=0.002` (0.10.0) | 0 / 6 / 5 | eyedata -3.002 | 12.6 → 9.3 | -0.071 | 0.99 | 0.99 |
| `sin_scaled`, `cos_scaled` in `fitted_ops` (0.10.0) | 3 / 8 / 1 | riboflavin -0.023 | 13.6 → 14.2 | -0.018 | 1.10 | 1.02 |
| `exact_form` (0.11.0's default, against `exact_form=False`) | 0 / 11 / 0 | tips -0.003 | 12.5 → 12.5 | 0.000 | 1.11 | 1.01 |
| `input_test="equation"` (0.11.0) | 0 / 8 / 3 | tips -0.018 | 12.5 → 11.3 | -0.612 | 1.91 | 0.99 |

The two 0.7.0 rows take its changes one at a time: the magnitude slots are
0.7.0 against 0.7.0 with `magnitude_slots=0`, and the guard is 0.7.0 with
`magnitude_slots=0` against 0.6.1. The 0.8.3 row is 0.8.3 against 0.8.2,
and the first 0.9.0 row 0.9.0 against 0.8.3, at their defaults.
The two HC3 rows are 0.9.0 against 0.8.3 with the same setting, both with
`parsimony_holdout=0.3` and `certify_test="conditional"`: `parsimony=None`,
which re-tests the whole screened set, and `parsimony_alpha=0.05`.
The conditional re-test, the residual slots and `node_penalty`/`beam_penalty`
are for regression only, so their rows leave out breast_cancer, and each
row's mean terms are over the fits both settings have.

What they are for, as these results show it:

- **`magnitude_slots`**, on for regression since 0.7.0, finds products of
  inputs that do not correlate with the target, which a search without them
  ranks among noise: every `x0*x1*x2` stress law is recovered (0.40 and 0.55
  → 1.00 exact), and leaves the held-out score of 10 of 12 real datasets
  within 0.005 (riboflavin −0.011, eyedata +0.009). It adds a junk column to
  two more equations of 40 (27 against 25). `magnitude_slots=0` turns it
  off.
- **The denominator guard**, new in 0.7.0 and always on, rules out a quotient
  whose denominator comes within the pole margin of zero on the search rows,
  or crosses it. It changed the fit on 187 of 1,430 items, raised held-out
  score on 3 of 12 real datasets (eyedata 0.110 → 0.312, riboflavin 0.506 →
  0.527, tips 0.461 → 0.472) and lowered none by more than 0.005, at 5% of
  the fit time.
  On tecator's own split it removed predictions of up to 507% fat on the
  high-fat extrapolation set (`benchmarks/tecator_chemometrics/`).
  From 0.8.3 an input column used as a denominator needs a smaller margin
  than a computed one, which keeps the full margin: in 0.8.3, 1% of its
  range from zero; from 0.9.0, twice the mean gap between its ten values
  nearest zero, and at least that 1%. In small
  samples the full margin had ruled out input columns that never come near
  zero, so laws such as `V**2/R` could not be built. The change altered the
  fit on 122 of 1,430 items (91 calibration designs, all in the proxy cells,
  21 suite fits and 10 high-dimensional ones) and moved no real dataset by
  more than 0.005, at the same time and memory. On tecator it changed the
  fits on second-derivative spectra only, raising the error on the
  extrapolation sets (E1 1.74 → 1.87, E2 0.43 → 0.53, five seeds);
  `benchmarks/denominator_guard/` measures the rule and the laws it brings
  back. 0.9.0's margin changed 2 more items of 1,430, gave 1.72 and 0.51 on
  tecator's extrapolation sets, and restored the Kepler law that 0.8.3's
  rule lost on 4 training rows (`benchmarks/denominator_gaps/`).
- **`input_test`** removes columns that ride inside a term: equations with a
  junk column fell from 10 of 20 to 1 of 20, and riders at signal to noise 1
  from 0.70 to 0.06. It costs some held-out accuracy on real data, where
  correlated columns stand in for each other, and five times the fit time. On
  more than a few thousand rows, use 0.6.1 or later.
- **The conditional re-test** (`parsimony_holdout` with
  `certify_test="conditional"`) re-tests the forward step's terms on held-back
  rows. When it rejects no null it returns the whole screened set, up to 50
  terms, which after the forward step is the common case on noisy data: 46
  terms at signal to noise 1 on the calibration designs and 40 on diabetes
  and mpg in 0.7.0, and in 0.6.0 a held-out R² of -6.6 on one riboflavin
  split. With `parsimony_alpha`, the forward step stops at the first gain
  chance can reach, and the re-test then printed 1.0 to 1.5 terms on the
  designs with riders at 0.07 to 0.09 against 0.72, keeping power at 0.82
  (0.89 by default); on real data it shortens equations as `parsimony_alpha`
  does, and costs accuracy as it does. Since 0.7.0 the re-test after the
  forward step without `parsimony_alpha` is deprecated, and since 0.8.0 it
  raises. 0.9.0 studentises its statistic with an HC3 standard error, which
  keeps its level when the variance of the errors depends on a term
  (`benchmarks/conditional_hc3/`). With `parsimony_alpha` it then certified
  6.0 terms on California housing where 0.8.3 certified 7.2, and 5.8 on
  superconduct where 6.8, at 0.017 and 0.006 of held-out R², and certified
  none, returning the screened set, in 5 of the 50 fits with rows enough for
  the re-test, where 0.8.3 did in 1. Real data have no truth to check these
  differences against.
- **`selection_correction="bh"`** changed almost nothing here against the
  default Benjamini-Yekutieli correction, whose guarantee holds under any
  dependence between the tests.
- **`parsimony_alpha`** stops the equation at the first term whose gain fails
  to reject the null that chance alone reaches it. It printed 1.1 terms
  instead of 18 on the calibration designs, with riders down from 0.70 to
  0.05, but real targets carry many modest effects, so it stopped early there
  and lost accuracy on 8 of 12 (9 of 12 in 0.7.0,
  `benchmarks/three_settings/`). It suits a search for a short law, not
  prediction.
- **`residual_slots`**, new in 0.8.0 and off by default, adds to the
  search's final ranking the first terms of a forward path through its
  candidates, so that a term much weaker than the leading one is not cut.
  Here, where no such term hides, it changed little on average but printed a
  term built only from columns outside the law in 19 of 800 design fits (none
  by default; marginal FDR 0.002), in 11 of them the proxy's, and in 4 of 200 global-null fits (2 by
  default), and one eyedata split fell from 0.016 to -4.3, through a
  quotient both fits share whose denominator nears zero on a test row. With
  `parsimony_alpha` beside it, it printed such a term in 1 of 800 design
  fits and scored as `parsimony_alpha` alone, within 0.005 on 10 of the 11
  real regression datasets. On a weak term beside a dominant one it printed the exact law in
  33 of 60 fits, the default in none (`benchmarks/weak_terms_and_switches/`).
- **`sign_shift`**, new in 0.8.0 and off by default, fits `sign(x + a)`, so
  that a switch at a threshold can be built: on `threshold_step`,
  `3*b*1[a > 1.5]`, held-out score rose from 0.841 to 0.999. On the real
  datasets it moved score little, with penguins up by 0.025 and the
  classifier's accuracy on breast_cancer down by 0.022, and it lowered
  riders. `sign`, the switch at zero alone, changed nothing here but
  diabetes (-0.015).
- **`sin` and `cos`**, new in 0.8.2 and off by default, apply to every
  expression when listed in `unary_ops`. The only angles among these
  datasets' inputs are California's latitude and longitude, in degrees, and
  32 of the 35 suite fits on real data printed a sine or cosine of a column
  that is not an angle in radians; held-out score fell by more than 0.005 on
  5 of 12 datasets, eyedata's by 0.31 through one split (0.016 to -1.626). On
  `threshold_step` a sine and cosine of the switching column stood in for
  the step (0.841 to 0.892). `angle_columns` applies them to named columns
  only; `benchmarks/angles/` measures it on laws with an angle.
- **`node_penalty` and `beam_penalty`**, new in 0.10.0 and off (`0.0`) by
  default for regression, penalise arithmetic tree size during beam search
  and forward selection without taking another data split. At
  `node_penalty=0.0001, beam_penalty=0.002` (`size_light`), mean terms on
  real data fell from 12.6 to 9.3, junk-column equations from 27 to 4 of 40
  (0 of 20 independent, 4 of 20 correlated), riders at signal to noise 1 by
  0.071 and at signal to noise 3 by 0.208, and global-null fits printing a
  term from 2 to 1 of 200, at 0.99 times the default's time and memory. It
  lowered held-out score by more than 0.005 on 5 of 11 real regression
  datasets (including one eyedata split that fell from 0.016 to −15.095 on a
  near-pole quotient) and solved 46 of 60 Feynman fits against 50 by default
  (same 40 of 60 exact); `benchmarks/complexity_ablation/` and
  `benchmarks/presets/` measure the trade-off across penalty levels.
- **`sin_scaled` and `cos_scaled`**, new in 0.10.0 and off by default, fit a
  frequency inside a sine or cosine on the search rows when added to
  `fitted_ops`. On `friedman1`, which contains `sin(pi*x0*x1)`, held-out R²
  rose from 0.796 to 0.906, and on `threshold_step` from 0.838 to 0.915; on
  the 12 real datasets 3 rose (`eyedata` 0.321 → 0.505, `penguins` 0.803 →
  0.813, `diamonds` 0.852 → 0.857) and 1 fell (`riboflavin` 0.513 → 0.490),
  with mean terms 13.6 → 14.2, global-null fits 2 of 200, and fit time 1.10
  times the default. `benchmarks/fitted_frequency/` measures them on periodic
  targets and tests their bounds.
- **`KnockoffSelector(s_method="ci")`** helps when some columns are near-copies
  of others: power with knockoff+ rose from 0 to 0.21 on the constructed
  design of `benchmarks/knockoff_s_method.py`, and was within a few points of
  the default on Gaussian block and factor designs (`TABLES.md`, section 7).

The knockoff statistic changed in 0.6.0 to one the fixed-X guarantee covers.
On correlated designs that costs power against 0.4.2 and 0.5.0 (block
correlation 0.9: 0.84 → 0.43 with knockoff+; factor design 1.00 → 0.28).
The permutation selector, the default, is unaffected. None of 0.7.0, 0.8.0,
0.8.2, 0.8.3, 0.9.0 and 0.10.0 changed the knockoff selector. 0.11.0 dropped a
ridge that had broken the identities behind the fixed-X guarantee. That moved
only the constructed design with `s_method="ci"`, by about one point of power.
