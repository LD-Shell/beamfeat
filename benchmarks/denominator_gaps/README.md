# An input column as denominator: a margin of gaps, not of range

## Why

0.8.3 let an input column be a denominator when 0 lies at least 1% of its
range outside its values (`../denominator_guard/`), since an input column on
one side of 0 keeps its sign on new rows. That brought back V²/R, 1/n² and
the like, which 0.7.0's guard (twice the spread of the 10 values nearest 0)
ruled out on small samples. On 25 small PMLB datasets (part 2 below;
`../equation_default/wider/README.md`, last section) it changed 49 of
125 default fits against 0.8.2: it rescued planck and ideal_gas, but a
reciprocal of logP on leavitt, fitted on rows from 0.25 up, met a test row at
0.11 (R² 0.86 → −5.9 and 0.73 → −11.9), and on kepler's 4 training rows the
extra 1/a candidates raised the screen's correction until the law
`a^1.5` was no longer kept.

A column that keeps its sign can still come closer to 0 on a new row, and a
reciprocal grows without bound as it does. How much closer is set by how
thinly the values near 0 are spread: a new row falls below the lowest search
value by about one gap between the values there. 

## The rule

An input column on one side of 0 is a denominator when 0 lies at least

    max(1% of its range, 2 × the mean gap between its 10 values nearest 0)

from its values (all of them when there are fewer than 10). A new row one
gap beyond the search rows' extreme then at most doubles the reciprocal:
distance ≥ 2 × gap gives distance / (distance − gap) ≤ 2. The factor 2 is
fixed by that reading, not tuned. Computed denominators keep 0.7.0's margin.
0.7.0's rule for inputs is twice the spread of those 10 values, that is 18
mean gaps; 0.8.3's is the 1% floor alone.

## Criteria, fixed before the run (2026-12-13)

The rule replaces 0.8.3's in 0.9.0 only if, against 0.8.3's rule (0.9.0's
default before the change, whose records exist for every part):

1. **The laws stay.** The four laws of `TestInputColumnDenominators` are
   still found.
2. **25 small PMLB datasets, default, 5 splits each.** No dataset's median R²
   falls by more than 0.02, and kepler and leavitt come back to within 0.02
   of 0.8.2's.
3. **PMLB.** Over the 138 black-box datasets × 5 seeds, the median change in
   a dataset's mean test R² is no worse than −0.002 and no more datasets fall
   by more than 0.02 than rise by more than 0.02; on the 133 Feynman and
   Strogatz laws (noise 0 and 0.1, 3 seeds) an exact paired test does not
   reject equal solved rates, or the rule solves more.
4. **Release comparison, 1,430 items.** Stress laws exact, Feynman laws
   solved, junk-column equations and global-null fits printing a term are no
   worse; no real dataset falls by more than 0.005.

## Results (run 2026-12-13, 14:10 to 14:40)

the code of `v0.9.0` (this rule) in `../release_comparison/venvs/0.9.0-gaps`;
0.8.3's rule from 0.9.0's default before the change (4ab637b), and 0.8.2
from tag v0.8.2 on the same stack; part 2 was rerun with 0.8.2 and 0.8.3 as
released, which give the same fits. 1,430 + 125 + 1,488 fits with this rule,
none with an error. `TABLES.md` (`report.py`) has every table; `results/`
holds the small-dataset and PMLB records of all three rules.

Part 2's 25 datasets are PMLB's 13 first-principles datasets
(`first_principles_*`) and 12 black-box datasets; `small_sets.py` lists
them and fits each on 5 seeded 75/25 splits (`results/small_<rule>.jsonl`,
written with 0.8.2, 0.8.3 and this rule installed). The first-principles
splits are small: kepler has 4 training rows, bode 6, leavitt 19.

- **1, the laws: met.** All four found.
- **2, small datasets: not met.** Against 0.8.3: kepler −0.662 → 1.000 (`a^1.5`
  found again), hubble 0.455 → 0.581, cloud 0.766 → 0.823, absorption
  0.970 → 0.985, first-principles median 0.961 → 0.976; but
  visualizing_environmental falls 0.309 → 0.288 (−0.021, past the 0.02
  allowed), and leavitt stays at 0.666 (not back to 0.8.2's 0.862). On
  leavitt's 19 rows the values near 0 are dense enough that two gaps (about
  0.2) is less than the distance to 0 (0.25), and a test row at 0.11, 1.4
  gaps below, takes `1/logP²` up 5.5 times: two gaps bound a reciprocal's
  growth, not its square's.
- **3, PMLB: met.** 130 of 138 black-box datasets within 0.005; 2 up and
  2 down by more than 0.02 (pollution +0.079, hubble +0.032;
  first_principles_ideal_gas −0.140, from one seed of five, 0.996 → 0.36,
  where the volume may no longer divide; visualizing_environmental −0.020).
  The same laws solved at both noise levels.
- **4, release comparison: met.** 1,428 of 1,430 items unchanged: one
  communities split rose by 0.003 and one threshold_step split, synthetic,
  fell from 0.887 to 0.851. No measure the criterion names is worse.

## tecator

`tecator_rerun.py` runs `../denominator_guard/tecator.py`'s fits with the
installed beamfeat's own rule (`results/tecator_<rule>.jsonl`). Under 0.8.3's
rule it gives that study's records for 0.8.3 on all 20 fits. Under this rule
one fit changes, on second-derivative spectra: on the documented split,
averaged over five seeds, test RMSE 0.62 → 0.60, E1 1.87 → 1.72 (worst
2.46 both), E2 0.53 → 0.51; the raw-spectra fits and the random splits are
unchanged (R² 0.9949 on derivative spectra).

## Decision

Criterion 2 is not met. The rule ships in 0.9.0 all the same, by the owner's
decision of 2026-12-13, taken with these results in front of them: against
0.8.3 it fixes three of the four small datasets 0.8.3 broke (kepler's law is
found again) and is even elsewhere, and its two misses are a dataset just
past the line (visualizing_environmental −0.021) and one 0.8.3 left broken
(leavitt, unchanged). Its cost is one of 0.8.3's gains, ideal gas on one
PMLB seed of five. The factor 2 was not changed to rescue leavitt: that
would be tuning on the datasets that judge the rule. Leavitt fails through
the square of a reciprocal, a separate question.
