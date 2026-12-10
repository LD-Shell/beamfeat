# Seven studies rerun on 0.8.3

0.8.3 asks less of an input column as a denominator: 1% of its range
between zero and its values, where 0.8.2 asked at least twice the spread of
its ten values nearest zero. Before the release, seven studies whose records
predate it were rerun on 0.8.3 and on 0.8.2 in the same way, and every
record was compared with the archived one. A change on 0.8.3 alone is
0.8.3's; a change on both came with an earlier release.

## What moved

- **On 0.8.3.** `three_settings/` printed other equations in 158 of its
  1,188 fits, and the `residual_slots` null study screened one false feature
  fewer. Their records, reports and the figures the documentation quotes
  from them are now 0.8.3's. Elsewhere 0.8.3 moved no figure the
  documentation quotes.
- **Before 0.8.3**, in studies made on 0.4.0 to 0.6.0: on centred inputs the
  stress test now recovers `x0*x1*x2` more often, and under the default
  parsimony setting the suites' worst fit loses 0.025 of R² rather than
  0.015. The guide and the benchmarks page give both releases' stress
  figures, and the guarantees page both cost figures. The rest agree with
  their archived runs within their standard errors.

## The comparison

Records were matched by cell (or design and setting) and replicate, and
compared on every field but the times and the version string.

| study | archived run | records | 0.8.2 against the archive | 0.8.3 against 0.8.2 |
| :-- | :-- | --: | :-- | :-- |
| `search_rows/` | 0.8.0 | 64 | the same | the same |
| `weak_terms_and_switches/` | 0.8.0 | 320 | the same | the same |
| `angles/` | 0.8.2 | 295 | the same | 9 differ |
| `search_stress/`, null study of `sin`, `cos` and `angle_columns` | 0.8.2.dev0 | 3,600 | the same | 23 differ |
| `search_stress/`, null study of `residual_slots` | 0.8.0.dev0 | 2,400 | the same | 25 differ |
| `three_settings/` | 0.7.0 | 1,188 | the same | 158 differ |
| `search_stress/`, the default grid | 0.6.0.dev0 | 5,700 | 4,150 differ | the same |
| `search_stress/`, `magnitude_slots=10` | 0.6.0.dev0 | 2,400 | 1,750 differ | the same |
| `search_stress/`, null study of magnitude slots | 0.6.0.dev0 | 2,400 | 322 differ | 14 differ |
| `parsimony_holdout/`, calibration | 0.6.0.dev0 | 32,000 | 5,136 differ | 3,347 differ |
| `parsimony_holdout/parsimony_alpha.py` | 0.6.0 | 3,000 | 129 differ | 91 differ |
| `parsimony_cost.py` | 0.4.0 | 616 | 196 differ | 4 differ |

In `parsimony_cost.py` a further 291 records differ from the archive only
by less than 1e-9 of a number.

## Where 0.8.3 changed records

**`three_settings/`.** 48 fits of 297 at the default, 32 with
`parsimony_alpha=0.05`, 45 with `input_test=True` and 33 with both. Its
`REPORT.md` and `PROVENANCE.md` give the rerun.

**The null studies of `search_stress/`.** Every changed record is on
`planted_shifted`, `y = x0*x1/x2` on inputs uniform on (0.5, 3). In the
`residual_slots` study one fit with the option (seed 148) no longer screens
a false feature, so the option adds one in 3 fits of 200 on that design
rather than 4: the share of fits with any false discovery is 0.015 rather
than 0.020, and the false discovery rate 0.0003 rather than 0.0004. Its
records in `search_stress/results/residual_slots/` are now 0.8.3's. In the
other two studies only printed formulas changed: no count of screened or
false features moved.

**`angles/`.** On four of the five California housing splits 0.8.3 printed
other equations, with held-out R² 0.6955, 0.6863, 0.6976 and 0.6618 against
0.6962, 0.6973, 0.6821 and 0.6828, the same whether or not latitude and
longitude were named, and with no `sin` or `cos`. The ninth record is a
draw of I.18.12 that neither release solved. Every table is unchanged; the
records are in `angles/results/records_0.8.3.jsonl`.

**`parsimony_holdout/`.** All of 0.8.3's changes are in the cells with a
proxy column, mostly in held-out R² and the conditional count of riders.
The pooled tables of both reruns agree with the archive's within their
standard errors (`results/<release>/calibration/tables.md`,
`results/<release>/parsimony_alpha/tables.md`). Against the archive, 0.8.3
differs in fewer records than 0.8.2: 2,481 against 5,136 in the
calibration.

**`parsimony_cost.py`.** Four fits of the suites; their mean ΔR² is
−0.0018 against 0.8.2's −0.0021.

## What moved before 0.8.3

**The stress grid at the default settings.** All 4,150 records that differ
from the archive are on centred inputs, and in each the search proposed
fewer candidates at depth 1: below the ceiling, p² fewer with p columns,
the reciprocal of each column and the quotient of each pair, which the
guard against denominators near zero has ruled out since 0.7.0. 96 fits
that missed the law now recover it, and none the other way; all are of
`x0*x1*x2`. With 20, 100 and 300 columns uniform on (-1, 1) it is recovered in 0.76,
0.22 and 0.12 of fits, against 0.54, 0.18 and 0.10; with a beam of 200, in
0.96 and 0.40 with 20 and 100 columns, against 0.96 and 0.26. `x0*x1` with
1,000 columns stays at 0.32, and every fit on shifted inputs recovers its
law.

**The grid with magnitude slots.** No cell's exact recovery changed; 0.88
on the crowded sum law is still the only one below 1.

**The null study of magnitude slots.** The share of fits with any false
discovery moved by one or two fits of 200 in six of its twelve rows: 0.015
to 0.020 on the four null designs with and without the option (0.015 to
0.025 in the archive), and on the planted `x0*x1*x2` 0.020 with the option
against 0.025 without (0.025 against 0.020).

**`parsimony_cost.py`.** The suites' mean ΔR² is −0.0021 on 0.8.2 and
−0.0018 on 0.8.3, against −0.0008, and their worst fit `threshold_step`,
−0.0251, against `friedman1`'s −0.0148. Of the other figures of the table in
`docs/guarantees.md` only the term ratios moved: 24.9, 26.4 and 30.4 times
against 25.0, 26.0 and 30.6. With fitted constants and magnitude slots off,
the end-to-end calibration selected a term in one of its 60 global-null
replicates at both settings (none in the archive). At the current defaults
it selects none, on 0.8.2 as on 0.8.3, with no false discovery and power
1.000, as the guarantees page says (`results/<release>/parsimony_cost_defaults/`).

## How it was run

- **Environments**: those of `release_comparison/` (`PROVENANCE.md` there):
  Python 3.12.3, numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1, pandas
  3.1.0, sympy 1.14.0, joblib 1.6.0; 0.8.2 from PyPI, and 0.8.3 as
  0.8.3.dev0, whose package matches the release wheel file for file but for
  its version string. `three_settings/` was rerun from the release wheel on
  an otherwise idle machine, for its times.
- **Options**: each study as its archived run made it. Studies made before
  fitted constants or magnitude slots were defaults ran with them off,
  through the scripts' own `--kwargs` or `--settings` or, where a script has
  none, as process defaults set by `search_stress/with_options.py`. The
  guard against quotients near zero has no switch, so studies made before
  0.7.0 were rerun with it.
- **Left out**: the settings that raise from 0.8, `conditional_0.3` and
  `conditional_0.5` of the calibration and `conditional_0.3` of
  `parsimony_alpha.py` (the conditional re-test after the forward step
  without `parsimony_alpha`); and `search_stress/suites.py`, which needs the
  downloaded datasets.
- **Machine**: 22 threads, all in use. The times in these records are not
  comparable with the archived runs'.

From the repository root, with `PY` the release's interpreter
(`benchmarks/release_comparison/venvs/<release>/bin/python`) and `OUT` a
results folder, one BLAS thread per process:

```bash
$PY benchmarks/search_stress/stress.py --workers 3 --setting archived \
    --kwargs '{"fitted_ops": [], "magnitude_slots": 0}' --out $OUT/stress_default
for filter in "--sizes 500 --noises 0.1" "--widths 300 --sizes 2000" \
              "--laws triple --dists unif,gauss --widths 20,100 --noises 0.01"; do
  $PY benchmarks/search_stress/stress.py --beams 50 $filter --workers 2 \
      --setting magnitude_slots=10 \
      --kwargs '{"fitted_ops": [], "magnitude_slots": 10}' --out $OUT/stress_slots
done
$PY benchmarks/search_stress/null.py --out $OUT/null_archived --settings \
    '{"fitted_ops=(),magnitude_slots=0": {"fitted_ops": [], "magnitude_slots": 0},
      "fitted_ops=(),magnitude_slots=10": {"fitted_ops": [], "magnitude_slots": 10}}'
$PY benchmarks/search_stress/null.py --out $OUT/null_residual \
    --settings '{"default": {}, "residual_slots=10": {"residual_slots": 10}}'
$PY benchmarks/search_stress/null.py --out $OUT/null_angles --settings '{"default": {},
    "sin_cos": {"unary_ops": ["log", "sqrt", "reciprocal", "square", "abs", "sin", "cos"]},
    "angle_columns=[0,1]": {"angle_columns": [0, 1]}}'
$PY benchmarks/rerun_0.8.3/calibration_archived.py --out $OUT/calibration
$PY benchmarks/rerun_0.8.3/parsimony_alpha_archived.py --out $OUT/parsimony_alpha
for study in calibration core feynman friedman; do
  BEAMFEAT_OPTIONS='{"fitted_ops": [], "magnitude_slots": 0}' \
      $PY benchmarks/search_stress/with_options.py benchmarks/parsimony_cost.py \
      --only $study --out $OUT/parsimony_cost/$study
done
$PY benchmarks/parsimony_cost.py --only calibration --out $OUT/parsimony_cost_defaults
```

Each script's `--tabulate` then rebuilds its tables. The run split the
grids and the null studies by design, and the calibration by cell, across
processes, which changes no record. `search_rows/run.py`,
`angles/run.py --version 0.8.3` and `three_settings/run.py` ran as their
`PROVENANCE.md` files say; `weak_terms_and_switches/run.py` ran with its
0.8.0 settings under each release's name, and `alternatives.py` as it is.

## Files

`results/<release>/<study>/` holds what the scripts wrote, without the
per-cell `parts/` files; JSON files over 50 KB are gzipped. The
`residual_slots` and `three_settings` records are in their own folders, and
0.8.3's `angles/` records beside 0.8.2's.
