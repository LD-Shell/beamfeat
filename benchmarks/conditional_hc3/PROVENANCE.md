# Provenance

What this study ran, on what, and how to repeat it.

## Question

The conditional re-test (`certify_test="conditional"`) of 0.8.3 rejected
too often when the variance of the errors depends on a term. 0.8.4
studentises its statistic with an HC3 standard error. The study measures
both statistics on the same cells, seeds and permutation budgets. It also
reruns the real data and designs the re-test touches, and times the
selector. The three conditions for adopting the statistic, in `README.md`,
were set before the runs.

## beamfeat

| run | beamfeat | environment |
| :-- | :-- | :-- |
| cells, 0.8.3 | 0.8.3 from PyPI | `../release_comparison/venvs/0.8.3` |
| cells, 0.8.4.dev0 | the 0.8.4 branch's working tree, installed editable; the HC3 change was committed as a6de7d8 at 22:51, during the run, and c1a8836's install reproduces the records (Checks) | the branch's own environment |
| cells, HC2 weights | commit c1a8836, from `git archive` | `../release_comparison/venvs/0.8.4` |
| `real_fallback.py`, `timing.py` | 0.8.3 from PyPI; c1a8836 | `venvs/0.8.3`; `venvs/0.8.4` |
| designs rerun | c1a8836, in a clean checkout of the commit | `venvs/0.8.4` |

Every environment has Python 3.12, numpy 2.5.4, scipy 1.18.1, scikit-learn
1.9.1, pandas 3.1.0, sympy 1.14.0 and joblib 1.6.0
(`../release_comparison/PROVENANCE.md`). One BLAS thread per process
throughout. `study.py --weights hc2` swaps `beamfeat.selection._hc3_weights`
for HC2's weights in each worker process; nothing else in beamfeat was
modified.

## Runs

On 2026-12-09, local time (UTC−6):

| run | when | workers | records |
| :-- | :-- | --: | :-- |
| cells, 0.8.3 | 20:53 to 21:14 | 6 | `results/cells_0.8.3.json`, `logs/cells_0.8.3.log` |
| cells, 0.8.4.dev0 | 22:42 to 23:00 | 14 | `results/cells_0.8.4.dev0.json`, `logs/cells_0.8.4.dev0.log` |
| designs rerun | 22:52 to 23:07 | 1 | `results/parsimony_alpha_0.8.4/` (its `summary.json` records the commit and stack) |
| cells, HC2 weights | 23:07 to 23:24 | 18 | `results/cells_0.8.4_hc2.json`, `logs/cells_0.8.4_hc2.log` |
| `real_fallback.py`, 0.8.3 then 0.8.4 | 23:19 to 23:24 | 4 | `results/real_fallback_<release>.jsonl`, `logs/real_fallback_<release>.log` |
| `timing.py`, two passes alternating the releases | 23:25 | 1 | `results/timing_<release>.json` (first pass), `results/timing_<release>_pass2.json` |

The runs overlapped one another and, until 23:02, the release comparison's
0.8.4 jobs, so the `seconds` in the cells' records are not timings. The
timing passes ran after every other job had finished. `README.md`'s range,
1.02 to 1.15, covers both: 1.02 to 1.11 in the first pass and 1.03 to 1.15
in the second. The designs rerun wrote to a scratch folder and
was copied here; its beamfeat path in `summary.json` is given relative to
the repository.

## Seeds

- Cells: each cell's 2,000 data sets come from
  `SeedSequence([20261209, 2, cell index]).spawn(2000)`, the seeds of the
  earlier study's conditional part, and each data set draws the selector's
  `random_state` from its own generator. The cells are indexed in the order
  `study.py`'s `cells()` lists them.
- `real_fallback.py`: the release comparison's items, splits and settings,
  through its `harness.py`.
- Designs: the archived run's 50 seeds a cell.

## Checks

- 0.8.3 against the earlier study's records of 0.8.2: all 138 cells equal in
  every measure (`report.py --holm`), as they should, since 0.8.3 did not
  change the test.
- The cells of 0.8.4.dev0 rerun on 2026-12-10 under c1a8836's install
  (`../release_comparison/venvs/0.8.4`), with 10 workers: all 138 cells
  equal the records in every field but `seconds`.
- `real_fallback.py`'s 220 fits printed the release comparison's equations,
  and their held-out scores equal its records (216 fits; the other 4, on
  communities, leave held-out rows without a prediction in both).
- The designs rerun gave 0.8.3's records in every cell and setting but one
  (`README.md`); the driver rebuilds 0.8.3's tables from its records exactly
  (`../rerun_0.8.3/REPORT.md`).

## Files

| file | what |
| :-- | :-- |
| `study.py` | the cells, under the installed release |
| `report.py` | the comparison of two runs, or with `--markdown` the README's tables |
| `real_fallback.py` | the real-data refits and the re-test's certified count |
| `timing.py` | the selector's time at six sizes |
| `results/cells_<run>.json` | one record per cell: rates with each correction, power, the first term's raw rejection rate |
| `results/real_fallback_<release>.jsonl` | one record per fit |
| `results/timing_<release>.json`, `results/timing_<release>_pass2.json` | median seconds at each size, two passes |
| `results/parsimony_alpha_0.8.4/` | the designs rerun: records, tables and the run's summary |
| `logs/` | the runs' output |
