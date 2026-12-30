# Provenance

What the release comparison ran, on what, what was added after the first
run and why, and what a rerun reproduces. Read it before citing a figure
from `REPORT.md` or `TABLES.md`.

## Releases and environment

| release | source |
| :-- | :-- |
| 0.4.2 | the release the TMLR paper describes, from its tag |
| 0.5.0 | from its tag |
| 0.6.0 | from its tag |
| 0.6.1 | its release branch: the studies ran before the input_test memory fix and the rest after it, which changes no fit |
| 0.7.0 | its release branch, from the commit that keeps a denominator's pole margin in the search, the last change to fits; later commits change documentation only |
| 0.8.0 | its branch as 0.8.0.dev0, from commit e1a2839, which has the code of the release (later commits change documentation and benchmarks only); the first part of the run used 6c1ccad, whose only difference is that the residual slots were on by default (see below); the fifth timing pass used the PyPI release |
| 0.8.2 | its branch as 0.8.2.dev0, from commit f7410e3, which has the code of the release (later commits change documentation, comments and benchmarks only) |
| 0.8.3 | its branch as 0.8.3.dev0, from commit ac7caad, which has the code of the release (later commits change documentation and benchmarks only); the sixth timing pass used 0.8.2 from PyPI; the re-test settings, added later, used 0.8.3 from PyPI |
| 0.9.0 | its branch as 0.9.0.dev0, with the code of the release, tag `v0.9.0` (later commits changed comments, documentation and benchmarks only), in `venvs/0.9.0-gaps`; its records have the settings `gaps`, its default, and `gaps_whole_conditional` and `gaps_alpha_conditional`, its re-test; the seventh timing pass used 0.8.3 from PyPI |
| 0.10.0 | its branch as 0.10.0.dev0, from commit 1293707, which has the code of the release (later commits change documentation, benchmarks and the version string only), in `venvs/0.10.0`; its records have `default`, `size_light` (`node_penalty=0.0001, beam_penalty=0.002`) and `frequency` (`sin_scaled`, `cos_scaled` in `fitted_ops`); the eighth timing pass used 0.9.0 from `venvs/0.9.0-gaps` |
| 0.11.0 | its branch, from commit e1139b1, in `venvs/0.11.0`; its records have `default`, `no_exact_form` (`exact_form=False`) and `exact_tested` (`input_test="equation"`). The ninth timing pass ran on it beside 0.10.0 from PyPI |

Each release has its own environment with the same stack: Python 3.12,
numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1, pandas 3.1.0, sympy 1.14.0.
The run installed each tag's `src/` into its environment; the PyPI wheels are
built from the same tags. To rerun:

```bash
cd benchmarks/release_comparison
for v in 0.4.2 0.5.0 0.6.0 0.6.1; do
  uv venv --python 3.12 venvs/$v
  uv pip install --python venvs/$v "beamfeat==$v" numpy==2.5.4 scipy==1.18.1 \
    scikit-learn==1.9.1 pandas==3.1.0 sympy==1.14.0
done
uv venv --python 3.12 venvs/0.7.0
uv pip install --python venvs/0.7.0 "beamfeat==0.7.0" numpy==2.5.4 scipy==1.18.1 \
  scikit-learn==1.9.1 pandas==3.1.0 sympy==1.14.0
uv venv --python 3.12 venvs/0.8.0
uv pip install --python venvs/0.8.0 "beamfeat==0.8.0" numpy==2.5.4 scipy==1.18.1 \
  scikit-learn==1.9.1 pandas==3.1.0 sympy==1.14.0 joblib==1.6.0
for v in 0.8.2 0.8.3; do
  uv venv --python 3.12 venvs/$v
  uv pip install --python venvs/$v "beamfeat==$v" numpy==2.5.4 scipy==1.18.1 \
    scikit-learn==1.9.1 pandas==3.1.0 sympy==1.14.0 joblib==1.6.0
done
uv venv --python 3.12 venvs/0.9.0-gaps
uv pip install --python venvs/0.9.0-gaps "beamfeat==0.9.0" numpy==2.5.4 scipy==1.18.1 \
  scikit-learn==1.9.1 pandas==3.1.0 sympy==1.14.0 joblib==1.6.0
uv venv --python 3.12 venvs/0.10.0
uv pip install --python venvs/0.10.0 "beamfeat==0.10.0" numpy==2.5.4 scipy==1.18.1 \
  scikit-learn==1.9.1 pandas==3.1.0 sympy==1.14.0 joblib==1.6.0 mpmath==1.3.0
uv venv --python 3.12 venvs/0.11.0
uv pip install --python venvs/0.11.0 "beamfeat==0.11.0" numpy==2.5.4 scipy==1.18.1 \
  scikit-learn==1.9.1 pandas==3.1.0 sympy==1.14.0 joblib==1.6.0 mpmath==1.3.0
./run_all.sh
```

Machine: Linux, 22 cores, 15 GB of memory, one BLAS thread per process.

## What is measured

| study | items | measures |
| :-- | :-- | :-- |
| `designs` | the 20 cells of `benchmarks/parsimony_holdout/` (null, planted and proxy designs; n = 300, 1,000), 50 seeds, q = 0.1 | terms printed, marginal and conditional false-discovery proportions, power to print the generating term, R² on 2,000 held-out rows |
| `stress` | the laws of `benchmarks/search_stress/` (`x0*x1`, `x0*x1*x2`, `x0*x1 + x2`) x three input distributions x p = 20, 100; 500 rows, 10% noise, 10 seeds | exact recovery (the Feynman panel's criterion), distractor-only terms, R² against the noiseless law |
| `feynman` | the 12 laws of `benchmarks/feynman_panel.py`, its draw and four more by its recipe; depth 3, beam 40 | solved (held-out R² > 0.999), exact form |
| `suite` | the 25 datasets of `benchmarks/run_benchmarks.py` (18 synthetic, 7 real), 5 splits, 70/30 | held-out R² (accuracy for breast_cancer), terms, recovery and false-feature rate where the formula is known |
| `highdim` | communities, superconduct (5,000 rows), tecator, eyedata, riboflavin, 5 splits, 70/30 | held-out R², terms |
| `junk` | `y = x0*x1` + 25% noise among 10 junk columns, independent or one correlated 0.82 with `x1`, 20 seeds | equations with a junk column inside a term |
| `knockoff` | the designs of `benchmarks/knockoff_s_method.py`, fixed-X, offsets 0 and 1, 50 trials (0.4.2 to 0.6.1, and 0.11.0) | selector-level FDR and power |
| perf | 8 items, one per study and three large ones, 3 repetitions | wall time, CPU time and peak memory of the fit alone |

Settings: every release at its defaults; 0.6.0 with `fitted_ops=()`,
`magnitude_slots=10`, `input_test=True`, the conditional re-test
(`parsimony_holdout=0.3, certify_test="conditional"`) and
`selection_correction="bh"`; 0.6.1 with `parsimony_alpha=0.05`, alone and with
`input_test=True`; 0.7.0 with `magnitude_slots=0`, `parsimony_alpha=0.05`, and
the conditional re-test alone and with `parsimony_alpha=0.05`; 0.8.0 with
`residual_slots=10`, alone and with `parsimony_alpha=0.05`, with `sign` among
the unary operators, and with `sign_shift` among the fitted ones; 0.8.2
with `sin` and `cos` among the unary operators; 0.8.3 at its default,
since it adds no option; and 0.9.0 at its default and, beside 0.8.3, with
the conditional re-test whose statistic it changes: re-testing the whole
screened set (`parsimony=None`) and with `parsimony_alpha=0.05`, both with
`parsimony_holdout=0.3, certify_test="conditional"`; 0.10.0 at its
default, with `size_light` (`node_penalty=0.0001, beam_penalty=0.002`) and
with `frequency` (`sin_scaled`, `cos_scaled` added to `fitted_ops`); and
0.11.0 at its default, with `no_exact_form` (`exact_form=False`) and with
`exact_tested` (`input_test="equation"`). 0.9.0's options,
`categorical_columns` and `input_test="equation"`, have their own studies
(`benchmarks/categorical_columns/`, `benchmarks/equation_default/`), as do
0.10.0's `domain_report`, `extrapolation` policies and equation factoring
(`benchmarks/domain_stability/`, `benchmarks/operating_bounds/`,
`benchmarks/symbolic_simplification/`). A positive
`magnitude_slots`, the conditional re-test, the residual slots,
`node_penalty`/`beam_penalty` and `exact_form` are regression only, so
breast_cancer has no entry for them.

## Procedure

`harness.py` runs one (release, study, part) job in the release's
environment. The data come from the repository's benchmark scripts, which
import beamfeat only inside functions, so every release reads the same rows,
splits and seeds. Within an item every setting is fitted on the same data.
Settings that leave the beam search unchanged reuse it through a memo on
`BeamSearch.run`, keyed by its inputs. The first item of every job was
refitted without the memo and matched it in every case. Records are written
one fit at a time, so a stopped job resumes at its next fit.

Each job stops itself if its memory passes 3 GB, recording the fit that was
running, and at most three jobs ran at once. The speed and memory pass runs
every fit in a fresh process, one at a time, settings interleaved and their
order rotated between repetitions. The peak-RSS counter is reset after the
data are loaded.

## Added after the first run, and why

- **0.6.0 `input_test` on California housing** passed 7 GB on every split
  and is recorded as stopped. The cause, a reference cycle in the input test's
  expression evaluation, is fixed in 0.6.1 (CHANGELOG, 0.6.1, Fixed). The fix
  changes no fit: diabetes and friedman1 refitted with it matched the 0.6.0
  records term for term. The 0.6.1 run of the same test (setting
  `input_test` under 0.6.1) stands in for 0.6.0 on California, marked † in
  the tables.
- **Held-out rows without a prediction.** On three splits (communities 0 and
  2, California 4) some fitted expression is undefined on one or two
  held-out rows. From 0.5.0 on, those rows are predicted as NaN and `score`
  refuses. `rescore.py` refits every setting on those splits and scores all of
  them on the rows every setting predicts. 0.4.2 replaces a formula that fails
  on any row with zeros on every row (fixed in 0.5.0, CHANGELOG), which is
  what its scores on those splits show. The re-score later gained 0.8.3's
  two re-test settings and three settings each of 0.8.4 and 0.9.0 (below).
  Re-testing the whole screened set leaves one row of communities 0 and two
  of communities 2 without a prediction, rows the earlier settings already
  left out, so none of the 74 earlier re-scored records moved.
- **0.4.2** was added after the main run, with the same harness and data, at
  its defaults. It was timed in a second pass, alternating with 0.5.0 by the
  same protocol; its time and memory ratios are taken against that pass's
  0.5.0.
- **0.7.0** was added with its changes, with the same harness and data: its
  default and the four settings above, on a frozen install of the branch,
  run again after the denominator guard joined the release. It was timed in
  a third pass, alternating with 0.6.1 by the same protocol, with the
  magnitude slots on and off; its ratios to 0.5.0 are chained through that
  pass's 0.6.1, which ran 7 to 12% slower than in the main pass, so its
  seconds in REPORT.md are scaled by that ratio item by item. 0.7.0 predicts
  every held-out row of the three re-scored splits, so it adds none to the
  rows the other releases left out. Its formulas bracket a divisor spelled
  `1/(...)`, which earlier releases print without; `report.py` compares
  formulas without brackets.
- **0.8.0** was added with the same harness and data, on a frozen install of
  its branch. The run began with the residual slots on by default (commit
  6c1ccad); they did no better than 0.7.0's default, so they were turned off
  by default (e1a2839), which changes nothing else. That run's records were
  kept under the names of the settings they are: its default as
  `residual_slots`, its `parsimony_alpha` as `residual_alpha`, and its
  setting with the slots off as the default; its `sign` setting, which had
  the slots on, was dropped and run again with e1a2839, as was `sign_shift`.
  The slots' default then was `"auto"`, 10 for regression and none for a
  classifier, so that run's breast_cancer fits under the two residual names
  had no slots; those ten records were replaced by the entry `harness.py`
  writes for a regression-only setting on a classifier.
  Refitted with e1a2839, sampled records of the default and of
  `residual_slots` (diabetes, friedman1, a stress law) matched exactly. The
  0.8.0 default gives 0.7.0's records on all 1,430 items. It was timed in a
  fourth pass, alternating with 0.7.0 by the same protocol, at its default
  and with the residual slots on, on a machine then busy with other work and
  about twice as slow as in the third pass; its seconds in REPORT.md are
  0.7.0's scaled seconds times its ratio to 0.7.0 in that pass.
- **0.8.2** was added with the same harness and data, on a frozen install of
  its branch at commit f7410e3: its default, and the setting with `sin` and
  `cos` among the unary operators. The 0.8.2 default gives 0.8.0's records
  on all 1,430 items, and it predicts every held-out row of the three
  re-scored splits, so it adds none to the rows the other releases left out.
  It was timed in a fifth pass, alternating with 0.8.0 (installed from PyPI)
  by the same protocol, at its default and with `sin` and `cos`; its seconds
  in REPORT.md are 0.8.0's there times its ratio to 0.8.0 in that pass, and
  its memory is that pass's. `angle_columns` names columns dataset by
  dataset, so it is measured in a study of its own, `benchmarks/angles/`.
- **0.8.3** was added with the same harness and data, on a frozen install of
  its branch at commit ac7caad, at its default. It gives 0.8.2's records on
  1,308 of 1,430 items; the other 122 are the items on which
  `benchmarks/denominator_guard/` found the narrower rule for input-column
  denominators changes the fit, and on all 1,430 items 0.8.3 gives that
  study's records for the rule, equation and held-out score. It predicts
  every held-out row of the three re-scored splits, so it adds none to the
  rows the other releases left out. It was timed in a sixth pass,
  alternating with 0.8.2 (installed from PyPI) by the same protocol, in
  which 0.8.2 ran 3 to 9% faster than in the fifth pass; its seconds in
  REPORT.md are 0.8.2's there times its ratio to 0.8.2 in that pass, and its
  memory is that pass's. The knockoff selector is unchanged, so 0.8.3 was not
  run on the knockoff designs.
- **0.8.4**, planned as a release and then folded into 0.9.0, was added
  with the same harness and data, on a frozen install of its branch at
  commit c1a8836 (`venvs/0.8.4`): its default, and the two re-test
  settings above, which were also run on 0.8.3 from PyPI. Its records stay
  in `results/*_0.8.4_*` and `results/perf_084.jsonl`; the tables show
  0.9.0 instead, whose code has 0.8.4's changes. The 0.8.4 default gave
  0.8.3's records on all 1,430 items.
- **0.9.0** was added the same way, on a frozen install of its branch
  with the code of `v0.9.0` (`venvs/0.9.0-gaps`), at its default and the two re-test
  settings, run with `--configs` so that no earlier setting was refitted.
  Its default gives 0.8.3's records on 1,428 of 1,430 items; the two others
  are fits whose search met an input column as a denominator, which 0.9.0
  keeps two mean gaps from zero (`../denominator_gaps/`). With
  `parsimony_alpha` its re-test gives 0.8.4's records on every item, and
  re-testing the whole screened set on 1,426 (the others are threshold_step
  and communities splits whose search changed); its re-scored
  predictions add nothing to the rows the earlier settings left out. It
  was timed in a seventh pass, alternating with 0.8.3 (installed from
  PyPI) by the same protocol, at its default and with the re-test and
  `parsimony_alpha`. Its seconds in REPORT.md are 0.8.3's there times its
  ratio to 0.8.3 in that pass, and its memory is that pass's. The knockoff
  selector is unchanged, so 0.9.0 was not run on the knockoff designs.
- **0.10.0** was added the same way, on a frozen install of its branch at
  commit 1293707 (`venvs/0.10.0`), at its default, `size_light` and
  `frequency`. Its default gives 0.9.0's records on all 1,430 items. On the
  three re-scored splits, its default predicts every held-out row identically
  to 0.9.0's default; `frequency` leaves one row of communities 0 and
  `size_light` leaves two rows of communities 2 without a prediction, rows
  already excluded by earlier settings, so none of the earlier re-scored
  records moved. It was timed in an eighth pass, alternating with 0.9.0
  (`venvs/0.9.0-gaps`) by the same protocol, at its default, `size_light` and
  `frequency`. Its seconds in REPORT.md are 0.9.0's there times its ratio to
  0.9.0 in that pass, and its memory is that pass's. The knockoff selector is
  unchanged, so 0.10.0 was not run on the knockoff designs.
- **0.11.0** was added the same way, on a frozen install of its branch
  (`venvs/0.11.0`), at its default, `no_exact_form` and
  `exact_tested`. `no_exact_form` gives 0.10.0's records on 1,424 of the 1,425
  regression items, and the default does on the 5 of breast_cancer. All 4,280
  fits (the two settings for regression skip breast_cancer) were repeated on commit e1139b1, after the relevant inputs were tried
  first (`../exact_form/relevant_inputs/`): these are the records kept.
  `no_exact_form` was the same on every item, the default changed on 23 and
  `exact_tested` on 78. `exact_tested` leaves one held-out row of communities 0
  without a prediction, a row already excluded by earlier settings, so none of
  the earlier re-scored records moved. The fits were repeated on commit 841bd6f,
  whose forward step no longer loses a term to its units: penguins 1 changed in
  all three settings and mpg 4 in `exact_tested`, and those four records are of
  that commit. From commit b8007a1 on, a tie between the whole equation and the
  search's keeps the search's, where rounding used to choose. All 2,860 fits of
  the default and `exact_tested` were repeated on it: 70 print the same law in
  its other form, and those records were replaced. No table changed. Up to
  seven jobs ran at once. It was timed in a ninth pass, alternating with 0.10.0
  by the same protocol, on a core of its own while `../speed_by_dataset/`
  ran on five others. Its knockoff selector has no ridge in the fixed-X
  construction any more, so the knockoff designs were run again.
- **Other 0.9.0.dev0 records** (`results/*_0.9.0_*`, the settings not named
  `gaps`) are not the release's: they are the split study's, 0.8.4's code
  with the training rows split between the search and the screen at 30/70
  to 80/20 (`../split_fraction/PROVENANCE.md`), and the study of
  `input_test="equation"` as the default (`../equation_default/`).
- **The shipped scripts.** The run used frozen copies of the four benchmark
  scripts above, identical to the repository's files. The shipped `harness.py`
  imports the repository's files instead. Refitted with it, 30 sampled 0.6.1
  fits, 58 for 0.6.0 and 10 for 0.5.0 matched their records exactly.

## Data

The high-dimensional datasets are the repository's copies in
`benchmarks/additional_experiments/data/`. The seaborn datasets (mpg,
diamonds, penguins, tips) are fetched into `benchmarks/data/`, as
`run_benchmarks.py` does. The run used these files (first 16 hex digits of
SHA-256):

| file | sha256 |
| :-- | :-- |
| data/diamonds.csv | 0e7164799468299f |
| data/mpg.csv | c14b8b855ea7ee86 |
| data/penguins.csv | 92da526b754b0a95 |
| data/tips.csv | 22415aaf1e56e675 |
| additional_experiments/data/communities_crime_numeric.csv | ba448939aa714824 |
| additional_experiments/data/superconductivity.csv | 66999cfe1fcaaa97 |
| additional_experiments/data/tecator.csv | f73e2b09675e82a0 |
| additional_experiments/data/eyedata.csv | 4ec902530333ca58 |
| additional_experiments/data/riboflavin.csv | 25856a332be05b22 |

## Against the paper's numbers

This comparison runs every release at its defaults over five splits, so its
figures are not the paper's. `benchmarks/run_benchmarks.py`, for example,
uses a beam of 40 and one split, where the default beam is 50. To check 0.4.2
against the paper-era archive, `archive_check.py` refits it with each
script's own settings:

- **Feynman panel**: all 12 laws reproduce `benchmarks/feynman_results.json`
  exactly (10 solved, 8 in exact form).
- **`run_benchmarks.py`**: 19 of 25 datasets reproduce `benchmarks/results.csv`
  and `results_real.csv` exactly: the 12 core synthetic problems and the 7 real
  datasets. The 6 robustness datasets print the same number of terms. Five
  are within 0.003 of R², and threshold_step is 0.843 against the archived
  0.808, the figure the paper quotes. That archive was regenerated under
  0.3.0, as the archived riboflavin run was (docs, Benchmarks, Reading the
  paper today). This run cannot tell whether the release or the software
  environment causes the difference.

## What a rerun reproduces

With the same releases and stack, the fits: every setting is seeded. A
different numpy, scipy or BLAS can change fits that are close to ties, most
often on riboflavin (49 training rows, 4,088 columns), where 0.4.2 and 0.5.0
already differ for that reason. Timings depend on the machine; the ratios
between releases carry over better than the seconds.

## Files

| file | what |
| :-- | :-- |
| `harness.py` | data, settings and measures; one job per call |
| `perf.py` | the speed and memory pass |
| `rescore.py` | scoring on common rows where some rows have no prediction |
| `report.py` | the tables, `python report.py > TABLES.md` |
| `archive_check.py` | 0.4.2 against the paper-era archive, with each script's own settings |
| `run_all.sh` | the whole run |
| `results/<study>.jsonl.gz`, `results/<study>_<release>_<part>.jsonl` | one record per fit: release, setting, item, measures, printed formulas; the first run's records, and those of each release added since, one file per job |
| `results/knockoff_<release>.json` | selector-level trials |
| `results/perf.jsonl`, `results/perf_042.jsonl`, `results/perf_070.jsonl`, `results/perf_080.jsonl`, `results/perf_082.jsonl`, `results/perf_083.jsonl`, `results/perf_090.jsonl`, `results/perf_0100.jsonl`, `results/perf_0110.jsonl` | the nine speed and memory passes |
| `results/rescore.json` | the re-scored splits |
| `REPORT.md` | what the results say |
| `TABLES.md` | every table |
