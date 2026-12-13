# Provenance

What this study ran, on what, and how to repeat it.

## Question

0.8.3 raises `ExtrapolationWarning` when a new row takes a feature more than
one width of its training range beyond it. On tips, a feature that divides
by an input column went 0.56 widths beyond its range on a row whose
prediction was far off, and nothing was raised (`README.md`). The study asks
which rows a warning should flag, with four candidate rules and the way to
choose among them fixed in `study.py`'s docstring before the fits were run.

## beamfeat

beamfeat 0.8.3 from PyPI, in the release comparison's environment for it
(`../release_comparison/venvs/0.8.3`): Python 3.12, numpy 2.5.4, scipy
1.18.1, scikit-learn 1.9.1, pandas 3.1.0, sympy 1.14.0, joblib 1.6.0
(`../release_comparison/PROVENANCE.md`). Nothing in beamfeat was modified.
`study.py` evaluates the fitted features on the held-out rows through the
estimator's `_apply` and reads their training ranges from `feature_ranges_`;
the rules are computed from those, not from the warning itself.

## Data

The release comparison's items, loaded by its `harness.py` (`load_item`), so
with its rows, 70/30 splits and estimator settings: the suite's datasets but
breast_cancer, which is classification, and the five high-dimensional
datasets, 5 splits each, at the default and at `parsimony_alpha=0.05`. That
is 290 fits and 118,660 held-out rows. `benchmarks/data/` must be fetched
first, as `run_benchmarks.py` does.

## Run

2026-12-09, in a checkout of commit 48509c9 (main after 0.8.3) with this folder added:
six workers, one BLAS thread each, 290 fits, none raised, under two minutes
(`logs/study_0.8.3.log`). Since the run, `study.py` has gained only the line
on the gzipped results. The records were gzipped after the run, as
`results/fits_0.8.3.jsonl.gz`.

## Checks

`check_warning.py` refits the 290 fits under an installed release and
compares, fit by fit, the rows its warning reports with the rows rule (b)
flags in the records, rows with an undefined feature included, as the warning
counts them (`logs/check_warning.log`). Under 0.8.4, from commit c1a8836 (the
release comparison's `venvs/0.8.4`), every fit printed its recorded
equation, and the warning's count equalled rule (b)'s in all 290: 13 rows.
Under 0.8.3, as a control, it equalled it in 283; the other 7 are the fits
where rule (b) flags a row that one width does not (6 rows warned against
13).

## Rerun

From this folder:

```bash
../release_comparison/venvs/0.8.3/bin/python -I -B study.py --out results/fits_0.8.3.jsonl --workers 6
gzip -9 -n results/fits_0.8.3.jsonl
python -I -B report.py results/fits_0.8.3.jsonl.gz
../release_comparison/venvs/0.8.4/bin/python -I -B check_warning.py results/fits_0.8.3.jsonl.gz
```
