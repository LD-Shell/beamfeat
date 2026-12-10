# Provenance

What this study ran, on what, and how to repeat it.

## beamfeat

0.9.0.dev0 at commit af22bd8, which is 0.8.4's code (a22a125, whose code is
c1a8836's) with the version string raised. It was installed from
`git archive` of the commit into `../release_comparison/venvs/0.9.0`, with
the release comparison's stack: Python 3.12, numpy 2.5.4, scipy 1.18.1,
scikit-learn 1.9.1, pandas 3.1.0, sympy 1.14.0, joblib 1.6.0. Nothing else
was modified.

## Run

On 2026-12-10, from 05:21 to 05:36 local time (UTC−6), as `README.md`'s
rerun block gives it: twelve harness jobs side by side, one BLAS thread
each, then `rescore.py fit 0.9.0` and `rescore.py combine`. That made 11,440
records, none with an error, and 1.57 hours of fitting. The harness's
settings for 0.9.0 are in `../release_comparison/harness.py`
(`CONFIGS["0.9.0"]`).

The records are the release comparison's
`results/<study>_0.9.0_<part>of<parts>.jsonl`; the data and splits are its
own (`../release_comparison/PROVENANCE.md`).

## Re-scored splits

Three splits leave held-out rows without a prediction (communities 0 and 2,
California housing 4). `rescore.py combine` scores every setting on the rows
all of them predict, from predictions saved per fit, which are not kept in
the repository. For 0.9.0 the saved predictions of the earlier releases
were copied in from the run that made them before combining. The 89 earlier
records of `results/rescore.json` are unchanged, and 24 were added for
0.9.0's eight settings.

## Checks

- The 50/50 default is 0.8.4: the same equation and score on 1,430 of 1,430
  items (`TABLES.md`, top).
- The harness refits the first item of each job without the search memo,
  and stops if the memo changed a fit. No job stopped.
- No fit fell back to same-data selection. The harness silences warnings,
  so this was checked from the row counts: the estimators fall back when
  either side of the split has fewer than 10 rows, and the smallest training
  set, riboflavin's 49 rows, gives 10 selection rows at 80/20.
- Cox's table was read in Vovk (2020), arXiv:2008.11474v1, Table 1. Cox's
  paper was opened at https://doi.org/10.1093/biomet/62.2.441 for its
  details and abstract; its full text is behind a subscription.

## Files

| file | what |
| :-- | :-- |
| `report.py` | each split against 50/50, `python -I -B report.py > TABLES.md` |
| `TABLES.md` | every design cell and real dataset, the other studies, and the criteria |
| `README.md` | what was measured and what it shows |
