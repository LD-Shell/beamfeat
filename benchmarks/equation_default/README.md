# input_test="equation" as the regression default?

`input_test="equation"` (`../equation_input_test/`) tests each column of the
equation the forward step chooses, given the rest of that equation, and
drops the screened terms with a column whose null the test fails to reject.
On its own study sets it cut terms with a column outside the law from 0.69
of the printed terms to 0.03 at signal-to-noise 1, and equations with a junk
column from 65% to 5%, while the held-out score fell on 3 of 11 real
regression datasets, by 0.011 at most, at 2.1 times the fit time. This
study asks whether it should be the default for regression in 0.9.0, on the
1,430 items of the release comparison's harness that every release passes.

The answer is no, here and in a wider check on all of PMLB's regression
datasets (`wider/`), so the option stays off by default.
0.8.4, named below, was not released: its changes ship in 0.9.0.

## Arms

All on 0.9.0.dev0 with 0.8.4's changes, `categorical_columns` and
`input_test="equation"` merged (`feature/0.9.0`), against the records of
0.8.4's code already in `../release_comparison/results/*_0.9.0_*`:

- `default_check`: the merged code at its default; it must give 0.8.4's
  equation and score on every item, or the comparison is void.
- `equation`: `input_test="equation"` against `default`.
- `alpha_equation`: `parsimony_alpha=0.05, input_test="equation"` against
  `parsimony_alpha`.

The option is for regression only, so classification items (breast_cancer)
are not run under the two equation arms and keep 0.8.4's fit.

## Criteria, fixed before the run (2026-12-13)

`input_test="equation"` becomes the regression default only if, at the
default setting, all of these hold:

1. **False discoveries fall.** Fewer junk-study equations use a junk column,
   and in the calibration designs no cell's marginal or conditional FDR rises
   by more than two standard errors.
2. **Power holds.** In no calibration cell does the power to print the
   generating term fall by more than two standard errors; the stress laws
   printed exactly and the Feynman laws solved are no fewer.
3. **The global null is no worse.** Fits printing a term on pure noise are
   no more than the default's, or an exact paired test does not reject equal
   rates.
4. **Real data costs little.** No real dataset's mean held-out score is worse
   by more than 0.015, the mean change over the real datasets is no worse
   than −0.005, and the synthetic suite's recovery is no lower.

These differ from `../split_fraction/`'s criteria in point 4, which there
allowed no real dataset worse by more than 0.005 and required more better
than worse. A test that removes terms is expected to cost some score where a
dropped term predicted; the question here is whether the score it costs is
small beside the false terms it removes. The thresholds of point 4 were set
knowing the study sets' worst fall (−0.011), and are stated here before any
record of this run exists. The verdict under the split study's stricter
point 4 is reported beside it.

`parsimony_alpha=0.05` with the option is reported, not judged.

## Verdict

Not every criterion is met at the default, so the default stays
`input_test=False` and `input_test="equation"` ships in 0.9.0 as an option
for regression. `TABLES.md` has every table; `report.py` writes it.

- **Met: false discoveries fall.** Junk-study equations with a junk column
  27 → 1 of 40. In every calibration cell with a law, the conditional FDR
  (terms using a column outside the law) falls by 0.21 to 0.75, and printed
  terms by up to three quarters. No FDR cell rises.
- **Not met: power holds.** One of the 16 cells with a law,
  `proxy_snr1_n300_k20`, prints the generating term less often:
  0.86 → 0.78, a change of −0.080 ± 0.039, just beyond two standard
  errors. Stress (180 of 180 exact) and Feynman (50 of 60 solved) are
  unchanged.
- **Met: the global null is no worse.** 2 → 2 of 200 fits print a term.
- **Not met: real data costs little.** tips falls by 0.022, beyond the 0.015
  allowed; the mean change over the 11 real datasets is −0.0047, within
  −0.005. Seven datasets are within 0.005, four worse by more, none better.

The merged default gives 0.8.4's equation and score on all 1,430 items.
With `parsimony_alpha=0.05` the power criterion is met and the real-data
one is not (eyedata falls by 0.064).

Both misses are narrow, and the thresholds were fixed before the run, so
they stand as written: the option removes most of the false terms at a
small, real cost in score on some data, which is a choice for the user and
not a default.

## The wider check

`wider/README.md` sets three more criteria before its run, on the same
merged code: black-box score on PMLB's 138 regression datasets, the 133
Feynman and Strogatz laws at two noise levels, and the medians of 25 small
datasets. The laws are all found as by the default, and the medians do not
move, but 20 of 138 datasets lose more than 0.02 of held-out R² (13
allowed), 16 of them with fewer than 200 training rows, and on 10,000 rows
the fit runs up to 24 times slower with no gain in score. The default stays
`input_test=False`.

## Provenance

Run on 2026-12-13, 11:17 to 11:26 local time (UTC−6). The code is
feature/0.9.0 at 8b4163d, installed from `git archive` into
`../release_comparison/venvs/0.9.0-merged` with the release comparison's
stack (Python 3.12.3, numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1,
pandas 3.1.0, sympy 1.14.0, joblib 1.6.0). From `../release_comparison/`,
with one BLAS thread per job and the split study's twelve jobs:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export CONFIGS=default_check,equation,alpha_equation   # the settings this code ran; the harness has others under 0.9.0
xargs -P 12 -L 1 sh -c 'venvs/0.9.0-merged/bin/python -I harness.py --version 0.9.0 --study $0 --part $1 --configs $CONFIGS' < jobs.txt
venvs/0.9.0-merged/bin/python -I rescore.py fit 0.9.0 $CONFIGS
venvs/0.9.0/bin/python -I rescore.py combine
cd ../equation_default && python -I -B report.py > TABLES.md
```

`jobs.txt` is the split study's (`../split_fraction/README.md`). 4,290
records were written, none with an error; `rescore.py fit` added only the
three new arms (the other settings' saved predictions were reused), and no
earlier score in `rescore.json` changed.
