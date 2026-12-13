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
