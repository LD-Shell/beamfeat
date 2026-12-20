# Reproducing the refit study

Run from the repository root. Keep the earlier archives in place.
The [paper results](../paper_versions/README.md) contain the 0.9.0
baseline and 0.9.1 training folds. The SRBench records also use the
[release comparison](../srbench_versions/README.md).

## Replay the saved decisions

Use NumPy, pandas and pytest. Replay needs neither estimators nor
raw datasets.

```bash
q=benchmarks/refit_size
python "$q/report_size.py"
python "$q/finalists.py"
python "$q/review_changes.py"
python -m pytest -q "$q/test_size_rules.py" "$q/test_report_size.py"
```

The report checks every frozen choice, recomputes eligibility from
the original validation folds, compares all previously selected
0.9.1 fits with their saved equations and predictions, and rebuilds
the paired tables. The [two-finalist check](FINALISTS.md) is a separate
replay with no new fits.

## Refit from the existing validation folds

Use the Linux environment, data locations and pinned wrapper from the
[paper reproduction guide](../paper_versions/REPRODUCE.md). Set
`SRBENCH`, `PANEL` and `HIGHDIM_DATA` as described there. The loaders
check source and row digests, validation alias maps, grid settings
and estimator seeds against the existing archives. A full rerun of
the validation stage is described in that guide.

Run in a separate checkout to preserve the reported timings. Choose
a worker count that fits in memory. The recorded run used two concurrent
process pools, ten workers for wide and seven for the remaining tasks.
Each worker handles one outer split and keeps all distinct eligible
models until selection. The worker's peak RSS in the archive includes
the full dataset registry and all those fits. It cannot be assigned
to any individual method.

```bash
set -euo pipefail
q=benchmarks/refit_size
work=$(mktemp -d)
git archive d0a741a src | tar -x -C "$work"
export PYTHONPATH="$work/src"
export RUNS="$work/runs"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
unset FULL_N
python -m pytest -q "$q/test_run_refits.py"
python "$q/run_refits.py" wide --workers 10 &
wide=$!
python "$q/run_refits.py" suite independent feynman srbench --workers 7
wait "$wide"
python "$q/report_size.py" --collect
python "$q/finalists.py"
python "$q/review_changes.py"
python -m pytest -q "$q"
```

Keep the same inputs and `RUNS` to resume an interrupted run.
Each worker writes a choice file before test prediction and checks
that a repeated decision matches. Collection requires 395 complete
records. It writes `results.json.gz` with selected predictions stored
as digests, their scores and diagnostics, and the unrounded equation
and timings for every refit. Scores are absent for unselected models.
The primary size is the node count in memory. Re-parsing the formula
text can change the expression tree.

## Reading the data

- [Splits](splits.csv) pairs each choice with tuned 0.9.0 on the same
  outer rows. The grid index is nominal. `fits` counts distinct inner
  fits and `refits` counts all full-training fits charged to the rule.
  `fit` and `wall` measure the chosen full fit only. `total` is
  `fold_cpu + refit_cpu`, equivalently `tune + fit`. The latter
  convention assigns the other refits to tuning. Prediction is in
  milliseconds per test batch. Training costs are CPU seconds.
- [Dataset results](datasets.csv) give five-draw medians in `r2`,
  means in `mean_r2`, standard deviations and minima.
  [Panel summaries](summary.csv) include medians of dataset medians,
  the mean over those medians and the mean over splits. Intervals in
  this table refer to mean paired changes against tuned 0.9.0.
- [Paired contrasts](changes.csv) change the rule while keeping the
  grid fixed. Positive R² changes favour the comparison. A node ratio
  below one means fewer total nodes. CPU ratios use the same order.
  `changed` counts unequal prediction digests. The two aggregate
  rows per contrast omit intervals because panels overlap.
- [Paper checks](outcomes.csv) reproduce the input recovery and
  physics checks on the first draw and across all five. See the
  [original definitions](../paper_versions/PROTOCOL.md).
- [Two finalists](finalists.csv) compares the cheaper rule with fold
  size. `available` counts nodes saved by the full comparison and
  `share` is blank when it saves none. [Split choices](two_splits.csv)
  give the selected primary winner and the cost of this replay.
- [Changed predictions](review.csv) traces the refit and fold winners
  where the prediction digests differ. `same_validation` means all
  settings in that grid had identical predictions within each fold.
  `all_constant` means no fold fit selected any terms. The two changes
  in R² use fold size as their common reference. This review follows
  scoring and plays no part in selection.
