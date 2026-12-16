# Reproducing the single-fit study

Run from the repository root on Linux. Keep the adjacent archives and
the three earlier benchmark directories in place. The settings are
enumerated in [settings.py](settings.py). See the [comparison](PROTOCOL.md)
and [separate panel](HOLDOUT.md) plans for the estimands.

## Replay the recorded fits

The replay reads the two compressed records, checks paired inputs,
recomputes the independent shortlists, both finalist choices and all
charges, and compares repeated models with the earlier records. It
needs NumPy, pandas, scikit-learn and pytest. No estimator or raw data
are loaded.

```bash
b=benchmarks/single_fit
python "$b/compare_single.py"
python -m pytest -q "$b/test_single_report.py"
```

## Train from source

Use the pinned wrapper, Python 3.14 environment, dataset caches and
environment variables in the [paper reproduction guide](../paper_versions/REPRODUCE.md).
The separate real panels use R 4.3.3 with datasets, MASS 7.3-60.0.1,
boot 1.3-30 and nlme 3.1-164. [fresh.R](fresh.R) reads the requested
partition locally. No downloads are needed once the caches are ready.

Run the commands in a separate checkout to preserve the archived timings.
Set `SRBENCH`, `PANEL` and `HIGHDIM_DATA` before starting. The
0.9.1 snapshot is identical to the previous refit study. The v0.9.0
reference on the new datasets is trained separately.

```bash
set -euo pipefail
b=benchmarks/single_fit
work=$(mktemp -d)
export RUNS="$work/runs"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
unset FULL_N
mkdir -p "$work/090" "$work/091"
git archive v0.9.0 src | tar -x -C "$work/090"
git archive d0a741a src | tar -x -C "$work/091"
export PYTHONPATH="$work/091/src:$PWD/$b"
python -m pytest -q "$b/test_candidates.py"
python "$b/fresh.py" development --workers 4
python "$b/nominate.py" --shortlist
python "$b/fresh.py" validation --workers 4
python "$b/nominate.py"
cmp "$RUNS/nominations.json" "$b/nominations.json"
python "$b/fresh.py" final --workers 4
PYTHONPATH="$work/090/src:$PWD/$b" python "$b/fresh.py" final --workers 2
python "$b/fresh.py" controls --workers 4
python "$b/historical.py" wide --workers 4
python "$b/historical.py" srbench suite independent feynman --workers 4
python "$b/compare_single.py" --collect
python "$b/review_errors.py"
python -m pytest -q "$b"
```

The historical jobs can run in parallel with the new data stages.
No outcome from them enters the nomination code. Use the same
`RUNS` directory to resume an interrupted fit with matching sources.
Each independent worker takes a file lock for its split. A second
pool can use `--small-first` to start from the other end of the queue.
Adjust the number of workers to available memory. Use a fresh directory
for a different study.

The recorded run used concurrent pools with one numerical thread per
fit. Historical fits ran one at a time per worker. The independent
worker holds several models from one split to reuse the actual
finalists. Peak RSS includes imported libraries and shared data.
For independent data it describes the whole split, so it is only
reported in the archive. Different concurrency, task order and CPU
load change the timings. No speed measurement affects nomination.

## Files

- [Historical records](historical.json.gz) store each fresh single
  fit, formula, prediction digest and timing. [Independent records](independent.json.gz)
  also contain input hashes, training fold records, selected indices,
  final expressions and the [locked choices](nominations.json).
- [Individual splits](splits.csv) give errors, sizes, screening
  diagnostics, timings and changes from tuned v0.9.0 where available.
  `fit` is the winning model's CPU time in seconds and `total` also
  charges validation, scoring, necessary equation exports and other
  refits. Prediction time is per test batch in milliseconds.
- [Dataset summaries](datasets.csv) distinguish the mean over splits
  from the median. [Panel summaries](summary.csv) use `mean_r2` for
  mean split R² and `r2` for the median of dataset medians. The columns
  `nodes`, `terms`, `fit` and `total` use medians of dataset medians.
  `mean_dataset_r2` averages the dataset medians. The basic accuracy
  and CPU target flag does not check all adoption criteria.
- [Paired comparisons](contrasts.csv) change one setting at a time or
  compare a nominee with its incumbent. Positive ΔR² favours the
  candidate. The node and CPU ratios divide totals. The descriptive
  95% intervals use 10,000 whole-task bootstrap samples. Combined
  historical counts omit intervals because panels overlap.
- [Sensitivity](strata.csv) groups new synthetic results by training
  sample size, predictor count and contamination. [Controls](controls.csv)
  give the probability of any screened discovery and its Wilson interval.
  Only the pure-noise rows estimate global-null error. The tuned rows
  describe the winning screen after selection. They carry no automatic
  guarantee of FDR control for this adaptive procedure.
- [Wide](wide_errors.csv) and [independent](final_errors.csv) diagnostics
  cover every fixed fit with R² below −1 on those panels. The latter also
  includes both members of each nominee comparison with a loss over
  0.05 against its incumbent. The script verifies the refitted equation
  and prediction digest, finds the largest squared error and inspects
  the largest absolute term contribution on that row. It refits the
  coefficients after removing that term, then all terms sharing its
  closest divisor. Those two diagnostics use the test error to identify
  terms. Neither enters any selection, timing or reported model score.
- [Kepler screen](kepler_screen.csv) records the candidates, raw and
  adjusted p-values, and retained terms from rerunning all 15 fixed
  settings on all five Kepler splits. The sorted test indices make
  repeated test samples visible. These tiny fits have no formal error
  control claim.
