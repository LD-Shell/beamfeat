# Reproducing the growth study

Run these commands at the repository root on Linux. The estimator at
`08a9019` includes the prediction repair. The earlier one at `830e39b`
supplies the comparison for the overflow test. The [plan](PROTOCOL.md)
and [secondary analysis](SECONDARY.md) describe the experimental rules.

## Replay from saved fits

Use the [release environment](../srbench_versions/REPRODUCE.md) with
Python 3.14.7, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2, scikit-learn
1.10.0, SymPy 1.14.0, the Beamfeat display dependencies and pytest.
Keep the [single-fit records](../single_fit/) in place. The following
steps require no downloads, dataset caches or R installation.

```bash
set -euo pipefail
b=benchmarks/composite_growth
work=$(mktemp -d)
mkdir -p "$work/before" "$work/after"
git archive 830e39b src | tar -x -C "$work/before"
git archive 08a9019 src tests | tar -x -C "$work/after"
export PYTHONPATH="$work/after/src:$PWD/$b"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
export RUNS="$work/runs"
unset FULL_N
python "$b/report_growth.py"
python "$b/review_growth.py" --boxes-only
python -m pytest -q "$b/test_growth.py"
python -m pytest -q --rootdir "$work/after" "$work/after/tests/test_regression_overflow.py"
```

The overflow tests come from the same revision as the estimator, since later
releases add to them. The report reads [results.json.gz](results.json.gz), checks all 867 fit
identities, the paired inputs and the deletion decisions, and writes
the six tables below. It needs no raw observations. The box examples
refit five artificial equations. The tests check the saved supplementary
counts against both the split table and the individual policy records.

| File | Contents |
| :-- | :-- |
| [scores.csv](scores.csv) | One row per fit, test view and rule, including the paired change and prediction digest |
| [summary.csv](summary.csv) | Per panel, view, setting and rule, with pooled rows labelled `all` |
| [datasets.csv](datasets.csv) | The same measures grouped by individual law or dataset |
| [flags.csv](flags.csv) | Alarm counts against the original model by split and detector |
| [detectors.csv](detectors.csv) | Hits, misses, false alarms, recall and precision |
| [traces.csv](traces.csv) | Explanations for flagged rows from earlier failures, computed without test labels |

Read the CSVs with `keep_default_na=False, na_values=[""]` in pandas
to keep the panel named `null`. The archive retains unrounded values
and expression strings. Tables use 13 significant digits. Group by
`panel, dataset, seed, setting, view` for paired comparisons. The seed
column is a repeat index. The archive contains the actual random state
and input fingerprints. Prediction fingerprints are the first 24 hex
digits of SHA-256 on the contiguous scored array.

## Train again

Use a separate checkout to preserve the recorded CPU times. Start
with the same environment and a fresh `RUNS` directory as above.
The [samples](samples.py) use NumPy generators with fixed streams.
The six new real panels use R 4.3.3, MASS 7.3-60.0.1 and boot 1.3-30.
[real.R](real.R) records the columns, their order and the responses.
The historical repeats also use the datasets and nlme packages
listed in the [single-fit guide](../single_fit/REPRODUCE.md). Set
`SRBENCH`, `PANEL` and `HIGHDIM_DATA` according to the
[paper guide](../paper_versions/REPRODUCE.md) for the wide repeats.

```bash
python "$b/run_growth.py" mechanism synthetic real null --workers 3
python "$b/run_growth.py" prior wide --workers 2
python "$b/report_growth.py" --collect
python "$b/review_growth.py"
python "$b/attribute_growth.py" --workers 3
python -m pytest -q "$b/test_growth.py"
```

The first command can run on its own. Collection expects all six
panels. Workers write complete files atomically and skip existing
files. Reuse a directory only with the same inputs and sources.
Each fit uses one numerical thread. Worker scheduling, machine load
and library versions affect timings. The historical tasks check the
unrounded formula, prediction digest and R² against the previous
records. The main run checks the original predictions against
`BeamFeatRegressor.predict` and verifies that the fitted terms and
selection report did not change.

Two further checks use held-out labels only to analyse errors after the
rules were fixed. They also work with the committed archive and the new
real data alone.

- [review_growth.py](review_growth.py) writes [boxes.json](boxes.json)
  and [worst.csv](worst.csv). For each new panel, setting and view it
  audits the lowest R² and most severe errors by count. Ties use the
  first row. A split can satisfy both criteria. It verifies the original
  prediction digest before locating the largest error.
- [attribute_growth.py](attribute_growth.py) writes
  [attribution.csv](attribution.csv). It replays each view with any
  severe or undefined outcome under any rule, checks the prediction
  digests, and counts errors inside and beyond the target band. Other
  views supply denominators and zero events. The counts reconcile with
  all 1,320 new test views. Only this analysis uses the true target to
  partition the results.

## Measure the numerical repair

Run both versions with the same Python environment. The timing example
uses three fixed features and varies how many inputs give a finite
`exp(709)` that overflows during standardization. Times are medians of
15 blocks of 40 calls, or two calls per block in the all-overflow case.

```bash
PYTHONPATH="$work/before/src" python "$b/time_prediction.py" previous > "$work/time.csv"
PYTHONPATH="$work/after/src" python "$b/time_prediction.py" repair >> "$work/time.csv"
cat "$work/time.csv"
```

Compare the fingerprints with [prediction.csv](prediction.csv).
Repeated timings estimate CPU per call for this example only.

## Inspect a fitted equation

With the benchmark directory on `PYTHONPATH`, use the original numerical
training data and a fitted regressor. A bounds dictionary gives a
continuous interval for every input in its original units. Use
`x0`, `x1` and so on for arrays, or the fitted names for a DataFrame.

```python
from growth import diagnose, inspect_box

alerts = diagnose(model, X_train, y_train, X_new)
report = inspect_box(model, X_train, y_train, bounds)
```

The first helper returns zero-based row positions, predictions,
warnings and the largest weighted excursion where available. The
second reports domain status, exponent bounds, the number of probes
and any flagged inputs. It probes the midpoint and each term's corners
with the other inputs at their midpoints. Above five inputs per term
it varies one coordinate at a time. Neither helper modifies the model.
A narrow interval for each separate input may still enclose impossible
combinations. These helpers live in the benchmark directory and depend
on the pinned internal expression representation.
