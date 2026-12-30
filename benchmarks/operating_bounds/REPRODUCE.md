# Reproducing the operating bounds experiments

Use the repository root and Linux. The [protocol](PROTOCOL.md)
specifies the questions and the [results](README.md) describe the
limitations. The recorded fits use Python 3.14.7, NumPy 2.5.5,
SciPy 1.18.1, pandas 3.1.2, scikit-learn 1.10.0, SymPy 1.14.0
and the display dependencies. Use pytest for the checks.

## Verify the records without refitting

Keep this directory together. No raw dataset, R installation or
estimator import is needed for this step.

```bash
b=benchmarks/operating_bounds
python "$b/report_bounds.py"
python -m pytest -q "$b/test_bounds.py"
```

The report verifies identities, split digests, every baseline prediction,
the candidate screen, formula list, node count, guarantee scope and
abstention counts in [records.json.gz](records.json.gz). It regenerates
[splits.csv](splits.csv), [summary.csv](summary.csv),
[problems.csv](problems.csv), [samples.csv](samples.csv),
[actions.csv](actions.csv) and [policies.csv](policies.csv).
The tests also check [arithmetic.csv](arithmetic.csv) and
[earlier.csv](earlier.csv), which are separate runs.

## Replay clipping and feature warnings

Use release 0.10.0 or the archived revision, whose fits here are identical, and
the recorded dependency versions. 0.11.0 gives the same fits only with
`exact_form=False`: its default changes 69 of the 192. The replay fits the 192 bounded models, verifies
both prediction fingerprints against the archive for each test and
prints counts by law and test. It leaves the archive unchanged.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
work=$(mktemp -d)
git archive v0.10.0 src | tar -x -C "$work"
PYTHONPATH="$work/src" python benchmarks/operating_bounds/clip_counts.py
```

The fingerprints compare predictions bit for bit, so the replay stops
with an `AssertionError` on a machine whose floating-point results differ
in the last bits. On one other machine, 123 of the 192 fits matched the
archive bit for bit and 187 printed the same formulas, while 0.10.0 and
the archived revision `28d876c` gave identical results to each other on
all 192. A mismatch alone therefore does not show a change in the code:
run the archived revision on the same machine to tell the two apart.

## Train the models

Run in a separate checkout to preserve recorded timings. The synthetic
data require only [design.py](design.py). For the real data install
R 4.3.3 with MASS 7.3-60.0.1 and boot 1.3-30. The
[real panel loader](../composite_growth/real.R) reads the package data
locally. Use a fresh output directory for each change of source or design.

```bash
set -euo pipefail
b=benchmarks/operating_bounds
work=$(mktemp -d)
export RUNS="$work/fits"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
mkdir -p "$work/before" "$work/after"
git archive 6993b8d src | tar -x -C "$work/before"
git archive 28d876c src | tar -x -C "$work/after"
export PYTHONPATH="$work/after/src:$PWD/$b"
python "$b/fit_bounds.py" --workers 4
PYTHONPATH="$work/before/src:$PWD/$b" python "$b/baseline.py" --workers 4
python "$b/report_bounds.py" --collect
python "$b/time_retries.py" --before "$work/before/src" --after "$work/after/src"
```

The main fit and comparison can run concurrently. Each worker writes
one complete file per split and setting. The same command resumes
unfinished work. The run used five workers for the four-way comparison
and four for the reference. Only the within-run ratios compare the
extra cost of the penalties. Machine load differs between runs.
Report timing refers to the frozen implementation at `28d876c`. The
subsequent report adds the largest single-input extension and weighted
excursion in SD units. Neither field affects a fitted value.

## Historical replay

For the additional historical audit, follow the
[earlier data guide](../composite_growth/REPRODUCE.md). Set `PANEL`,
`SRBENCH` and `HIGHDIM_DATA` for the four wide repeats, and install
the additional R packages described there. Keep the previous benchmark
directories and archives in place. No timings or scores from the replay
are used in fitting.

```bash
unset FULL_N
RUNS="$work/historical" python "$b/recheck.py" --workers 3
python -m pytest -q "$b/test_bounds.py"
PYTHONPATH="$PWD/src:$PWD/$b" python -m pytest -q tests/test_operating_bounds.py \
    tests/test_domain_report.py tests/test_regression_overflow.py
```

## Reading the tables

Use `pd.read_csv(path, keep_default_na=False, na_values=[""])` to keep
the panel name `null`. Blank values mean unavailable or inapplicable.
The archive preserves the original numbers. Tables use 14 significant
digits, with 13 for the earlier replay and 10 for timing trials.

- Group on `panel, dataset, seed, setting, view` for the four paired
  scores. A seed indexes one pool. The archive holds the estimator's
  random state. Each fit is reused for both test views.
- `delta` subtracts Original on the same test rows. Wins and losses
  require an absolute change above 0.005. Big losses exceed 0.05.
  `low` and `high` are descriptive whole-task bootstrap limits for
  mean paired change. `changed` compares raw prediction fingerprints.
- `screen` hashes the candidate records without the final keep flags.
  `controlled` and `scope` describe the original estimator's statement.
  `positive` counts eligible terms with nonzero growth cost.
- `fit`, `predict` and `report` in the split file are CPU seconds.
  Summary prediction and report times are milliseconds. `rss` is
  process peak resident memory in MiB.
- In the policy tables `feature`, `input` and `shift` are separate
  masks. The normalized squared residual sum uses accepted rows only.
  `clip` compares full-sample scores for the four known bounded laws.
- In the timing file `distinct=0` fixes the overflowing exponent with
  the other input varying, `1` varies the exponent too and `2`
  repeats the identical row. Each entry is a median of seven blocks.
  The comparison alternates version order over four runs.
