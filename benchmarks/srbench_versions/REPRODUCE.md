# Reproducing the SRBench comparison

The [protocol](PROTOCOL.md) sets out the grids, tie rules, seed positions
and reporting convention. Run from the repository root.

## Read the archived results

```bash
s=benchmarks/srbench_versions
python "$s/report.py"
python "$s/check_equations.py"
python -m pytest -q "$s/test_report.py"
```

The first step uses NumPy and pandas. It replays each decision from the inner
fold scores and equation sizes, checks the two versions used the same
files and row indices, and writes the split, dataset and track tables.
The second uses SymPy for the supplementary checks below. The third
checks the archived decisions and aggregations with pytest.
No fits or dataset files are needed.

### Supplementary equation checks

The main counts come from the wrapper expression in memory. Reading
its full-precision string back into SymPy may change it. In
`c*(x+y)*z`, for example, multiplying the coefficient into the first
factor before the second can distribute it over the sum. The
[equation audit](equations.csv) includes both counts. Neither uses
the SRBench display step that rounds small coefficients to zero.

The supplied metadata gives three explicit laws in the observed
coordinates. Check the Bode, Hubble and Kepler predictions for a
nonzero multiple of `2^n`, `D` or `a^(3/2)` respectively, allowing
an additive constant. Use full-precision expressions without snapping
exponents. This is a sufficient check for an affine match on the common
domain. It cannot establish exact physical constants or a recovery
rate on the full track. Other rows have no match label. Neither check
feeds into selection.

## Rerun the fits

The reference environment uses Linux, Python 3.14.7, NumPy 2.5.5, SciPy
1.18.1, pandas 3.1.2, scikit-learn 1.10.0 and SymPy 1.14.0. Install both
versions' runtime requirements, plus pandas, SymPy and pytest. Use Linux
for fork-based multiprocessing and peak resident memory in KiB. OpenBLAS picks
a kernel for the processor, and on splits of a few rows the last bits it returns
can change a validation fold from a constant to an equation: set
`OPENBLAS_CORETYPE` (for example `Haswell`) and record it to compare two runs.

Use the same [panel and wrapper](../fitted_frequency/validation.md#reproduce).
Set `PANEL` to the directory with the 25
`<dataset>/<dataset>.tsv.gz` files and `SRBENCH` to the SRBench checkout
at `5cf6cd9f6a7cd232250b8d419015831d16484193`. The SRBench 2025
dataset list is in `datasets/download_data.py` at
`dc3f6daa93bf10955df8775256a6f8644f38fd93`. The archive includes a
SHA-256 digest of every compressed source file.

```bash
set -euo pipefail
s=benchmarks/srbench_versions
work=$(mktemp -d)
export RUNS="$work/runs"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
mkdir -p "$work/090" "$work/091"
git archive v0.9.0 src | tar -x -C "$work/090"
git archive d0a741a src | tar -x -C "$work/091"
for version in 090 091
do
    export PYTHONPATH="$work/$version/src"
    python -m pytest -q "$s/test_sweep.py"
    python "$s/sweep.py" --workers 4
done
python "$s/selection.py"
for version in 090 091
do
    export PYTHONPATH="$work/$version/src"
    python "$s/refit.py" --workers 4
done
python "$s/report.py" --collect
python "$s/check_equations.py"
```

The last two commands replace the archive and tables. Keep the same
`RUNS` directory to resume interrupted fits. Start an empty directory
after changing code, versions, splits or the grid. Selection rejects a
changed decision file. Both the split membership and the category
aliases are checked before refitting.

The two sweeps can run concurrently. We used six workers for the
release and ten for the development version. To overlap final fits
with cross-validation on other datasets, call `selection.freeze(name)`
after both versions finish every fold on a dataset, then run
`refit.py --datasets <name>` on both versions. The reporting step
still requires a complete panel. CPU time varies with hardware and
concurrent jobs. In particular, total CPU seconds are the sum of work
across workers and can exceed elapsed time.

In the reference run the low-birthweight refits used two workers per
version. The next 15 datasets used three and four respectively, and
the final nine small first-principles datasets used three and five.
The initial first-principles tuning runs reached the small tables
under different machine loads. Repeat the common fold fits together
with three workers per version to check that timing comparison.

```bash
PYTHONPATH="$work/090/src" python "$s/repeat.py" --workers 3 &
first=$!
PYTHONPATH="$work/091/src" python "$s/repeat.py" --workers 3 &
second=$!
wait "$first"
wait "$second"
python "$s/repeat.py" --collect
```

This last command verifies the original validation predictions and
equation sizes before writing the [timing pairs](repeat.csv). It does
not change any selections or primary timings.

Each refit runs in a fresh worker. Peak memory includes the Python
process, panel inputs, estimator, first prediction and formula export.
The per-batch prediction time is the median of five warm calls. The
runner checks predictions against the wrapper including its mean
fallback, and checks the equation against its unrounded export. The
wrapper's automatic categories and all estimator choices use training
rows only. Choosing a configuration by cross-validation gives no new
false discovery guarantee for the selected equation.
