# Reproducing the paper comparison

The [protocol](PROTOCOL.md) defines the study populations and tuning
rules. Use the repository root for the commands below.

## Replay without fitting

Use Python with NumPy, pandas and pytest. The paper archives contain
the inner scores, full model choices, unrounded equations, training
and test row digests, prediction digests and timing measurements.
The SRBench extension stores five additional refits. It reads the
[original archive](../srbench_versions/results.json.gz) for the rest.

```bash
p=benchmarks/paper_versions
python "$p/paper_report.py"
python -m pytest -q "$p/test_paper_report.py"
```

## Rerun all fits

Use the Linux environment and pinned SRBench wrapper described in
[the release comparison](../srbench_versions/REPRODUCE.md).
Set `SRBENCH` to that checkout and `PANEL` to the original 25-dataset
cache. The paper data sources are as follows.

- [Main suite](../run_benchmarks.py) and [physics](../feynman_panel.py).
  The [release harness](../release_comparison/harness.py) loads the
  four seaborn CSVs in `benchmarks/data` and the scikit-learn datasets.
  Populate these caches before an offline run.
- [Nine-dataset comparison](../independent/PROVENANCE.md). Check the
  three source CSVs against `data/CHECKSUMS.md5` in that directory.
- [High-dimensional study](../additional_experiments/PROVENANCE.md).
  Set `HIGHDIM_DATA` to a directory with all nine CSV files, including
  the four optional downloads. The loader verifies their checksums.

Use a fresh output directory for each rerun. The following commands
write new archives and tables, so run them in a separate checkout
to retain the recorded timings. Adjust worker counts to available RAM.
The reference run used one numerical thread per process and concurrent
workers. Each final regression fit runs in a fresh worker.

```bash
set -euo pipefail
p=benchmarks/paper_versions
s=benchmarks/srbench_versions
work=$(mktemp -d)
export RUNS="$work/runs"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
unset FULL_N
mkdir -p "$work/090" "$work/091"
git archive v0.9.0 src | tar -x -C "$work/090"
git archive d0a741a src | tar -x -C "$work/091"
(cd benchmarks/independent && md5sum -c data/CHECKSUMS.md5)
for v in 090 091
do
    export PYTHONPATH="$work/$v/src"
    python -m pytest -q "$p/test_paper_fits.py" "$s/test_sweep.py" "$s/test_report.py"
    python "$p/paper_fits.py" suite independent feynman --workers 4
    python "$p/paper_fits.py" wide --workers 4
    python "$p/classifier.py"
done
python "$p/paper_choices.py" suite independent feynman wide srbench --srbench-workers 2
for v in 090 091
do
    export PYTHONPATH="$work/$v/src"
    python "$p/paper_fits.py" suite independent feynman --final --workers 4
    python "$p/paper_fits.py" wide --final --workers 4
done
python "$p/paper_report.py" --collect
export RUNS="$work/repeat"
PYTHONPATH="$work/090/src" python "$p/repeat_real.py" --workers 2 &
older=$!
PYTHONPATH="$work/091/src" python "$p/repeat_real.py" --workers 2 &
newer=$!
wait "$older"
wait "$newer"
python "$p/repeat_real.py" --collect
python -m pytest -q "$p/test_paper_report.py"
```

An interrupted regression run can resume in the same work directory
with the same sources. The selection script refuses to overwrite a
different decision. It needs all folds from both versions of each
requested study. The classifier saves all five choices before scoring
any of its test sets. The SRBench extension requires the original
grid and split metadata to match before new refits.

The separate timing repeat was added after seeing a gap in median
fit time on the six main real regressions. Both versions run at once
in the same task order, with two workers each. Collection checks
every prediction digest, unrounded formula, R², node count and term
count against the first run. It writes only `repeat.csv`. The primary
tables retain the original measurements.
