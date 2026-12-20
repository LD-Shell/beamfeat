# Reproducing the preset search

Use the repository root. The study ran on 0.9.1.dev0, the development
name of 0.10.0. The `preset` option it measured was removed before the
release (`531ad82`), so its tests run on the source of the final runs,
`4312cc3`. The main runs use the
[comparison environment](../complexity_ablation/REPRODUCE.md). Set one
BLAS and OpenMP thread per worker. The scripts use Linux fork and
resource accounting. Running the study needs the test and benchmark
dependencies.

## Replay the decisions and tables

```bash
p=benchmarks/presets
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/src"
python "$p/select_presets.py" development
python "$p/select_presets.py" validation
python "$p/sensitivity.py"
python "$p/report_presets.py" final
python "$p/limits.py"
python "$p/report_presets.py" history
python "$p/explore_presets.py" /tmp/beamfeat-presets.html
frozen=$(mktemp -d)
git archive 4312cc3 src tests/test_presets.py | tar -x -C "$frozen"
PYTHONPATH="$frozen/src" python -m pytest -q "$p/test_study.py" "$frozen/tests/test_presets.py"
```

The scripts read the archive with the current source. The tests build
presets, so they use the frozen source and that commit's preset tests.

The two selection commands read only their own stage. Each refuses to
replace an existing decision with a different one. The saved records
include timing so the ranking is reproducible even when new timings
would vary. Each compressed JSON Lines file contains one row per fit.
The code checks unique keys, paired estimator seeds, split sizes and
row allocations. No external data or R installation is needed for
replay. Open the HTML locally to compare individual fits.

## Repeat the fits

Start with an empty `benchmarks/presets/runs/` directory. Its files
allow interruption and resumption for one code revision. Use a separate
checkout for new trials. Use R 4.3.3, MASS 7.3-60.0.1 and lattice
0.22-5. Each stage reads only its own R datasets.
[The R script](datasets.R) specifies all columns, with the response last.
It drops incomplete rows and computes no fitted transformations.
[The generator](panels.py) uses independent streams for inputs, noise,
partitions and estimator seeds. At six inputs the proxy block is empty.
Only the wide synthetic cases enter the proxy comparison.

```bash
frozen=$(mktemp -d)
git archive dc486fd src | tar -x -C "$frozen"
export PYTHONPATH="$frozen/src"
python "$p/evaluate.py" development --workers 8
python "$p/select_presets.py" development
python "$p/evaluate.py" validation --workers 12
python "$p/select_presets.py" validation
git archive 4312cc3 src | tar -x -C "$frozen"
python "$p/evaluate.py" final --workers 9
python "$p/evaluate.py" control --workers 9
python "$p/evaluate.py" repeat --workers 9
python "$p/diagnose.py" cosine
python "$p/diagnose.py" validation
python "$p/diagnose.py" final
python "$p/limits.py" --workers 9
```

For a direct replay of the published settings, keep the committed
shortlist and frozen files when refitting. The final runs use the public
constructor and a separate plain regressor as a compatibility check.
Timing covers fitting. Peak RSS includes Python and its imports.
Final and control measurements use a new worker per fit. Tuning workers
handle several fits. Their process peaks are unsuitable for comparing
individual settings.

The last four commands are supplementary. The cosine example uses
the displayed coefficient and frequency as given. The two audits
replay the real splits and verify each prediction hash. They identify
the row with the largest squared error and its largest absolute
standardized feature contribution. For a quotient or reciprocal
inside that feature, `relative_distance` divides the absolute divisor
on the row by its minimum absolute training value. It reports the
smallest such ratio. The warning flag refers to the full batch.
Dropping this feature and refitting ridge uses an error observed on
the test partition to identify the feature. Those diagnostic scores
are unsuitable for selecting a model or estimating future accuracy.

`limits.py` adds two fits to every final split to separate beam width
from the number ranked by score before screening. These fits use the
same rows and seeds as the final fits. This comparison was added after
seeing the scores. Run the command without `--workers` to read the
archived fits and regenerate just the paired table.

The [secondary checks](historical_checks.py) need the original
[wide data](../backward_elimination/README.md) and the
[SRBench panel and wrapper](../complexity_ablation/REPRODUCE.md).
Use `HIGHDIM_DATA` for the nine-file cache, leave `FULL_N` unset,
and set `PANEL` and `SRBENCH` as in those instructions. Use the
Python 3.14.7 comparison environment for the panel. Its training-only
grid decisions and training category detection remain fixed.

```bash
python3.12 "$p/historical_checks.py" release --workers 6
python3.14 "$p/historical_checks.py" panel --workers 5
python3.12 "$p/diagnose.py" release
python3.14 "$p/diagnose.py" panel
```

The default scores are checked against their archives with relative
and absolute tolerances of `1e-8`. The audit commands inspect the
largest losses on earlier panels and compare prediction hashes.

Repeat the report commands after fitting. Do not reuse any independent
panel from this study to validate a revised preset.
