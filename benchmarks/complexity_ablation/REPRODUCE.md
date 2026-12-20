# Reproducing the comparisons

Commands start at the repository root. The simulation uses Beamfeat
0.9.1.dev0, the development name of 0.10.0, with Python 3.12.3, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2,
scikit-learn 1.10.0 and SymPy 1.14.0. The earlier SRBench splits use
Python 3.14.7 in the [previous environment](../fitted_frequency/validation.md).
The runners use Linux process accounting and multiprocessing with fork.

## Rebuild the reports from committed data

No dataset downloads or model fits are needed. The compressed records
include one entry per outer split with a nested dictionary for each
intervention. Each profile stores the independent uncached measurements
on its corresponding entry.

```bash
export PYTHONPATH="$PWD/src" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
d=benchmarks/complexity_ablation
python "$d/report.py" control development validation final
python "$d/transitions.py" development validation final
python "$d/selection_scores.py"
python "$d/seeds.py"
python "$d/previous.py"
python "$d/tables.py"
python "$d/explore.py" /tmp/beamfeat-complexity.html
work=$(mktemp -d)
git archive c8d273e src | tar -x -C "$work"
PYTHONPATH="$work/src" python -m pytest -q "$d/test_ablation.py"
```

The reports read the archive with the current source. Several arms
use `equation_selection` or `validation_fraction`, which were removed
before 0.10.0 (`531ad82`), so the tests run on the study's frozen
source.

Open the generated HTML directly in a browser. It has no network
dependencies. The synthetic records identify the family, pool,
training size, width, noise, disturbance, estimator seed and split.
The browser compares two arms on that exact split. For historical
studies the browser shows scores and sizes only.

- `*_groups.csv` reports the estimates and uncertainty by group. A blank
  timing cell means no fresh profile was taken in that subgroup. The
  cached fit CPU estimate is available for every split.
- `*_contrasts.csv` contains direct and factorial effects. For a direct
  comparison, `same_prediction` compares hashes of the complete vectors
  after the training-mean fallback. `same_screen` compares the ordered
  lists of formulas whose nulls were rejected. Factorial contrasts have
  no single pair to compare, so these fields are empty.
- `*_gates.csv` records every predeclared check. The lower-bound check is
  waived on development as specified in the protocol. Only J was
  nominated. The other final rows are descriptive.
- `*_transitions.csv` groups changes by whether the number of terms fell
  by at least half, fell less, increased or stayed unchanged with
  different features. These condition on what the method chose.
- `*_repeat.csv` counts losses and gains on one or both splits of the
  same pool. `*_losses.csv` identifies individual losses above 0.10,
  the paired result on the other split and the four contributions to
  D − A on that case. `seeds.csv` varies the estimator seed alone on 36
  fixed development splits. These are supplementary diagnostics.
- `selection_scores.csv` compares inner validation gains to outer gains
  after the common refit. A replay of D must reproduce its selected
  features and the positions chosen by both C and D. Use B's score
  only when the entire ordinary path is valid. The summary keeps
  feature changes and separates those with an improved inner score.
- `real.csv` and `panel.csv` record the exploratory comparisons on
  previously studied splits. `previous.csv` resamples whole datasets
  4,000 times per study for paired mean intervals. It takes the median
  of five-split median node counts. The archived SRBench values for A
  and C through H use the original wrapper. B and J use the same
  full-precision counting convention with the regressor feature names.
  The historical comparison checks the new C and D scores against the
  archive where available. `datasets.csv` gives each dataset's five-split
  summary. Its gains and losses require changes larger than 0.005 and its
  unchanged count allows an absolute difference of 10⁻¹² in test R².
  Matching scores here need not imply identical predictions.

## Run the fits

Extract the study's frozen source at `c8d273e` and use empty `raw/`,
`profile/`, `seeds/` and `historical/` directories for a fresh run. The
workers resume from completed files. Do not mix outputs from different
versions. The simulation shares identical search work only within an
outer split. The uncached profiles must agree on all recorded outcomes
before the archive is written.

```bash
work=$(mktemp -d)
git archive c8d273e src | tar -x -C "$work"
export PYTHONPATH="$work/src" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
d=benchmarks/complexity_ablation
python "$d/experiment.py" development validation control --workers 4
python "$d/experiment.py" development validation control --profile --workers 4
python "$d/report.py" control development validation --pack
```

The original decision was frozen in commit `ff186e6` before the final
fits. Reproducing that study means leaving its candidate and parameters
fixed. New methods require new independent evaluation data.

```bash
python "$d/experiment.py" final --workers 4
python "$d/experiment.py" final --profile --workers 4
python "$d/report.py" final --pack
python "$d/selection_scores.py" --run --pack --workers 4
python "$d/seeds.py" --run --workers 4
python "$d/laws.py"
```

The control profiles, seed check and score replay are supplementary.
The control profiles use the first pool at each size and width.
They do not enter the resource thresholds on the signal panels.
Use an empty `scores/` directory to replay selection.

The large run used 16 simultaneous workers for the cached fits and
three or four for the profiles. Each fit used one BLAS thread. The
machine was shared with other work. Changing the worker count affects
timing. The primary decision uses the median of the within-split CPU
ratios measured in fresh processes.

## Repeat the historical checks

Follow the [paired benchmark](../backward_elimination/README.md) cache
instructions for the nine wide datasets and release comparisons.
Set `SRBENCH` to the checkout at `5cf6cd9` and `PANEL` to the directory
with the 25 subdirectories containing the original TSV files. The first
command for each study adds B to the earlier comparison and verifies
scores. The second appends J using the ordinary full search and screening
allocation. Both commands must use the same cache directory.

```bash
python3.12 "$d/historical.py" real
python3.12 "$d/historical.py" real --candidate
python3.14 "$d/historical.py" panel
python3.14 "$d/historical.py" panel --candidate
python3.12 "$d/previous.py"
python3.12 "$d/inspect_fit.py" highdim eyedata 2
python3.14 "$d/inspect_fit.py" panel first_principles_kepler 21962
```

The last two commands replay individual cases with the same grid
parameters. They print the screened counts, selected features, index
of the largest squared error and its fraction of total squared error.
For Eyedata, compare the maximum absolute value of
`(X[:, 86] / X[:, 45]) / (X[:, 41] - X[:, 123])` on the two matrices
returned by `historical.load("highdim", "eyedata", 2)`.

Use the report commands above to regenerate the descriptive tables and
the browser after rerunning the fits.

## Verification

With the repository test and documentation dependencies installed,
including Node for the script builder, run the package checks from
the root in addition to the separate ablation tests above.

```bash
BEAMFEAT_SCRIPT_BUILDER_RUN=1 BEAMFEAT_SCRIPT_BUILDER_WORKERS=3 \
  python -m pytest -q --cov=beamfeat --cov-report=term --cov-fail-under=90 -ra
mkdocs build --strict
python -m hatchling build
```

The study run passed 1,238 package tests with 96.88% coverage and 14
ablation tests. The symbolic export and equation selection tests also
passed under Python 3.14. The package check compared the Python modules
in the wheel and source archive to the checkout and exercised prediction,
serialization and the factored export using the wheel. The documentation
build ran in strict mode.
