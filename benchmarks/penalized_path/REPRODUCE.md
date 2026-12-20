# Reproducing the penalized prefix comparison

Run from the repository root. The [protocol](PROTOCOL.md) was committed
at `6ec6cf9`, followed by the frozen generator and runner at `2c9c090`.
Use Python 3.12.3 and the packages listed in the [earlier environment](../complexity_ablation/REPRODUCE.md).
The reports use the estimator under `src/`. P uses
`equation_selection="path"`, which was removed before 0.10.0
(`531ad82`), so the tests and fresh fits use the frozen source.
Running fresh fits requires Linux process
accounting and multiprocessing with fork.

## Rebuild from the checked records

```bash
export PYTHONPATH="$PWD/src" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
p=benchmarks/penalized_path
python "$p/compare.py"
python "$p/readout.py"
python "$p/recovery_check.py"
python "$p/browser.py" /tmp/beamfeat-penalized-path.html
work=$(mktemp -d)
git archive 2c9c090 src | tar -x -C "$work"
PYTHONPATH="$work/src" python -m pytest -q "$p/test_penalized_path.py" benchmarks/complexity_ablation/test_ablation.py
```

No additional datasets are needed. The HTML opens locally and compares
P with H initially. Switch the reference to Q to isolate prefix choice,
or to J to include the cost of reserving rows. Each simulated split
shows the generating law, the selected features and the validation
scores when available. Earlier real splits display scores and sizes.
The Structure column is the original match. Basis reports the
supplementary algebraic check. A dash denotes an ineligible fit.

- [fresh.jsonl.gz](fresh.jsonl.gz) and [control.jsonl.gz](control.jsonl.gz)
  contain one record per outer split. `profile` holds uncached measurements.
  `repeat` holds two more fits per method with the outer rows fixed.
  The [split table](splits.csv) includes the companion split of each pool.
- [groups.csv](groups.csv) and [control.csv](control.csv) report accuracy,
  errors, equation size, recovery, undefined predictions, screening,
  stability and resource use. Empty cells indicate unavailable measures.
  Control rows have one outer split per pool. Structural recovery is
  undefined for a null target.
- [pairs.csv](pairs.csv) reports direct differences, including counts
  of identical prediction vectors after the fallback. Size is the ratio
  of total nodes. [interactions.csv](interactions.csv) subtracts each
  effect without costs from the corresponding effect with costs. The
  deletion comparison takes the prefix score minus the backward score.
- [validation.csv](validation.csv) conditions on a changed list of
  features and an available comparison score. The first contrast uses
  the ordinary prefix at its stop as the reference and the second
  compares deletion against the selected prefix. The validation
  coefficients precede the full refit. The signs of these changes
  can reflect both selection and sampling variability.
- [seeds.csv](seeds.csv) holds both training and test observations fixed.
  It averages within-split standard deviations over three seeds and
  reports feature overlap over all three pairs.
- [decision.csv](decision.csv) contains the checks for P only.
  `passes_against_A` uses the original independent-panel requirements.
  `supported` also requires the comparisons against H and J.

## Regenerate fits

Use empty `raw/`, `profile/`, `repeat/`, `proofs/` and `real/` directories for a
new run. The scripts resume by filename. Keep records from different
revisions separate. A smaller worker count is fine on a shared machine.

To reproduce the fits, use the estimator from the frozen commit
with the analysis and audit scripts from the current checkout.

```bash
frozen=$(mktemp -d)
git archive 2c9c090 src | tar -x -C "$frozen"
export PYTHONPATH="$frozen/src"
python "$p/run_path.py" raw --workers 4
python "$p/run_path.py" profile --workers 4
python "$p/run_path.py" repeat --workers 4
python "$p/run_path.py" pack
python "$p/recovery_check.py" --run --workers 4
```

The main run shares a search only within an outer split, for identical
search positions and beam cost. Tests compare the result to a direct
public estimator fit. The runner checks the ordered forward path,
screen and allocation before it writes a split. Packing checks every
non-timing outcome of the independent profiles. A profile uses a fresh
worker, one for each method at one split per law, size and width.
CPU and wall times cover fitting. Peak RSS includes the Python process
up to the end of fitting. Concurrency affects these measurements.

The supplementary audit reruns fits that used exactly the true inputs
and between one and the reference number of additive terms. It checks
the selected features and prediction hash against the main run before
any algebra. It uses the original SymPy features, never parsed display
strings. For a proposed basis of features, append a constant and the
reference expression. Replace functions and noninteger powers with
opaque symbols, using one per distinct subtree. Convert floating-point
constants to their exact rational values. Clear denominators and
collect polynomial coefficients into a matrix. A one-dimensional
null space with nonzero weights for every feature and for the target
proves a unique affine representation on the common domain. This is
a sufficient check. Other identities may go undetected.

[recovery_check.csv](recovery_check.csv) gives the identity coefficients
and the original unstandardized ridge coefficients in the same feature
order, beginning with the intercept. Literal agreement compares their
exact values. No evaluation coefficient enters a fit. The audit was
introduced after seeing the low match count and is separate from the
predeclared decision.

The [earlier real-data comparison](../backward_elimination/README.md)
lists the caches, hashes and reference row limits. Set `HIGHDIM_DATA`
to the wide data directory if necessary. Leave `FULL_N` unset.

```bash
python "$p/earlier.py" --workers 4
python "$p/earlier.py" --inspect wide riboflavin_p4088 1
python "$p/earlier.py" --inspect highdim eyedata 2
```

This adds Q, P and H to the [archived scores](../complexity_ablation/real.csv)
and checks C on split zero of every dataset. [earlier.csv](earlier.csv)
uses the same full-precision automatically evaluated SymPy convention
as the earlier run. New synthetic counts preserve unevaluated operators.
Compare sizes within each protocol. [previous.csv](previous.csv)
gives individual dataset results and one pooled row per study with a
blank dataset name. Study intervals resample whole datasets 4,000 times.
The five splits of each dataset remain together. Do not pool different
protocols that contain the same observations.

The inspection commands replay the matched choices, compare their
prediction hashes with the archive and print the inner and outer
scores, terms, most influential test row by squared error and its
fraction of total squared error. For Eyedata compare the maximum
absolute value of `(X[:, 184] / X[:, 59]) / (X[:, 133] - X[:, 157])`
on the training and test matrices from
`historical.load("highdim", "eyedata", 2)`.

Finally rerun the report commands above. These data have now been used
for evaluation. Further changes need new independent tests.
