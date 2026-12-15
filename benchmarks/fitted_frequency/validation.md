# Selecting equations on new splits

Keep fitted frequencies optional. On 12 black-box datasets, adding
frequencies and favoring smaller equations within one standard error of
the best validation score reduced median size from 99.5 to 81.5 nodes.
Median test R² held at 0.6704. The same change on 13 first-principles
datasets saved one node at the median and reduced median R² from
0.9890 to 0.9658.

Each dataset contributes its median R² and median equation size over
five splits. The table summarizes those values across datasets. The
last column counts splits selecting an added configuration.
A selected configuration can still return an equation without a sine
or cosine.

| Datasets | Grid | Rule | Median test R² | Mean test R² | Median nodes | Added setting chosen |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Black box | Base | Best | 0.6704 | 0.5996 | 99.5 | — |
| | Base | One SE | 0.6704 | 0.6020 | 95.5 | — |
| | Frequency | Best | 0.6704 | 0.6189 | 99.5 | 26/60 |
| | Frequency | One SE | 0.6704 | 0.6357 | 81.5 | 28/60 |
| | Restricted | Best | 0.6298 | 0.5969 | 99.5 | 20/60 |
| | Restricted | One SE | 0.6704 | 0.6131 | 81.5 | 21/60 |
| First principles | Base | Best | 0.9890 | 0.8715 | 16 | — |
| | Base | One SE | 0.9890 | 0.8594 | 14 | — |
| | Frequency | Best | 0.9839 | 0.8598 | 16 | 25/65 |
| | Frequency | One SE | 0.9658 | 0.8591 | 15 | 19/65 |
| | Restricted | Best | 0.9566 | 0.8651 | 14 | 20/65 |
| | Restricted | One SE | 0.9456 | 0.8527 | 14 | 17/65 |

## Which datasets moved

- With the best-score rule, the frequency grid improved test R² on all
  five splits of `606_fri_c2_1000_10`. Median R² rose from 0.827 to
  0.946. On absorption it fell from 0.989 to 0.892 and on Planck from
  0.946 to 0.857. The restricted grid also lost accuracy on absorption.
- The frequency grid with the one SE rule gave smaller median equations
  than the base grid with the best-score rule on eight black-box datasets.
  Median size increased on one and was unchanged on three. On
  `1193_BNG_lowbwt`, median nodes fell from 221 to 59 while median R²
  changed from 0.591 to 0.586.
- One split explains much of the difference between the two frequency
  rules on black-box data. On `678_visualizing_environmental` the one SE
  rule changed only the choice for seed 21962. That split went from
  −0.001 to 0.477 and moved the dataset median from 0.196 to 0.409.
  All five splits remain in the table.

## Selection procedure

Each of the 25 datasets has five new 75/25 train/test splits, using seeds
29910, 4426, 21962, 14423 and 28020. The same datasets appeared in the
earlier exploration. Each split reserves its test rows until all six
choices are fixed.

The [runner](validation.py) compares three grids.

- **Base** contains the defaults, depth 3 and depth 3 with beam width
  100, each with and without automatic detection of categorical columns.
  Detection uses only the rows of the current fit.
- **Frequency** adds depth 2 and depth 3 fits with `sin_scaled` and
  `cos_scaled` alongside the four default fitted operators.
- **Restricted** adds two fits to the base grid at the same depths.
  These use the [restricted search](README.md#friedman-1) on inputs
  and products after adjusting for other inputs.

The training rows are split into three folds in their shuffled training
order. Kepler has only six rows in total. With four training rows,
three folds would give two validation sets of size one, where R² is
undefined. Kepler uses two folds. Every inner fit there returned a
constant, so all rules chose the first configuration. On small training
sets Beamfeat can reuse search rows for its internal screen. The outer
test rows stay separate.

For each grid the **best** rule maximizes mean validation R².
The **one SE** rule takes the smallest model within one standard error
of the best mean. The allowance is the sample standard deviation of
the best configuration's fold scores divided by the square root of
the fold count. This is a selection heuristic. For size, sum the input,
operator and fitted constant occurrences in the constructed features
over the folds. Size ties go to the higher score, then to the earlier
configuration in the grid.

Each distinct selection is refitted once on the full training split.
The reported node count measures the whole refitted equation, including
coefficients and intercept, after the benchmark's SymPy rounding step.
Held-out R² uses predictions at full precision. The wrapper substitutes
the training mean for any nonfinite prediction.

## Reproduce

The [split records](validation.jsonl.gz) contain 3,700 inner scores
over 370 folds and 277 final refits. Identical fits can share a score.
Each record includes warning counts by category, all six choices and
held-out results for the distinct refits. From the repository root
the following command
checks the choices and scores and rebuilds the
[per-dataset table](validation.csv) using only the Python standard library.

```bash
python benchmarks/fitted_frequency/report.py validation
```

For a new run use Python 3.14.7, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2,
scikit-learn 1.10.0 and SymPy 1.14.0. Set `SRBENCH` to the checkout
with the Beamfeat wrapper at commit `5cf6cd9`. Set `PANEL` to the
directory containing `<dataset>/<dataset>.tsv.gz` for the 25 names
in the table.

```bash
export PYTHONPATH="$PWD/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
d=benchmarks/fitted_frequency
python "$d/validation.py"
python "$d/report.py" validation --pack
```

The runner resumes complete splits in `validation/`. Start with an
empty directory when changing the inputs or the configuration. A fit
failure leaves a `.failed` record for that split and is retried on the
next run. The report requires all 125 splits before it writes an archive.
