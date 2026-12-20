# Selecting smaller regression equations

> **Note for 0.10.0.** Path, Backward and Joint used
> `equation_selection` on the development branch of 0.10.0; the option
> was removed before the release (`531ad82`). `node_penalty` and
> `beam_penalty` remain.

Backward elimination met the black-box target. The median equation fell
from 116 to 52 nodes, with median test R² rising from 0.6704 to 0.6929.
It missed the first-principles size target. The median fell from 22
to 16 nodes, with median R² falling from 0.9890 to 0.9859. No setting
met both targets. Keep these options off by default.

The targets were 40–60 nodes on the 12 black-box datasets and 8–12 on
the 13 first-principles datasets, with median R² loss at most 0.005 on
each track. The 25 datasets use five paired splits each. Each dataset
contributes its median across splits. The tables summarize those
dataset medians. Gains and losses count datasets whose median R² moved
by more than 0.005 relative to the base grid.

## Black box

| Setting | Median R² | Mean R² | Full nodes | After factoring | Gains | Losses | Fit CPU ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 0.6704 | 0.5996 | 116 | 113.5 | 0 | 0 | 1.00 |
| Path | 0.6929 | 0.6156 | 72 | 69.5 | 4 | 5 | 0.91 |
| Backward | 0.6929 | 0.5983 | 52 | 50.5 | 3 | 6 | 0.86 |
| Light | 0.6653 | 0.6025 | 88 | 83 | 2 | 6 | 0.98 |
| Node | 0.6428 | 0.5866 | 33 | 31.5 | 4 | 7 | 0.92 |
| Beam | 0.6892 | 0.6258 | 110 | 104 | 4 | 3 | 1.00 |
| Joint | 0.7105 | 0.6142 | 41 | 40 | 6 | 5 | 0.90 |

The combined setting gave the highest black-box median score. Its
first-principles cost was large. Backward elimination alone kept the
first-principles loss below 0.005. It made ten black-box equations
smaller at the median. The two unchanged datasets had too few training
rows for an additional validation split.

The difference between the black-box track medians was +0.0225 for
backward elimination. The median of the twelve paired dataset changes
was −0.0040. Large gains on cloud and visualizing environmental
(+0.0888 and +0.0831) coexist with six losses above 0.005.

## First principles

| Setting | Median R² | Mean R² | Full nodes | After factoring | Gains | Losses | Fit CPU ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 0.9890 | 0.8715 | 22 | 22 | 0 | 0 | 1.00 |
| Path | 0.9652 | 0.8558 | 16 | 16 | 1 | 2 | 1.00 |
| Backward | 0.9859 | 0.8577 | 16 | 16 | 1 | 2 | 1.01 |
| Light | 0.9647 | 0.8685 | 16 | 16 | 1 | 2 | 1.00 |
| Node | 0.9647 | 0.8620 | 15 | 15 | 0 | 3 | 1.01 |
| Beam | 0.9827 | 0.8679 | 22 | 22 | 2 | 3 | 1.01 |
| Joint | 0.9416 | 0.8310 | 15 | 15 | 1 | 6 | 1.00 |

Only three first-principles datasets had enough training rows to reserve
validation rows alongside the ordinary screen. Backward elimination left
the other ten unchanged. The large loss on Planck makes the track median
a poor guide to that individual dataset.

## Regressions under backward elimination

These are all losses exceeding 0.005. The [dataset table](datasets.csv)
covers all settings, including smaller changes. The [track table](summary.csv)
also reports the median paired change and the rounded node counts.

| Dataset | Base R² | Backward R² | Base nodes | Backward nodes |
| --- | ---: | ---: | ---: | ---: |
| 1028_SWD | 0.4154 | 0.3833 | 97 | 65 |
| 1193_BNG_lowbwt | 0.5910 | 0.5830 | 221 | 152 |
| 1199_BNG_echoMonths | 0.4406 | 0.4299 | 79 | 28 |
| 557_analcatdata_apnea1 | 0.8132 | 0.7286 | 254 | 66 |
| 579_fri_c0_250_5 | 0.8835 | 0.8612 | 41 | 29 |
| 650_fri_c0_500_50 | 0.8169 | 0.7783 | 57 | 23 |
| first_principles_planck | 0.9456 | 0.7672 | 45 | 14 |
| first_principles_supernovae_zg | 0.9976 | 0.9859 | 57 | 42 |

## What changed

- **Base** reuses the existing six-configuration grid's winning
  training-fold setting for each split.
- **Path** reserves 20% of the training rows before search. It checks
  nonempty prefixes through the ordinary forward stop and keeps the
  smallest equation within 0.005 validation R² of the best.
- **Backward** adds one-term deletions starting at the best prefix.
  Every deletion refits all remaining coefficients. The scaler and
  ridge strength come from the fitting rows. The loss budget is
  relative to the best score seen anywhere in the comparison.
  In 34 of the 125 splits the chosen terms skipped a term in the path.
- **Light** and **Node** charge 0.0001 and 0.0005 R² per node added
  in forward selection. **Beam** charges 0.002 per expression node
  at beam admission. **Joint** combines Light, Beam and Backward.

The validation split must leave at least ten rows in every required
partition. All three validation settings reserved rows on 65 splits and
made a choice on 63. An empty screen or no scorable prefix leaves no
choice. The final estimator fits on all training rows. The validation
comparison can change the search and screening sample. The difference
between Base and Backward therefore includes the cost of reserving rows.
Path and Backward use identical partitions.

## Counting the whole equation

Selection counts an intercept plus a coefficient, multiplication,
addition and the full expression tree for each term. The benchmark
counts every occurrence in the entire exported SymPy equation at full
precision, including the fitted linear model. These representations
can differ when SymPy combines terms or rewrites powers.

The wrapper's usual rounding step changed the count in 197 of 875
fits. Its rounded medians for Base and Backward were 99.5 and 49.5
on black-box data and 16 and 16 on first-principles data. On four
Planck splits rounding reduced the backward equation to one node by
removing a small coefficient on a large-valued feature. The targets
use the full, unrounded counts.

The [display experiment](factoring.py) factors repeated factors out
of polynomial addends. It preserves other addends verbatim and never
divides by a common factor. The audit checks the polynomial identity
in exact arithmetic and verifies the untouched subtrees. This saved
nodes in 201 equations. Median factoring CPU time was 0.10 ms, excluding
parsing and verification. Prediction and domain checks always use the
original estimator.

## Recovery and screening

The [known-law study](recovery.jsonl) uses 12 laws and five draws of
each from the release comparison. All seven settings recovered the
same 40 of 45 checkable forms. The other 15 draws have no reference
term list in that panel. The check requires the selected terms to match
the expected terms up to constant factors, or one feature proportional
to the entire law. On the separate predictive criterion of R² above
0.999, Base, Path, Backward, Light and Node each passed 50 of 60 draws,
Beam passed 48 and Joint passed 43.

The [global null control](nulls.csv) uses 100 independent Gaussian
designs of 300 rows and five inputs with independent Gaussian targets.
At nominal FDR 0.10 with BY, Base, Light, Node and Beam each made a
discovery on one trial. Path, Backward and Joint did so on two. All
printed terms passed screening. This control checks behavior on noise.
The guarantee on the screened set does not extend to every smaller
subset. The benchmark did not request an independent re-test.

## Evaluation and timing

The [runner](panel.py) reads the training-only choices from the
[previous validation study](../fitted_frequency/validation.md). The
same 75/25 splits and fixed choices apply to all settings. It checks
the 125 new Base refits against the original test R² and rounded size.
This is a paired evaluation on reused splits. The settings were fixed
before these comparisons. There was no separate grid search for each
variant. Test predictions use the wrapper's training-mean fallback
on rows where an expression is undefined.

The ratios summarize paired fit CPU times relative to Base, first
within each dataset and then across datasets. They exclude the shared
grid search, prediction and equation export. Each fit used one BLAS
thread on an Intel Core Ultra 7 155H. Workers shared the machine.
Small timing differences may reflect machine load.

## Reproduce

The [compressed records](panel.jsonl.gz) store the 875 fits. The report
reads them with the Python standard library. Add `--audit` with SymPy
installed to verify the factorizations.

```bash
d=benchmarks/equation_complexity
python "$d/report.py" --audit
python -m pytest -q "$d/test_factoring.py"
```

For new measurements extract the study's frozen source at `95ec95d` and
use the wrapper, dataset paths and Python 3.14 environment of the
previous validation study. The known-law and null studies used the
Python 3.12 environment of the release comparison. The runner resumes
from `raw/`. Use an empty directory for a fresh run.

```bash
work=$(mktemp -d)
git archive 95ec95d src | tar -x -C "$work"
export PYTHONPATH="$work/src" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
d=benchmarks/equation_complexity
python3.14 "$d/panel.py"
python3.12 "$d/recovery.py"
python3.12 "$d/nulls.py"
python3.14 "$d/report.py" --pack
```
