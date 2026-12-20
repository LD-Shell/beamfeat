# Fitting frequencies inside a formula

The two optional operators fit `sin(a*x)` and `cos(a*x)` on search rows.
They append to the four default fitted operators. A negative frequency
duplicates a positive one up to the sign of the regression coefficient.
For largest absolute operand M, the search tries 32 positive frequencies
spaced by π/(8M). It refines interior maxima with the existing constant
fitter. An endpoint maximum produces no fit for that grid.

## Product laws

Five independent seeds per law, five uniform inputs on [0, 1], 1,000
training and 500 test rows per seed. The plain setting adds sine and
cosine to the unary operators. The fitted setting adds only the two
frequency operators. Entries are median held-out R².

| Target | Default | Plain | Fitted |
| --- | ---: | ---: | ---: |
| sin(π x₀ x₁) | 0.930 | 0.930 | 1.000 |
| cos(4.7 x₀ x₁) | 0.969 | 0.991 | 1.000 |
| sin(x₀ x₁) | 1.000 | 1.000 | 1.000 |
| cos(18 x₀ x₁) | 0.339 | 0.336 | 0.360 |

For the first two laws the fitted model used one term in all ten fits.
The estimated sine frequency was numerically close to π. On the unit
frequency control the default median was 0.999877 before rounding.
The frequency 18 lies beyond the range scanned on the direct product
in this experiment. All three methods struggled there.

## Friedman #1

The signal combines a sine of a product, a centered quadratic and two
linear terms. Each of 20 seeds gives 600 training and 200 test rows,
ten uniform inputs and independent Gaussian noise of standard deviation 1.

| Setting | Median test R² | Mean test R² | Median terms | Fits containing sin(a x₀ x₁) | Median fit CPU seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default | 0.796 | 0.796 | 11 | 0/20 | 0.476 |
| Fitted | 0.911 | 0.902 | 15 | 2/20 | 0.564 |
| Restricted | 0.912 | 0.892 | 15 | 3/20 | 0.595 |

Both frequency searches improved on the default in all 20 pairs. For the
fitted operators the median paired gain was 0.105, ranging from 0.020 to
0.195. The fitted equations contained sin(a x₀ x₁) twice, both times with
a = 3. This count includes the term inside a larger expression. The true
frequency is π. Prediction accuracy alone cannot establish recovery of
the generating formula.

The [restricted search](residual.py) tries frequencies only on raw inputs
and products of two inputs among the current parents. It first fits a
linear and quadratic trend per input jointly on the search rows. For
each operand it subtracts the contributions of the other inputs from
the target before fitting a frequency. It found the sine of the right
product with a = 3.155, 3.17 and 3.14. It beat the unrestricted search
on 7 of 20 splits and remains experimental.

Each setting ran once on a separate warm-up seed. Fit order rotated
across measured seeds. Timings measure process CPU time for `fit` on
an Intel Core Ultra 7 155H with one BLAS thread and exclude prediction.

## Reproduce

From the repository root, with Python 3.14.7, NumPy 2.5.5, SciPy 1.18.1,
scikit-learn 1.10.0 and SymPy 1.14.0, run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
d=benchmarks/fitted_frequency
PYTHONPATH=src python "$d/study.py" > "$d/results.csv"
PYTHONPATH=src python "$d/friedman.py" > "$d/friedman.csv"
```

[Product records](results.csv) and [Friedman records](friedman.csv)
include the formulas for each fit.

## Selecting smaller equations

On [125 new splits of 25 datasets](validation.md), the frequency grid
with the one-standard-error rule reduced median equation size from 99.5
to 81.5 nodes on the 12 black-box datasets. Median test R² held at
0.670. On the 13 first-principles datasets median test R² fell from
0.989 to 0.966. The comparison uses the base grid with the best mean
validation score as its reference. All three grids and both rules
use the same splits.

## Release comparison

On all 1,430 items, the development defaults printed the same formulas
as the archived 0.9.0 defaults. Four configurations ran on every item.
`alpha` sets `parsimony_alpha=0.05`. `frequency` appends both frequency
operators to `fitted_ops`.

| Setting | Mean score, 12 real datasets | Mean terms | Equations with an irrelevant input, 40 trials | Exact stress recoveries, 180 trials |
| --- | ---: | ---: | ---: | ---: |
| Default | 0.692 | 13.58 | 27 | 180 |
| Alpha | 0.672 | 3.52 | 6 | 180 |
| Frequency | 0.706 | 14.17 | 25 | 180 |
| Frequency and alpha | 0.668 | 3.20 | 6 | 180 |

Each real dataset has five splits. The score is accuracy for breast
cancer and R² for the other eleven. On the first communities split the
frequency fit had one undefined prediction. All four scores for that
split use the same 597 of 598 test rows ([counts](common.json)).
The recorded full-split score is null when undefined.

Eyedata accounts for the mean score gain. Its mean R² rose from 0.321
to 0.505, with one split moving from 0.016 to 0.817. Across the other
eleven datasets the mean score fell from 0.726 to 0.724. On the
12-law Feynman panel, all four settings recovered the exact form in 40
of 60 fits. The frequency operators remain optional.

The [selector calibration](calibration.txt) is a separate study. At
nominal FDR 0.10 on 100 Gaussian designs, mean false discovery proportion
was 0.0183 with BY. Under the global null the full pipeline rejected
at least one null in 1 of 100 trials with BY and 7 with BH.

### Reproduce the comparison

The [compressed records](comparison.jsonl.gz) contain 5,720 fits.
Run from the repository root with the release comparison's Python
3.12.3, NumPy 2.5.4, SciPy 1.18.1, pandas 3.1.0, scikit-learn 1.9.1
and SymPy 1.14.0. Use the dataset caches of
[the release comparison](../release_comparison/PROVENANCE.md).
A search shared across configurations makes the recorded times
unsuitable for timing comparisons.

```bash
export PYTHONPATH="$PWD/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
d=benchmarks/fitted_frequency
python "$d/report.py" comparison  # read archived records
for study in designs stress suite highdim feynman junk; do
    python "$d/compare.py" "$study"
done
python "$d/rescore.py"
python "$d/report.py" comparison --pack
python benchmarks/selector_calibration.py
```

## Frequency limits

[The operand study](bounds.py) isolates frequency fitting on a product
of two uniform inputs. For each of 20 seeds, a linear model fits the
cosine and intercept on 1,000 rows and predicts 500 new rows. With no
frequency candidate it predicts the training mean. The alternative
grid tries 64 points spanning four cycles across the central 98% of the
training operand. The table counts fits with test R² above 0.99999.

| Operand and frequency | Current grid | Alternative grid |
| --- | ---: | ---: |
| Product, 4.7 | 20 | 20 |
| Product, 18 | 0 | 20 |
| Product + 10, 4.7 | 0 | 3 |
| One training value set to 20, 4.7 | 0 | 19 |

The alternative doubles the grid size and still struggles with an offset.
It is confined to this experiment. [Per-fit results](bounds.csv) come
from `PYTHONPATH=src python benchmarks/fitted_frequency/bounds.py`.
