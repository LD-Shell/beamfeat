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

| Setting | Median test R² | Mean test R² | Median terms |
| --- | ---: | ---: | ---: |
| Default | 0.796 | 0.796 | 11 |
| Fitted | 0.911 | 0.902 | 15 |

Test R² increased on 20 of 20 paired splits. The median paired increase
was 0.105, with a range of 0.020 to 0.195. The fitted equations often
used several trigonometric terms. Prediction accuracy alone cannot
establish recovery of the generating formula.

## Reproduce

From the repository root, with Python 3.14.7, NumPy 2.5.5, SciPy 1.18.1,
scikit-learn 1.10.0 and SymPy 1.14.0, run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONPATH=src python benchmarks/fitted_frequency/study.py > results.csv
PYTHONPATH=src python benchmarks/fitted_frequency/friedman.py > friedman.csv
```

[Product records](results.csv) and [Friedman records](friedman.csv)
include the formulas for each fit.
