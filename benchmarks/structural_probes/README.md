# A product of powers before beam search

On 119 noise-free Feynman datasets and three seeds per dataset, a
multiplicative proposal improved held-out prediction on ten laws. This
experiment measures prediction. It does not check symbolic equivalence.

| Measure | Default | Product first |
| --- | ---: | ---: |
| Test R² > 0.999 | 129/357 | 159/357 |
| Test R² > 0.999999 | 97/357 | 127/357 |
| Mean test R² | 0.9468 | 0.9494 |
| Median terms | 5 | 3 |
| Undefined test predictions | 0 | 0 |

At the 0.999 threshold the shortcut gained 30 fits and lost none.
All three draws improved on the same ten laws. For example, the
first draw of `feynman_III_19_51` rose from 0.735 to above 0.999999
with the single term x₀x₁⁴/(x₂²x₃²x₄²).

## Procedure

Each seed (0, 1, 2) samples up to 10,000 rows and assigns 75% to training.
The proposal uses only the search partition within training. It requires
positive inputs and a nonzero target of one sign.

1. On alternating search rows, regress the centered log absolute target
   on the centered log inputs. Require full column rank and at least 20
   fitting rows per coefficient, including the intercept.
2. Round every exponent to a fraction with denominator at most four.
   Each exponent must move by at most 0.001 and have magnitude at most
   six after rounding.
3. Fit a single multiplier on these rows. On the other search rows,
   require the prediction error norm to be at most 0.0001 times the
   centered target norm.
4. If the proposal qualifies, submit this one term to the usual held-out
   permutation screen. Otherwise use the default pipeline. Identical
   fallback fits share the default record.

The criterion qualified 38 laws on all three draws. It qualified none
of 357 draws after adding Gaussian noise at 1% of target RMS, none at
10% and none with permuted targets. These controls tested the proposal
alone. The shortcut is experimental and adds no estimator setting.

## Reproduce

Use the regression files in the local dataset cache described in
[the wider benchmark](../equation_default/wider/README.md). The run used
Python 3.12.3, NumPy 2.5.4, SciPy 1.18.1, pandas 3.1.0 and scikit-learn
1.9.1. From the repository root run

```bash
export PYTHONPATH="$PWD/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CACHE="$PWD/benchmarks/equation_default/wider/pmlb_cache"
python benchmarks/structural_probes/power.py
python benchmarks/structural_probes/report.py
```

The runner resumes from [power.jsonl](power.jsonl). Use a fresh copy
without that file for a new run.
