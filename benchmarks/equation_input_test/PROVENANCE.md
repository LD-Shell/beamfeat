# Provenance

What `REPORT.md` and `CLASSIFICATION.md` measured, on what, and how to repeat it.

## Settings and items

| setting | parameters |
| :-- | :-- |
| default | none |
| `input_test` | `input_test=True` |
| `equation` | `input_test="equation"` |

`run.py` fits the three on every item of the studies of
`benchmarks/release_comparison/` (designs, stress, Feynman panel, suite,
high-dimensional, junk), with its data, rows, splits, seeds and measures, the
search shared within an item. `equation` is for regression only and is
recorded as skipped on breast_cancer. `perf.py` times the release
comparison's 8 perf items, 3 repetitions, each fit in a fresh process.

`run_classification.py` fits the default, `input_test=True` and the same test
with a frozen logistic model (`prototype.py`; beamfeat does not offer it) on
25 classification designs, 30 seeds each, and on 7 real datasets, 5 splits
each. Its docstring lists the designs.

## How the records were made

The records in `results/` were made with `prototype.py`, the code the option
was measured as, before it was built into beamfeat; their `equation` rows
were then renamed from the prototype's name. `check_identity.py` fits
`prototype.py`'s regressor and beamfeat's `input_test="equation"` on 21 items
across the six studies: at commit 9844b0c, which added the option, the terms
and coefficients are the same on all 21.
The `default` and `input_test` rows are beamfeat 0.8.2's. `IDENTITY.txt` is the check's output at that commit.

## Environment

beamfeat 0.8.2 plus the option. Python 3.12.3, numpy 2.5.5, scipy 1.18.1,
scikit-learn 1.10.0, pandas 3.1.2, joblib 1.6.0, sympy 1.14.0. Machine:
Linux, 22 cores, 15 GB of memory. The studies ran in parallel, one process
each, one BLAS thread per process; the perf runs ran alone, on a quiet
machine.

## To rerun

```bash
cd benchmarks/equation_input_test
for s in designs stress feynman suite highdim junk; do
  OPENBLAS_NUM_THREADS=1 python run.py --study $s &
done
for s in designs real; do
  OPENBLAS_NUM_THREADS=1 python run_classification.py --study $s &
done
wait
python perf.py
python report.py
python classification_report.py
python check_identity.py
```

`--part i/k` splits a study across processes. The two run scripts skip the fits
whose records are already in `results/`; move that folder away first to run them
again. A rerun with the current release gives slightly different records: 0.11.0
gives the same terms as `prototype.py` on 19 of the 21 items of
`check_identity.py`.
