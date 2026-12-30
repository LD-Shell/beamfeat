# Provenance

Added after the paper was published. The paper's high-dimensional study
compared beamfeat on tecator with ridge regression, a random forest and
LightGBM; a reader from chemometrics will ask for that field's own methods,
partial least squares on preprocessed spectra and kernel methods, and this
folder supplies them. The paper and its archived runs are unchanged.

## Data and splits

`benchmarks/additional_experiments/data/tecator.csv`: 240 samples recorded on
a Tecator Infratec Food and Feed Analyzer, 100 absorbance channels from 850
to 1048 nm in 2 nm steps, fat content in percent; it is redistributed under
the permission note in `data/TECATOR_PERMISSION.txt` there. Column `xk` of a
formula is channel `k + 1`, at 850 + 2k nm.

Three protocols:

- the random splits of `benchmarks/additional_experiments/bench.py`:
  `train_test_split(test_size=0.25, random_state=split)` for splits 0 to 4,
  which gives 180 training and 60 test rows;
- the same five seeds with the rows of each distinct spectrum kept together
  (`run.py --grouped`, on 0.11.0): the 240 rows hold 216 spectra, so the random
  splits put copies of some training rows in the test set;
- the split of the data's documentation (StatLib), whose sample order the
  CSV keeps: samples 1 to 172 (the sets C and M) to train, 173 to 215 (T) to
  test, and the extrapolation sets E1 (216 to 223) and E2 (224 to 240).
  beamfeat is fitted with seeds 0 to 4 there and quoted as their average.
  `results_0.6.1.jsonl` holds release 0.6.1 at its defaults on this split,
  fitted by `run.py --release` in the release comparison's 0.6.1
  environment, for what 0.7.0's denominator guard changed.
  `results_0.8.2.jsonl` holds release 0.8.2 (from PyPI), on the raw
  channels and on second-derivative spectra, for what 0.8.3 changed, and
  `results_0.8.3.jsonl` release 0.8.3 (from PyPI), for what 0.9.0 changed.

## Environment

beamfeat 0.9.0, run from its branch, which called itself 0.9.0.dev0 and had
the code of tag `v0.9.0`, with the stack of `benchmarks/release_comparison/`:
Python 3.12, numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1, pandas 3.1.0,
one BLAS thread. Every model is seeded or deterministic, so a rerun on the
same stack reproduces `results.jsonl`.

The run before this one used 0.7.0, whose fits 0.8.0 and 0.8.2 give. Rerun
with 0.8.3, 65 of its 72 records were identical: every baseline, and
beamfeat on the raw channels with each of its settings. The other seven
were beamfeat on second-derivative spectra, on 4 of the 5 seeds of the
documented split and 3 of the 5 random splits: from 0.8.3 an input column
used as a denominator needed only 1% of its range from zero, so a
derivative channel could be a denominator where 0.7.0's margin ruled it out
(`benchmarks/denominator_guard/`). Rerun with 0.9.0, which asks such a
column for twice the mean gap between its ten values nearest zero as well,
71 of the 72 are 0.8.3's; the other is beamfeat on second-derivative
spectra, seed 2 of the documented split, whose E1 error fell from 2.22 to
1.45 (`benchmarks/denominator_gaps/`).

```bash
uv venv --python 3.12 venv
uv pip install --python venv -e . numpy==2.5.4 scipy==1.18.1 scikit-learn==1.9.1 \
  pandas==3.1.0
cd benchmarks/tecator_chemometrics
OPENBLAS_NUM_THREADS=1 ../../venv/bin/python run.py
OPENBLAS_NUM_THREADS=1 ../../venv/bin/python run.py --grouped   # about a minute on five cores
../../venv/bin/python report.py > REPORT.md
```

## Limits

Five splits of 240 samples, and tuning grids of this folder's choosing; a
wider grid or another preprocessing can move a baseline. E1 has 8 samples, so
its errors show what can happen beyond the training data rather than measure
it precisely. The random forest
and LightGBM rows are the paper's Table 6 figures, not rerun here. beamfeat's
derivative window is fixed at 15, where the baselines' windows are tuned.
