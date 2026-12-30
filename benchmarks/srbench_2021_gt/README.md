# SRBench 2021 ground-truth problems

**With one fixed setting over all ten seeds, beamfeat 0.10.0 found the exact
formula more often than any of SRBench 2021's 14 published methods at target
noise 0.001 and 0.01. It was level with DSR and gplearn at noise 0.1, and
second to AI Feynman at noise 0.** The runs here follow SRBench 2021's protocol
and are set beside the results SRBench published for its methods; SRBench
itself has not run beamfeat. Its current edition, SRBench 2025, has other
problems and methods; [`srbench_versions/`](../srbench_versions/README.md)
runs beamfeat on part of that panel.

## What was run

The 130 ground-truth datasets of SRBench 2021 (116 Feynman, 14 Strogatz) from
PMLB, at target noise 0, 0.001, 0.01 and 0.1. Split, subsample and noise follow
SRBench 2021 (tag `v2.0`, `experiment/evaluate_model.py`). The seed gives a 75/25
split. On a dataset of more than 10,000 rows, 10,000 training rows are then
drawn with replacement, from a second stream of the same seed that also gives
the noise. A drawn row can therefore appear in both the search and the selection
rows of a fit, on 4,640 of the 5,200 splits: SRBench's test scores stand, but
beamfeat's FDR statement, which needs independent rows, does not apply to them.
Noise of
`level × RMS(y_train)` goes on the training targets only, and the test targets
stay noiseless. SRBench turns scaling off on these datasets. Noise scaled by
`std(y_train)` instead would be smaller wherever the target has a mean: the
ratio has median 1.5 over the 130 datasets and exceeds 2 on 38
([`noise_ratio.csv`](noise_ratio.csv)).

A formula is exact under SRBench's symbolic test: the model, rounded to three
decimals, differs from the true one by a constant or a constant factor. Here it
is applied to the factored export (`sympy_equation(simplify=True)`) by this
folder's own code, which also simplifies the ratio before the last rounding.
SRBench's program and this one do not agree on every formula, and a check that
runs out of time counts as not exact. Accuracy
is R² above 0.999 on the test rows.

SRBench gave each published method one setting for every ground-truth problem:
the one its black-box tuning chose most often
(`postprocessing/pick_best_params.py`). The same rule gives beamfeat
`d3_trig`, the setting cross-validation chose most often on SRBench 2021's
black-box problems in an earlier tuning run, which is not archived here:

```python
from beamfeat import BeamFeatRegressor
from beamfeat.search import DEFAULT_FITTED

BeamFeatRegressor(max_depth=3, fitted_ops=tuple(DEFAULT_FITTED) + ("sin_scaled", "cos_scaled"))
```

[`run_fixed.py`](run_fixed.py) fits it at all ten of SRBench's seeds, 1,300
fits per noise level, as many as each published method has. At seed 860,
[`run_srbench.py`](run_srbench.py) also chooses among five settings by
three-fold cross-validation on the training rows: `default`, `d3`
(`max_depth=3`), `d3_w100` (also `beam_width=100`), `d2_trig` (the trig
operators at depth 2) and `d3_trig`. `shared3` chooses among the first three,
`trig5` among all five, and `trig5_small` takes the smallest equation within
0.005 R² of `trig5`'s best.

## Ten seeds, fixed `d3_trig`

Rates follow SRBench's ground-truth analysis
(`postprocessing/groundtruth_results.ipynb`): a method's rate on each law over
the seeds it has, then the mean over the laws it has. Ranks count the 14
published methods with a strictly higher rate. The 95% intervals resample the
130 laws 10,000 times, as the error bars of SRBench's figures do, and the
interval for the gap is paired. "Seeds ahead / tied / behind" compares beamfeat
with the best published method at each seed.

| Noise | Exact | 95% interval | Per-seed range | Rank | Seeds ahead / tied / behind | R² > 0.999 (rank) |
| --: | --: | --: | --: | --: | --: | --: |
| 0 | 43.3% | 34.9–51.5% | 41.5–44.6% | 2/15 | 0 / 0 / 10 | 53.8% (7/15) |
| 0.001 | 42.6% | 34.3–50.7% | 41.5–44.6% | 1/15 | 10 / 0 / 0 | 53.8% (6/15) |
| 0.01 | 40.6% | 32.5–48.6% | 36.9–43.1% | 1/15 | 10 / 0 / 0 | 53.8% (6/15) |
| 0.1 | 20.3% | 14.7–26.2% | 15.4–23.1% | 1/15 | 7 / 1 / 2 | 52.9% (3/15) |

| Noise | Best published | Gap, points (95% interval) | Laws: beamfeat more / it more / same |
| --: | :-- | --: | --: |
| 0 | AI Feynman 52.6% | −9.3 (−16.1 to −2.7) | 14 / 24 / 90 |
| 0.001 | AI Feynman 31.9% | +10.7 (+3.0 to +18.1) | 51 / 22 / 56 |
| 0.01 | AFP_FE 20.0% | +20.6 (+15.0 to +26.1) | 58 / 10 / 62 |
| 0.1 | DSR 16.6% | +3.7 (−4.2 to +11.7) | 35 / 23 / 72 |

The last column sorts the laws the published method has by which of the two
solves them at more seeds. At noise 0.001 and 0.01, beamfeat is ahead of every
published method at all ten seeds, and the interval for the gap excludes zero.
At noise 0, AI Feynman is ahead at every seed. At noise 0.1 beamfeat has the
highest mean, but the interval for the gap to DSR includes zero, gplearn
(15.8%) is ahead at seeds 14423 and 21962, and DSR ties at seed 16850: level
with both. On accuracy, R² above 0.999, six published methods are ahead at
noise 0, five at 0.001 and 0.01, and two at 0.1.

The published results have gaps. At noise 0, 11 of the 14 methods have no
results for seeds 4426 and 21962, so they are averaged over eight seeds. AI
Feynman lacks 67 to 197 of its 1,300 rows at each level, FEAT up to 98, and
gplearn and MRGP fewer than 20. SRBench leaves missing rows out, as here.
Counting them as failures lowers AI Feynman to 49.5% at noise 0 and changes no
rank.

The median fit took 14 to 24 s of CPU per law at each noise level, the longest
62 s, on one core. Each seed has 8 to 12 laws below R² 0.9.

## Seed 860, with cross-validation

| Noise | Exact, `trig5_small` | Rank | Exact, `d3_trig` fixed | Best published at seed 860 | R² > 0.999, `trig5_small` (rank) |
| --: | --: | --: | --: | :-- | --: |
| 0 | 58/130 (44.6%) | 2/15 | 58/130 | AI Feynman 55.6% | 53.1% (6/15) |
| 0.001 | 57/130 (43.8%) | 1/15 | 58/130 | AI Feynman 36.6% | 53.1% (6/15) |
| 0.01 | 54/130 (41.5%) | 1/15 | 55/130 | AFP_FE 21.5% | 51.5% (7/15) |
| 0.1 | 31/130 (23.8%) | 1/15 | 30/130 | gplearn 15.0% | 53.8% (3/15) |

Exact solutions for the other strategies at noise 0 / 0.001 / 0.01 / 0.1:
`trig5` 45.4% / 44.6% / 42.3% / 23.8%, `shared3` 40.0% / 39.2% / 36.9% /
21.5%, and `default` 26.9% / 26.9% / 25.4% / 14.6%. Cross-validation and the
fixed setting solve almost the same laws, 57, 57, 54 and 30 in common, and
the fixed setting takes far less CPU: a median of 13 to 25 s per law, against
130 to 211 s. On the 119 splits where cross-validation chose
`d3_trig`, the fixed run gives the identical model and R².

## Limits

- Seed 860 flatters beamfeat at noise 0.1. Its margin over the best published
  method was +8.1 points there, against −3.4 to +7.7 at the other nine seeds,
  and it was the weakest seed for the published methods. The cross-validated
  strategies ran at seed 860 only.
- `trig5_small` was defined after an earlier run on these datasets. `shared3`,
  which predates it, also ranks first at the three noisy levels at seed 860.
- The fitting times are not comparable with the published ones, which were
  measured on other hardware ([`report.md`](report.md) shows their medians).
- The symbolic check runs under a two-second alarm and is not always
  reproducible. One archived verdict marked a model exact that is not: on
  `feynman_test_18` at seed 23654 and noise 0.01, with R² 0.989. It has been
  corrected. Rechecked with a 20-second limit, every other archived exact
  verdict held, 1,909 in the fixed run and 206 in the selection run.

## Reproduce

Python 3.12.3, beamfeat 0.10.0, numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1,
pandas 3.1.0 and SymPy 1.14.0, one BLAS thread per worker. The scripts use
Linux process accounting and multiprocessing with fork. Run from this folder.
`fetch_published.py` downloads SRBench's published results (79 MB, GPL-3.0)
and needs pyarrow. The CSV it writes is not kept here.

```bash
python -I fetch_published.py      # writes pub_2021_gt.csv from SRBench v2.0
python -I records.py unpack       # the archived runs and the scorers' caches
python -I analyze_srbench.py --suite 2021_gt --out report.md
python -I score_fixed.py --config d3_trig > score_fixed_10seeds.txt
```

The archive holds every fit and the cached symbolic checks, so the two scorers
need no data and finish in seconds. To fit again, download the 130 datasets
(500 MB) and run the two runners. Finished splits are skipped, so remove
`runs/` first or keep a run's records separate. `records.py pack` updates the
archive afterwards.

```bash
python -I fetch_data.py           # PMLB files into data/, checked by SHA-256
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -I run_srbench.py --suite 2021_gt --version 0100 --workers 8
python -I run_fixed.py --config d3_trig --workers 8 \
  --seeds 860,4426,5390,14423,15795,16850,21962,23654,28020,29910
python -I noise_ratio.py
```

Set `SRBENCH_GT_DATA` to use a data folder elsewhere. The selection run took
11,206 s for 519 of its 520 fits, the fixed run 1,310 s at seed 860 and
12,171 s at the other nine seeds, all on 8 workers, with no failed fit
([`logs/`](logs)). Refitting four of the archived splits from this folder
gave identical models and scores.

## Files

- [`records.jsonl.gz`](records.jsonl.gz): every fit's record, one JSON line per
  file of `runs/`, with the scorers' caches.
- [`report.md`](report.md): `analyze_srbench.py`'s tables at seed 860, with the
  top published methods' sizes and times.
- [`score_fixed_10seeds.txt`](score_fixed_10seeds.txt): `score_fixed.py`'s
  output, the source of the tables above.
- [`gt2021_true_models.json`](gt2021_true_models.json): each dataset's true
  formula and group, as SRBench's results give them.
- [`data_sha256.json`](data_sha256.json): the SHA-256 of each PMLB file used.
