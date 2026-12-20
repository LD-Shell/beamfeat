# Scoring candidates by partial correlation

The search ranks each candidate on the larger of two absolute correlations:
with the target, and with the target's residual on the features selected so
far. Only the target is residualised, so the second score equals the partial
correlation of the candidate and the target given the selected features,
times √(1 − R²) of the candidate on them. A candidate that overlaps the
selected features is marked down, however much of what they leave it
explains; `log(a)` beside `a` is the case `src/beamfeat/search.py` gives for
ranking on the larger of the two scores.

`partial_scorer.py` divides the factor out and scores the partial
correlation itself. With no features selected it gives the default's scores
(`check_identity.py`). It replaced the search's scorer, every other setting
left at its default, and was fitted beside the default on the release
comparison, the paper's comparison, real and wide panels, and Friedman #1.
It was not adopted: it gained nothing on real data, took up to twice the fit
time on the large wide datasets, and lost one exact law.

## Release comparison

The 1,430 items of `../release_comparison/` (`release.py`). The default fits
equal the stored 0.10.0 records on all 1,430.

| study | items | fits changed | partial scorer against the default |
| :-- | --: | --: | :-- |
| designs | 1,000 | 99 | pure-noise fits with any term 2 → 3 of 200; true term found 178 → 177 of 200 at signal to noise 1 |
| stress | 180 | 2 | exact recovery 1.00 in every cell, as before |
| feynman | 60 | 11 | `weighted_mean` 0.992 → 0.997, `distance_2d` 0.974 → 0.980; `relativistic_velocity` lost its exact law on 1 of 5 draws |
| suite | 120 | 20 | `friedman1` 0.796 → 0.831, better on all 5 splits; `california_housing` 0.686 → 0.690; the rest within 0.001 |
| highdim | 25 | 0 | none |
| junk | 40 | 4 | equations with a junk term 13 → 11 of 20 among independent junk, unchanged among correlated |

Fit time was 0.98 to 1.04 times the default's in each study.

## The paper's panels

The datasets and splits of `../paper_versions/PROTOCOL.md`, beamfeat's own
arm at its defaults. The comparison and wide panels use 75/25 splits 0 to 4
and estimator seed 0 (`panels.py`). The real panel is the suite above: 70/30
splits 0 to 4, the estimator's seed the split's. The default fits equal
`../rerun_0.9.0/results/highdim.json` on all 45 wide splits.

| panel | datasets | mean held-out R², default → partial | splits better / worse by more than 0.005 | fits unchanged | fit time |
| :-- | --: | :-- | :-- | :-- | --: |
| comparison | 9 | 0.8037 → 0.8056 | 3 / 8 | 32 of 45 | 0.97× |
| real | 6 | 0.6853 → 0.6860 | 2 / 0 | 24 of 30 | 0.95× |
| wide | 9 | 0.6684 → 0.6682 | 0 / 1 | 43 of 45 | 1.40× |

The comparison panel's gain is Friedman #1's, 0.772 → 0.801, and it varies by
split: +0.075 and +0.137 on two, −0.007 to −0.030 on three. Its real datasets
fell or held: concrete 0.854 → 0.847, boston 0.841 → 0.838, wine_red
0.354 → 0.352, diabetes unchanged. On the wide panel only blogfeedback changed
(0.529 → 0.527), while residualising every candidate on hundreds of input
columns took 1.4 times the default's CPU time over the panel, twice on
ct_slices.

## Friedman #1

The 20 seeds of `../fitted_frequency/friedman.py` (`friedman.py`): median
held-out R² 0.796 → 0.812, mean 0.796 → 0.815, better on 11 seeds and worse
on 3. The gains come from curvature on a selected product, such as
`exp(-3*(x0*x1))` beside `x0*x1`. The fitted frequencies gain more there: a
median of 0.911 with `sin_scaled` and `cos_scaled` (`../fitted_frequency/`).

## The lost law

`lost_law.py` records each depth's beam on `relativistic_velocity` draw 0.
The two depth-1 beams differ in one place: the default keeps `x0 + x1`, the
partial scorer `x0 * x1`. `x0 + x1` lies in the span of the inputs, so its
score against the residual is zero under either scorer, and the partial
scorer ranks `x0 * x1` above it. Without `x0 + x1` the search does not build
`(x0 + x1) * 1/((x0 * x1) + 1)`, and the held-out R² falls from 1.000000 to
0.998261.

## Reproduce

With beamfeat 0.10.0 installed, from this folder:

```bash
python -I check_identity.py
for s in designs stress feynman suite highdim junk; do python -I release.py $s; done   # --part i/n splits a study
cat results/release/*.jsonl | gzip -n > results/release.jsonl.gz
(cd ../additional_experiments && python fetch_data.py --all)   # the four larger wide datasets
python -I panels.py && gzip -n results/panels.jsonl
python -I friedman.py && gzip -n results/friedman.jsonl
python -I lost_law.py
python -I report.py > results/report.txt
```

`results/report.txt` holds every table above and the checks against the
stored runs.

## Environment

beamfeat 0.10.0's source, Python 3.12.3, numpy 2.5.5, scipy 1.18.1,
scikit-learn 1.10.0, pandas 3.1.2, sympy 1.14.0 and joblib 1.6.0, one BLAS
thread per process, on a 22-core Linux machine running other jobs, so fit
times compare only within a study. Rerun from this folder, `friedman.py`, the
comparison panel, tecator's wide splits and the release comparison's junk and
Feynman studies gave the recorded fits again.
