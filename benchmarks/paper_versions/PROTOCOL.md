# Comparing tuning rules on the Beamfeat paper datasets

Use v0.9.0 and 0.9.1.dev0 at d0a741a and the
[previous grids](../srbench_versions/PROTOCOL.md). The primary new
rule adds fitted sine and cosine at depths 2 and 3 to the six shared
settings. Of these eight settings (indices 0–5, 10, 11), choose the
smallest mean unrounded equation within 0.005 mean validation R² of
the best. Break ties by higher validation R², then grid order.
Also score the same eight settings by validation R² alone to separate
the effect of the size rule. Keep every earlier comparison including
the untuned controls. Do not change any estimator defaults.

## Datasets

- Use the 25 datasets from [the main suite](../run_benchmarks.py)
  including the six robustness problems. Use the paper's 70/30 split
  with seed 0 and add seeds 1–4 as in the release comparison. Report
  seed 0 separately. Set the estimator seed to the split number.
  Report the binary classifier separately by accuracy, with the
  shared grid and the added frequency options. Compact and minimal
  are regressor presets. Count nodes of the binary logit.
- Use [the nine comparison datasets](../independent/bench.py) and
  [all nine wide datasets](../additional_experiments/bench.py)
  with their original caps, 75/25 splits 0–4 and estimator seed 0.
  Use the regressor as shipped, with an outer training sweep.
- Use the [twelve physics equations](../feynman_panel.py) at 0.1%
  training noise, 500 training and 500 noiseless probe rows. Draw 0
  is the original panel. Use the release comparison's next four
  draws and estimator seed 0. Tune the grid in place of the original
  fixed depth and width. Report R² above 0.999 and the panel's
  proportional term check where a reference is supplied.
- Replay the existing SRBench inner folds for the two eight-setting
  rules. Reuse identical final fits and run missing winners on the
  original rows. These exploratory results helped motivate the
  eight-setting grid. Keep them separate from the paper results.

## Selection and measurement

Use three consecutive folds on each shuffled outer training set,
including the physics samples in draw order. Keep the original
two-fold exception for Kepler in the SRBench replay. Detect categories
on the current fit only. Reuse equivalent settings within a fold
when there are no categorical columns. Select nominal grid indices,
then refit on the entire outer training partition. Confirm the same
source and row digests for both versions. Lock the choices from the
fold records before outer scoring. The classifier uses mean validation
accuracy with the same 0.005 allowance for the smaller rule.

Use the prior wrapper's training-mean fallback and count affected
predictions. For the classifier use its majority fallback. Check
column recovery and distractor-only terms on the paper's marked
synthetic datasets. Use its ten core accuracy problems, which
include the linear control and exclude heavy-tailed noise and
Friedman 1. Keep these measures distinct from symbolic recovery.

For paper datasets report mean split R² on each dataset, then average
these means per panel. Summarize size and time by medians of dataset
medians. Use full unrounded equation trees with coefficients and
intercepts, before text conversion. Use the existing SRBench
aggregation on that panel. Timing is single-thread process CPU time
per fit under concurrent load. Include validation scoring and any
equation export required for selection, then one full training fit.
Compare paired split gains and losses beyond 0.005 against tuned
0.9.0. Give descriptive 95% intervals by resampling whole datasets
10,000 times within each panel. Repeated splits reuse data and some
studies overlap. Avoid treating them as independent evidence.

These are exploratory comparisons. The estimator's screening scope
for a fixed configuration does not establish FDR control after
selection among configurations using the same training data.
