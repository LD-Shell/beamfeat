# The documentation's figures, rerun on 0.9.0

`docs/benchmarks.md` and `docs/guarantees.md` quoted figures from runs made
on releases 0.3.0 to 0.8.3. Each study they quote was rerun on 0.9.0 at its
defaults, or checked against a 0.9.0 run that already existed. This file
lists which, and where the records are.

## What was rerun

| study | records | what moved |
| :-- | :-- | :-- |
| high-dimensional study, beamfeat's arm (`additional_experiments/bench.py highdim beamfeat 5`) | `results/highdim.json`, `results/highdim.log` | blogfeedback 0.415 → 0.529, riboflavin 0.544 → 0.389 (the paper's figures); the rest within 0.01. On blogfeedback, splits 0 and 1, `magnitude_slots=0, fitted_ops=()` gives the paper's 0.349 and 0.354, and `magnitude_slots=0` alone 0.583 and 0.463: the gain is the fitted constants' |
| `run_benchmarks.py --suite all --methods ridge lightgbm beamfeat` | `results/suite.csv`, `results/suite.log` | beamfeat no longer leads on tips (ridge does) and is level with LightGBM on mpg; Friedman #1 0.770, threshold_step 0.845; recovery unchanged |
| `selector_calibration.py` | `results/selector_calibration.log` | nothing |
| `parsimony_cost.py`, four studies | `../parsimony_cost_defaults/` | Friedman #1 decomposition: the pipeline reaches 0.798 |
| `extrapolation_warning/study.py` | `../extrapolation_warning/results/fits_0.9.0.jsonl.gz` | nothing: the same 13 rows flagged, 6 of large error |
| `three_settings/run.py`, four settings | `results/three_settings/` | nothing the documentation quotes: the same fits but on one threshold_step split and one communities split, as in the release comparison. The archived 0.8.3 records stay in `../three_settings/`, whose fit times were measured on an idle machine |
| `search_stress/stress.py`, the 48 cells of the magnitude-slot grid at the defaults | `../search_stress/results/defaults_0.9.0/` | one fit of 2,400: `x0*x1` among 300 Gaussian columns printed `exp(0.018*(x0 * x1))` (1.00 → 0.98); the sum law stays at 0.88; no term from unrelated columns. Times are from a shared machine |

The nine search-stress cells that the guide and the benchmarks page quote
with fitted constants and magnitude slots off come from 0.8.3's rerun
(`../rerun_0.8.3/`); rerun on 0.10.0, every fit is the same
(`../search_stress/results/slots_off_0.10.0/`).

The other baselines (ridge, random forest, LightGBM on the high-dimensional
data; autofeat, OpenFE, knockpy, featuretools) do not depend on beamfeat's
release, and the page keeps their archived figures. The tecator
chemometrics study and the release comparison already had 0.9.0 runs.

## How it was run

Python 3.12.3, one BLAS thread per process, on a 22-core Linux machine
shared with other jobs (so the times are not comparable with archived ones).

All runs used beamfeat 0.9.0 from cbeb75f, scipy 1.18.1, joblib 1.6.0
and sympy 1.14.0.

| Studies | numpy | scikit-learn | pandas |
| :-- | :-- | :-- | :-- |
| Suite, high-dimensional data, three settings, extrapolation and stress grid | 2.5.4 | 1.9.1 | 3.1.0 |
| Selector calibration and parsimony cost | 2.5.5 | 1.10.0 | 3.1.2 |

The suite used LightGBM 4.7.0. The high-dimensional study ran in four
groups of datasets (`DATASETS=...`). Rerunning these two studies on the
release comparison's stack left all reported scores unchanged at the
precision shown.

```bash
cd benchmarks
python run_benchmarks.py --suite all --methods ridge lightgbm beamfeat --output rerun_0.9.0/results/suite.csv
python selector_calibration.py > rerun_0.9.0/results/selector_calibration.log
(cd additional_experiments && python fetch_data.py --all &&
 python bench.py highdim beamfeat 5 ../rerun_0.9.0/results/highdim.json)
for s in calibration core feynman friedman; do
  python parsimony_cost.py --only $s --out parsimony_cost_defaults/$s
done
(cd extrapolation_warning && python -I -B study.py --out results/fits_0.9.0.jsonl --workers 4)
(cd three_settings && for s in default parsimony_alpha input_test both; do python run.py $s & done; wait;
 python run.py rescore; python report.py > REPORT.md)   # run on a copy; records in results/three_settings/
(cd search_stress && for f in '--sizes 500 --noises 0.1' '--widths 300 --sizes 2000' \
   '--laws triple --dists unif,gauss --widths 20,100 --noises 0.01'; do
   python stress.py --workers 4 --setting 'defaults (0.9.0)' --beams 50 --out results/defaults_0.9.0 $f; done)
```
