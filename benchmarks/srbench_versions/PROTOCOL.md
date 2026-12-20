# Beamfeat on the SRBench 2025 panel

Compare the released v0.9.0 tag and the 0.9.1 development tree at d0a741a.
This panel is exploratory. Earlier studies used these datasets with
different splits. Freeze the rules below before any outer predictions.
No result will change the package defaults.

## Pairing

Use all 25 datasets locally available from the two SRBench 2025 tuning
tracks. Use entries 11 through 15 of the SRBench seed list (29802, 21575,
11964, 11284 and 22118) for the 75/25 splits and the estimator. Use
the same raw columns, targets, category detector and fallback in both
versions. Report undefined predictions separately. Use one thread for
each fit and the same Python, numerical libraries and hardware.

## Training choices

The shared grid follows the six settings in the local SRBench wrapper,
including the final default entry. Each version tunes independently.
Choose the highest unweighted mean validation R² on three consecutive
folds of the shuffled outer training set. Use two folds when only four
training rows are available, so each validation fold has two rows.
Break ties by grid order. Automatic category detection sees only the
rows of the current fit. If it finds no columns, share the identical
fold fit. Preserve original indices for ties and refit category detection
on the full training partition.

| Index | Settings added to the default |
| ---: | :-- |
| 0 | Depth 3 |
| 1 | Depth 3 and beam width 100 |
| 2 | Automatic categories |
| 3 | Depth 3 and automatic categories |
| 4 | Depth 3, beam width 100 and automatic categories |
| 5 | None |
| 6, 7 | Compact at depths 2 and 3 |
| 8, 9 | Minimal at depths 2 and 3 |
| 10, 11 | Add fitted sine and cosine at depths 2 and 3 |

The primary comparison is 0.9.0 with entries 0–5 against 0.9.1 with
entries 0–11. Compare entries 0–5 across versions to isolate the
release change. Report both untuned defaults too.

Secondary comparisons use the same validation results. For both grids,
try the smallest mean full equation within 0.005 mean validation R²
of the best, breaking size ties by higher score and then original order.
For a lower-cost 0.9.1 alternative compare entries 0, 2, 5, 6, 8, 10.
This keeps one deep setting and exchanges wider searches for shallow
fits with new options. It has the same number of nominal settings as
the wrapper. Runtime still needs measurement.

Freeze all choices for a split before predicting its test responses.
Refit each distinct winning setting once on that entire training split.
Retain failed splits for investigation. Require complete records before
reporting. Use the training mean for undefined rows as in the wrapper.

## Measures

Count all node occurrences in the wrapper's unrounded SymPy equation,
including coefficient products and intercept. Also report the term
count, held-out R², RMSE, MAE, test rows requiring fallback and timing.
Record the two native 0.9.1 displays separately. They may retain products
that SymPy combines when exporting through the wrapper.

Use process CPU seconds for fitting and for the sum of fold fits, fold
prediction and scoring, and one final fit. Charge equation export on
folds only to the rules that use size. Exclude data loading, orchestration
and reporting. Attribute the full cost to each rule if evaluated alone.
Keep elapsed fit seconds for diagnosing machine load. Time prediction
on the test batch separately.

Summarize each dataset by the median of five splits. Report track medians,
track means over the dataset medians, and paired changes on individual
splits. Use the 0.005 tolerance to count gains and losses. Resample
whole datasets within each track 10,000 times for descriptive percentile
intervals of the mean paired R² change. Inspect worst splits and the
training choices behind the largest regressions. A high score by itself
does not establish symbolic recovery.
