# Choosing equation size at refit

The main question is whether the equation returned to a user is smaller
when selection measures size after fitting on all training rows. Use
the 0.9.1.dev0 estimator at d0a741a, the [paper studies](../paper_versions/PROTOCOL.md)
and the [SRBench folds](../srbench_versions/PROTOCOL.md).
All of these data have been examined before. This is a paired exploratory
study. Keep the defaults fixed.

Use the earlier grid order. Presets 3 contains the unmodified default,
compact and minimal at depth 2, indices 5, 6 and 8. Also report these
three presets separately without cross-validation. The API calls the
first setting `default`. The classifier has no regression presets
and remains a separate result in the earlier report.

| Grid | Candidate indices |
| --- | --- |
| Presets 3 | 5, 6, 8 |
| Shared 6 | 0–5 |
| Trig 8 | 0–5, 10, 11 |
| Expanded 12 | 0–11 |
| Shallow 6 | 0, 2, 5, 6, 8, 10 |

For each grid, compare three rules on identical training scores.

1. **Score** maximizes mean validation R². Resolve exact ties by grid order.
2. **Fold size** minimizes mean fold-equation nodes within 0.005 R²
   of the highest mean validation R².
3. **Refit size** uses the same eligible set. Fit those configurations on
   the entire outer training split and choose the smallest actual equation.

Both size rules break ties by higher mean validation R² and then grid
order. Use the complete wrapper expression tree before text conversion.
Detect category columns only on the rows of the current fit. Identical
parameterizations can share a fit. Preserve all nominal grid positions,
including when training and validation alias maps differ.

Use the archived inner folds. Fit the union of eligible settings anew.
Keep each fitted estimator in memory until the choices are locked, then
score the selected objects on the outer test rows. Check earlier winners
against their prediction digests. Use the existing training-mean fallback
and count undefined predictions. Check symbolic equivalence after
selection using the physics panel's proportional term criterion.

Compare refit size directly with fold size on each split. It must never
increase the node count. Report how often it reduces nodes, paired R²
changes, extremes, symbolic reversals, and cost. Charge each strategy
its own fold training and scoring cost, equation exports needed to
compare sizes, and every distinct full-training fit it requires. The
selected fit is already available. No extra final fit is needed.
Keep the previous comparison with tuned 0.9.0. Separate CPU measurements
for different runs can be sensitive to load.

Use the previous 0.005 tolerance for split wins and losses. Resample
whole datasets within each panel for descriptive 95% intervals. Keep
the two versions of Friedman 1 and diabetes in their original panels.
Use aggregate counts as descriptive summaries only. Look for recurring
savings across panels, median paired R² loss at most 0.005, mean loss
at most 0.002, no individual loss over 0.05, no net physics recovery
loss and at most 20% additional CPU versus fold size. These are pilot
criteria for further investigation. A change to a general default would
require independent validation. This experiment makes no claim about
FDR control after selecting a configuration on the same training sample.
