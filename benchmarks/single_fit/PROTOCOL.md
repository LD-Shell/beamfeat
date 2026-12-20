# One fit per preset

The goal for Balanced is a single fit with mean and median held-out
R² within 0.005 of the tuned v0.9.0 reference and at most three times
the total CPU of the current default. Prefer a cost below twice the
default. Check the paired differences on each panel separately. A single
split loss over 0.05 or a dataset mean loss over 0.025 needs investigation.
A mean loss over 0.002 against the incumbent, new severe errors, reduced
form recovery or a failed screening check weigh against replacing it.

Run the 15 fixed configurations in [settings.py](settings.py) on the
same rows and with the same estimator seeds, including the three stock
presets. Compare depths 2 and 3 with and without fitted sine and cosine
within each preset. A, B, C, D, E and F are the proposed depth 3,
depth 2 with frequencies, depth 3 with frequencies, depth 3 with
frequencies at width 25, depth 2 with frequencies at width 100, and
depth 3 at width 100. Include plain depth 2 at width 100 as a control.
Compact uses 25. Minimal keeps its two node penalties. Use the unmodified
0.9.1.dev0 code at d0a741a. Preserve the original split, screening,
fit and fallback rules.

Use the [paper](../paper_versions/PROTOCOL.md) and [SRBench](../srbench_versions/PROTOCOL.md)
splits only for exploratory comparisons. Refit every fixed setting
including controls in randomized order within problem size, with one
numerical thread per worker. Charge estimator fit CPU and time prediction
separately. Reuse the recorded tuned 0.9.0 and the five [two-finalist
rules](../refit_size/FINALISTS.md) on exactly these splits. Do not select
settings from these outcomes.

Consider Compact for fast fitting and Minimal for short equations.
Compare changes with their own incumbent as well as Balanced. A faster
preset should remain faster than Balanced and a smaller preset should
retain a substantial size advantage. The fourth, tuned option is a
training-only workflow. The main contrast is Trig 8 with two finalists
against Shared 6 score. Treat alternative grids as diagnostics.
All comparisons are experiments. Leave the API and defaults unchanged.

Record full unrounded equation nodes with coefficients and intercept,
terms, held-out errors, prediction digests, fallback rows, fit CPU, wall
time and peak process RSS. Check that every kept term passed its screen.
Report differences on individual splits, wins and losses outside
±0.005, per-dataset changes, worst losses and intervals resampling
whole tasks. Keep all failures in the results. Use the earlier physics
definition for recovery. Document the separate development, validation
and evaluation tasks before examining them.
