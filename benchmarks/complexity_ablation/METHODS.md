# How the complexity ablation works

Read the [fixed protocol](PROTOCOL.md) before the results. All new
strategies live in [methods.py](methods.py), outside the estimator package.
They call the existing search, permutation screen, forward path, validation
routine and final regressor fit. None adds a public tuning parameter.

## What each comparison estimates

A fits on the original allocation. B calls the same splitter as D and
sets the validation field to empty before choosing terms. The reserved
observations stay out of both search and screening. A, B, C and D all
refit the scaler, ridge strength and coefficients on the entire outer
training sample. Fewer search or screening rows can therefore affect
feature construction and choice even though the final regression always
uses the same rows.

R randomly assigns B's reserved rows to bring both partitions back to A's
sizes. S restores only the screening sample. T restores only the search
sample. These are nested subsets, with the same data on the unchanged
side of each comparison. The differences add up on every split.

```text
D − A = (R − A) + (B − R) + (C − B) + (D − C)
B − R = (S − R) + (T − R) + (B − S − T + R)
```

R − A measures variation from one reassignment at fixed size. It does
not identify a deterministic penalty for a random shuffle. B − R includes
the effect of less precise screening and the forward step on those same
rows. The design cannot separate those two uses of the screening rows.

C evaluates the nonempty prefixes up to the ordinary forward stop. It
keeps the smallest within 0.005 validation R² of the best. D additionally
tries one-term deletions from the best prefix, refitting the remaining
coefficients and using the best score seen anywhere as its reference.
D − C measures the change from that extra search. It can return a
different subset at the same size. A, E, G, J, D, K, L and H give a full
factorial comparison of a light node cost, a beam cost and the entire D
pipeline. F is a separate stronger forward penalty.

AD changes the reserve as a function of training size. SE estimates the
standard error from individual squared validation errors for the best
prefix, with a coefficient refit using the same ridge strength. This
is a selection heuristic. The uncertainty of a winner chosen on the
same validation sample is larger than this calculation accounts for.
PF chooses the best score minus a positive linear size cost across the
prefixes. A dominated prefix cannot win. This tests one weighting of
the Pareto frontier. NP estimates a residual fraction on the ordinary
screening path, adjusts for fitted degrees of freedom, clips it to
[0, 1] and charges a fraction of it per node. Eight nodes represent
one typical short weighted term. This is a heuristic motivated by a
model-size penalty, with no claim of an unbiased noise estimate.

XF fits three complete inner pipelines. Each fold refits the scaler
and ridge model for each distinct cap on that fold's training rows.
It uses the training mean where a prediction is undefined. The final
outer-training pipeline uses the chosen cap only after testing its
ordinary candidates. The cap is a number of terms, so the procedure
does not require the same features to be discovered across folds.

## Pools and responses

[design.py](design.py) generates independent pools of 2n rows with
uniform inputs from 0.5 to 2. Each pool supplies two random half splits
with distinct estimator seeds. The two splits may overlap. The controls
use a single split per pool. A separate calibration draw of 16,384 rows
sets the response noise scale. Neither test features nor test labels
enter selection, screening, scaling or coefficient fitting.

Each signal family has a core law of two inputs. Two thirds of the pools
also include an interaction and a squared term on three additional
columns, with multiplier 0.1 or 1. Half the pools include proxies formed
from 75% of the first input and 25% of an independent draw. Other inputs
are independent of the generating law. Pure noise uses independent
standard normal responses. Near-constant responses are one plus the
product of two inputs times 10⁻¹⁰.

For noisy designs, ordinary Gaussian noise alternates with three
disturbances. Outliers multiply 3% of response errors in expectation by
eight. Heteroscedastic errors scale with the first input. Measurement
error adds independent Gaussian noise of standard deviation 0.055 to
each observed input after the target has been generated. The nominal
noise fraction is the base scale before these changes. Exact structural
recovery concerns the latent law even with measurement error.

The design balances the marginal strength and disturbance frequencies.
It is a fractional design with two independent pools per family, size,
width and nominal noise cell. Strength, correlation and disturbances
vary together within some cells. Their marginal comparisons cannot
isolate all their interactions. The operator menu is fixed at the
package defaults even for periodic targets, so a sine is outside that
grammar. The fitted-frequency options are a separate experiment.

## Measurements

- Outer R², MAE, RMSE and normalized RMSE use every test row. Normalized
  RMSE divides by the population standard deviation of the test target.
  Each arm uses its training target mean on undefined rows. The records
  count those rows. Complete-pair changes condition on both methods
  having predictions for the entire split. Scores are never clipped.
- `nodes` counts each occurrence in the full unrounded raw-scale
  `sympy_equation()` tree. `simplified` counts the same export with
  common factors collected. These expressions preserve original
  denominators. They differ from automatically evaluated expressions in
  earlier benchmark archives. The historical analysis retains the
  earlier convention within each comparison.
- The structural test compares multisets of the true and returned
  additive bases after removal of additive constants and scalar factors.
  It also recognizes one feature proportional to the full law. It
  requires exact SymPy equality of the resulting structures. This is
  conservative for algebraically equivalent decompositions. A second
  check requires the full coefficient-bearing equation to agree exactly
  after expansion on a structural match. Neither check uses rounding
  or a predictive threshold. These are recovery checks, not proofs of
  equality of domains.
- Formula stability is the Jaccard index of the two sets of printed
  feature strings, counting two empty sets as identical. It is sensitive
  to differences in fitted constants. It measures split and estimator
  seed variation together. The absolute gap in R² measures prediction
  variability between those same two fits.
- The additional [seed comparison](seeds.py) holds both partitions of
  36 development splits fixed. It uses the original seed and two more,
  recomputes the entire fit and reports the standard deviation across
  the three scores and mean Jaccard index across the three pairs.
- The [score replay](selection_scores.py) repeats D on the training
  rows and extracts B and C from the same validation path. It compares
  the last ordinary prefix, the prefix chosen by C and the subset chosen
  by D. The replay checks all choices against the original fits.
  A higher inner score followed by a test loss can arise from selection
  on a finite sample, a change in coefficients on refit or test noise.
  The comparison cannot distinguish these causes. These diagnostics
  were added after nomination and do not affect the decision.
- Each candidate's null is independence of that feature and the target.
  Global-null FDR is the probability of at least one false rejection.
  The controls report a 95% Wilson interval. On signals, only inputs
  known to be independent of the target count toward the lower bound on
  false discoveries. A formula involving any true input or proxy is
  excluded from that lower bound. The extra-input flag counts any
  additional column in the returned equation, including proxies. An
  extra input need not imply a false rejection. The BY guarantee applies
  to the screened set. Subsets received no independent re-test.
- Every individual comparison is paired before aggregation. Resampling
  draws independent pools with replacement within fixed family and
  sample-size strata, keeping both splits together. The percentile
  intervals use 2,000 draws overall and within families and 500 for
  smaller subgroup tables. Intervals are descriptive and conditional
  on the mixture of laws. They do not adjust for multiple comparisons
  across strategies or for selection of a winner.
- The main run caches search results within one outer split by exact
  search row positions and beam penalty. All other inputs to search are
  fixed there. The `cpu_estimate` includes the original CPU cost on cache
  hits. The decision uses separate uncached fits, each in a fresh forked
  worker. Every law, size and width supplies one such split per arm.
  These fits must reproduce the full records except timing. CPU seconds
  and wall seconds cover fitting. Peak RSS in MiB includes the Python
  process and libraries up to the end of fitting. Memory ratios are
  process-level measures. Cold imports, concurrent workers and hardware
  load limit timing precision.
