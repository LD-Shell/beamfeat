# Equation complexity study, fixed analysis plan

This plan precedes the independent fits on the 0.9.1 development branch.
The earlier SRBench, release, high-dimensional and independent benchmark
results informed the questions. They do not count as confirmation or set
hyperparameters here.

## Comparisons

Use the shipped regression pipeline including the permutation screen,
BY at 0.10, automatic ridge and a final refit on all outer training rows.
All arms get the same outer data, features, operator menu and random seed.
There is no test-driven stopping. The regression configuration remains
unchanged except for the intervention in each row.

| Arm | Change |
| --- | --- |
| A | Current default |
| B | Reserve D's validation rows, run ordinary forward selection on the reduced sample, ignore validation scores |
| C | Validate prefixes at the ordinary stop or earlier |
| D | C with refitted single deletions, cumulative validation tolerance 0.005 |
| E, F | Forward gain cost of 0.0001 or 0.0005 per node |
| G | Beam cost of 0.002 per node |
| H | D + E + G |
| J, K, L | E + G, D + E, D + G |
| R | Restore both halves of B's reserve to search and screen in random order, with full A sample sizes |
| S, T | Reduce just the search or just the screening sample from R to B |
| AD | D with no reserve below 200 training rows, otherwise fraction clip(64/n, 0.05, 0.20) |
| SE | Smallest C prefix within one estimated standard error of minimum validation MSE |
| PF | Smallest validation error plus a node cost on the nondominated C prefixes, with total cost 0.005 across the observed node range |
| NP | Charge estimated residual variance fraction times log(m)/(8m) per node, using m screening rows and the ordinary forward residual with degrees of freedom correction |
| XF | Three-fold cross-fitted choice of a forward length cap, then the full A screen and refit |

For XF, each fold reruns search, screening and coefficient fitting on its
training part. Compare caps 1 through 10 and uncapped. Choose the shortest
cap within 0.005 pooled out-of-fold R² of the best. The cap can only shorten
each fit's ordinary forward path. No validation rule changes the candidates
tested on the final independent screen. The guarantee concerns that full
rejected set. A separate re-test is outside this study.

Compare individual splits. B − A is the total reserve effect, R − A the
reassignment effect and B − R the loss of sample size at fixed allocation.
S − R and T − R isolate the two sample losses. B − S − T + R measures
their interaction. C − B isolates prefix selection and D − C isolates the
increment of deletion. The A/E/G/J/D/K/L/H factorial separates penalties
and their interactions with the D pipeline. Check identical screens and
returned feature lists directly. Count the full unrounded fitted equation
before and after display-only symbolic factoring on the same fit.

## Data and order

- Develop on polynomial interactions, ratios, logs, exponentials, periodic
  targets and a mixed law. Include independent pure-noise trials and a
  near-constant response control.
- Validate on three additional laws involving a reciprocal sum, a product
  of logs and cubic curvature. Record the choices before opening final data.
- Keep six families sealed until that decision. They use an absolute
  difference, a geometric mean, a variable exponent, a soft maximum,
  a logistic gate and a nested root. These are generated separately, with
  no reuse of the development or validation pools. Some are outside the
  search grammar. There is no family-dependent change to the estimator.
- For each signal family use 96, 384 and 1,536 training rows, 6 or 96
  predictors, and response noise of 0, 0.15 or 0.50 signal standard
  deviations. Use two independent pools per cell and two randomized
  half splits of each pool. Vary the presence of additional weak or
  strong terms, correlated proxies, outliers, heteroscedastic noise and
  measurement error in the design. Analyze these as marginal subgroups,
  with limited precision for interactions. Use at least 120 independent
  global-null pools. Keep null and near-constant outcomes separate.
- Freeze generator, methods, metrics and gates before final evaluation.
  Use all planned arms for descriptive results even if none is nominated.
  No choice based on final scores will be tested again on this panel.

## Outcomes and decision

The primary outcome is outer test R² on every row, using the training
target mean for undefined predictions. Report undefined counts, complete
split results, RMSE, normalized errors, full precision nodes, terms,
formula stability, time, peak process memory and worst splits. Time
independent fits on a balanced subset if using cached search elsewhere.
Report exact structural recovery separately from literal identity of
coefficients. Never feed reference formulas to search or selection.

Average splits within each independent pool for uncertainty estimates.
Resample pools within family and size for 95% bootstrap intervals under
the fixed mixture of laws. Report paired means and medians, individual
split tails and family results. Check the global-null probability of any
rejection with a binomial interval. On signal designs, a feature made
solely of independent irrelevant inputs gives a known false rejection.
This is a lower bound on false discoveries. Report extraneous inputs in
returned formulas separately.

A default candidate must meet **all** of the following gates on validation
and then on the sealed signal panel. Require the same point-estimate gates
on development before nomination.

- Paired median change in R² at least −0.005, mean at least −0.002,
  and the lower 95% bound for the mean at least −0.005.
- No family mean below −0.010 and no family by sample size mean below
  −0.025. At most 5% of independent pools may lose more than 0.05.
  Flag individual split losses above 0.10 for investigation.
- At least 20% fewer median nodes or 20% fewer total nodes with a
  nonincreasing median. Exact structural recovery may fall by at most
  one percentage point. No increased fraction of undefined rows.
- Preserve the screening protocol, with no evidence of global-null
  inflation above 0.10. Median fit CPU and median peak resident memory
  ratios must each be at most 1.25 against A.
- Among eligible candidates prefer the largest reduction in total nodes,
  then the lowest CPU cost. Diagnostic split controls are ineligible.
  Retain A if the evidence is insufficient. A smaller display alone
  cannot justify changing selection.

The candidate rule is conservative. Estimates apply to these simulation
families and scales. The number of distinct laws limits extrapolation to
new problems.
