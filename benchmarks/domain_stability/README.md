# Checking where an equation is defined

> **Note for 0.10.0.** This study ran on the development branch of
> 0.10.0. The three regression presets it mentions were removed before
> the release (`531ad82`); `domain_report()` is in 0.10.0.

**Report the domain restriction and the distance to its boundary.**
Use a hard exclusion only for a demonstrated violation inside a
required continuous domain. A guessed extension of the sample range
is a reason to investigate. It is weak evidence for changing a fit.

The regressor's [domain report](../../docs/guide/data.md#checking-the-domain-of-a-regression-equation)
checks the fitted terms on demand. All three presets keep their search
margins and prediction warnings. The automatic exclusions and costs
in the [pilot](PROTOCOL.md) remain experimental. Fitted sine and
cosine remain optional.

## What to show alongside the equation

For `0.04977*(x0+x2)/cos(0.72*x1)`, taking the printed frequency
as exact, the restriction is `0.72*x1 ≠ π/2 + kπ` for every integer
`k`. The [cosine probe](cosine.csv) used a symmetric input grid.
A useful report for a uniform input on [−2, 2] would read as follows.

| Property | Value |
| --- | ---: |
| Observed or supplied range of x1 | [−2, 2] |
| Closest excluded values | −2.181662 and +2.181662 |
| Gap from either edge | 0.181662 input units |
| Gap divided by the population standard deviation | 0.15732 |
| Domain [−2, 2] | Clear of these poles |
| Domain [−2.2, 2.2] | Both poles inside |

The denominator is nonzero at both ends of the wider range.
It even has the same sign at both ends. An endpoint sign test alone
misses the problem. A bounded sine or cosine used as a factor has
no such restriction. Use the stored frequency in a fitted model.
Rounding that constant moves the poles.

For an operand with observed range [L, U], standard deviation s and
boundary b, use `max(L − b, b − U, 0) / s`. A zero or nonfinite s
leaves the standardized distance unavailable. The physical gap and
domain condition still make sense. Report the nearest boundaries on
both sides. Zero distance means the boundary lies within the observed
interval, possibly in a gap between observations. It says nothing
about the probability of a new observation landing there.

A change of units leaves this ratio unchanged if the equation and
the boundary are transformed as well. Standardizing a variable does
not identify its distribution or support. Substituting
`x = μ + σ z` into `cos(ω x)` produces `cos(ω μ + ω σ z)`. Omitting
the phase changes the equation. Compute the diagnostic on the
original inputs. For a composite divisor such as `x41-x123`, use
that operand's own range and standard deviation. This measures a
gap in the derived quantity, without giving the distance to the
nearest feasible combination of original inputs.

### Comparison with the existing search guard

The existing [adaptive margin](../denominator_guard/README.md)
depends on observed values near zero. The normalized gap answers
a different question. These results use evenly spaced points and
the same cosine divisor as above.

| Input range | Approximate gap in SD | 50 points | 500 points | 5,000 points |
| --- | ---: | --- | --- | --- |
| [−2, 2] | 0.157 | excluded | allowed | allowed |
| [−2.12, 2.12] | 0.050 | excluded | excluded | allowed |
| [−2.2, 2.2] | 0 | excluded | excluded | excluded |

All nine guard decisions and distances repeated to numerical
precision after multiplying the input by 100 and dividing the
frequency by 100. A distance report still conveys proximity when
a denser sample makes a candidate admissible.

Two counterexamples argue against a cutoff. A reciprocal on a
required interval [1, 100] is defined everywhere there even though
its pole is only about 0.035 SD away for uniform inputs. In the
[Eyedata audit](../presets/release_errors.csv), `x41-x123` ranged from
1.7762 to 3.9698 on the search rows with SD 0.4166. Zero was 4.26 SD
away. On the worst test row the difference was 0.09012. The model
with the two node costs lost over 14 R² points relative to the default.
A small-distance cutoff would miss this failure.

## How the pilot works

1. Run the ordinary search. Inspect the resulting nodes before
   `_select` in the [estimator pipeline](../../src/beamfeat/_base.py).
   Cache subexpressions by immutable node and box. Use a box fixed
   in advance or, for a sensitivity study only, search-row bounds.
   Do not infer the domain from screening, validation or test rows.
2. Propagate intervals through supported operators. Division and
   reciprocals require nonzero divisors. Logs require positive
   arguments, square roots allow zero, and the fitted power operator
   requires a positive base. Include fitted shifts and frequencies.
   Inspect nested operations even if the final expression is bounded.
3. If the interval contains a forbidden value, seek evidence that
   the argument reaches it. The [checker](../../src/beamfeat/_interval.py) uses values at
   corners, continuity between attainable values and analytic roots
   of sine and cosine. It checks a root enclosure against inner bounds
   on the attained phase range. A loose enclosure alone never proves
   a violation. For instance, treating the two appearances of x
   independently can make `x²-x+1` seem to contain zero.
4. Bisect up to two coordinates on uncertain boxes. Treat unresolved
   expressions, unsupported operators and numerical uncertainty as
   possible risks. The prototype checks at most 32 corners per
   operand and does not assume that a discontinuous switch takes every
   intermediate value. It is a partial check, without a general proof
   of floating-point safety or coverage of all possible roots.
5. In B and D remove demonstrated violations before multiple testing.
   In C and D charge the forward step 0.005 R² once per feature with
   a demonstrated violation in the larger box. Align costs by node
   after undefined selection columns are removed. A cost can change
   ranking or stopping. It cannot rule out the first term if the
   screen rejected at least one null. An unresolved box incurs no
   automatic change. No symbolic solver runs in the search loop.

A box assumes continuous inputs and feasible combinations throughout.
Categorical inputs, disjoint intervals and correlated variables can
violate those assumptions. A physical constraint such as `r > 0`
allows `1/r²` even though there is a singularity at zero. The pilot
handles finite closed boxes. It cannot express that open domain or
guarantee a bound on force as r approaches zero. Without an explicit
domain I would limit the extension to a diagnostic.

## Results

We ran 464 fits on 116 paired splits. The [summary](summary.csv)
reports each law and dataset. All methods used the same training
rows, estimator seed, operator menu and original candidate list.
A and C also had identical screens, as did B and D. We compared
predictions on each individual split, including undefined rows
scored with the training mean and counted separately.

| Variant | Mean in-range R², laws | Mean shifted R², laws | Mean interior R², real | Median shifted R², real | Undefined real rows | Real splits with shifted R² < −1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A, ordinary fit | 0.99425 | 0.98962 | 0.17380 | −3.555 | 15 | 13 |
| B, required box | 0.99425 | 0.98962 | 0.17380 | −3.555 | 15 | 13 |
| C, expanded penalty | 0.99374 | 0.98680 | 0.13919 | −2.525 | 5 | 12 |
| D, both | 0.99374 | 0.98680 | 0.13919 | −2.525 | 5 | 12 |

**The hard check had too few opportunities to assess its benefit.**
It excluded one candidate on the 96 simulated splits and none on
the 20 real splits. A and B made identical scored predictions on
every split, as did C and D. No simulated split produced negative
R², undefined predictions or an error over ten training response
standard deviations. An intervention cannot demonstrate a reduction
in catastrophes where the reference had none.

For D relative to A on the six laws, the paired mean change was
−0.00051 [−0.00081, −0.00021] in range and −0.00281
[−0.00583, +0.00007] outside. Both paired medians were zero. The
intervals resample whole pools within law 2,000 times. The loss
was concentrated in `x0*x1/(x1+x2)`, with mean shifted ΔR² of
−0.0171. Expanding [0.2, 2.35] by 10% on each side extends down to
−0.015. This includes zero and charges many reciprocals and roots
that are legitimate throughout the required positive domain.
On `x0/(2.45-x1)`, all 16 D fits kept a charged term and the
penalty changed no predictions. A fixed penalty offers no assurance
of a safe denominator.

Median size remained 9.5 nodes and one term on the simulated cases
and 19.5 nodes and 2.5 terms on real cases. All four variants had
20 sufficient proofs that some coefficients could express the true
law exactly on its domain. None established exact agreement of the
actual fitted coefficients. Median paired fit CPU ratios for B, C
and D were 1.004, 1.006 and 1.008 on simulated data and 1.004,
1.023 and 1.001 on the real data. These small timing differences
on short runs are noisy.

**Severe real extrapolation failures remained.** All four variants
scored below zero on 19 of 20 shifted splits and produced 22 errors
above ten training response standard deviations across 325 shifted
test predictions. All undefined predictions came from cpus.
The reported 15 and 5 are counts across repeated evaluations of the
same held-out rows. On Animals seed 0, a fourth power extrapolated
to extreme body weights. This single split drove the shifted mean R²
to −3.65 × 10¹⁴ for A and −3.13 × 10¹⁴ for D. Both means are in
the table file. There are only four independent datasets. Bootstrap
intervals resample whole datasets. The Animals splits had 16 training
rows. The existing estimator uses shared rows at this size and
reports no screening guarantee. The pilot preserved that behavior.

The [distance replay](proximity.csv) refitted the plain estimator
on all 116 splits and reproduced A's predictions on both test sets.
Among 48 synthetic fits with a recognized pole restriction there
were no negative shifted scores. Of ten real fits with a pole
restriction, nine had negative shifted scores. All ten real fits
without one also had negative shifted scores. These figures describe
a harsh extrapolation exercise. They do not support turning distance
into an estimated failure probability.

## Checking the fitted equations

The [replay](report_audit.py) calls `domain_report(X_train)` and
then checks the rectangle formed by the minimum and maximum of each
training input. This is a sensitivity check. Neither call sees test
rows. We compare predictions on the same test rows before and after
both calls, including any NaNs, and check the equation and the saved
prediction digest.

Each [release row](report_audit.csv) records a fitted default model.
For the [pilot rows](report_pilot.csv) we refit A with the pilot's
operator menu. We give the report the search rows and the original
box, declared in advance for the six laws and taken from the search
rows for the four real datasets. Both test sets must reproduce the
archived prediction digests.

| Replay | Fits | Fits with restrictions | Conditions across fits | Boxes with a violation | Reference rows violating a condition |
| :-- | --: | --: | --: | --: | --: |
| Release | 1,515 | 1,043 | 4,527 | 14 | 0 |
| Pilot A | 116 | 96 | 155 | 0 | 0 |

Every prediction comparison passed. On the release splits all
training and test predictions were finite. The 14 boxes admitted
28 violations. Ten boxes came from tecator in two studies, two
from red wine and one each from superconduct and tips. These are
repeated splits of four datasets. All 116 pilot boxes were clear,
yet A still failed on many shifted inputs outside them. The checks
establish neither the likelihood of a failure nor prediction accuracy.

The median CPU time of a report across release splits was 0.56 ms
with reference rows and 0.70 ms with both rows and bounds. For the
1,043 equations with restrictions the medians were 0.67 and 0.89 ms.
Each call was timed once, with the bounds check second. Timings
exclude fitting, predicting and preparing the bounds.

The difference between a rectangle and actual rows matters most for
paired measurements. On tecator split 0 in the high-dimensional
study, `x37-x39` ranged from −0.0792 to −0.01883. Every observed
difference was negative. The two channel ranges overlap, so the box
also admits equal readings and a zero divisor. Whether equality is
physically feasible needs information about the instrument.

The [pilot](_domain.py) keeps the positive-base rule used during
search. The public report follows NumPy at prediction time. In
communities with 100 inputs, split 1, one training row has `x68 = 0`.
The fitted term `x50 * x68^(1/3)` is zero there. Applying the search
rule to the fitted term would flag a valid prediction.

The [tests](test_domain.py) also generate 3,000 expressions and
input rectangles. They evaluate each clear result on a 17 by 17 grid.
All 1,377 clear cases gave finite output throughout the grid. The
checker found a violation in 1,566 cases and left 57 unresolved.
Sampling can expose an incorrect clear result. It can miss a pole
between grid points.

## Reproduce

Use the [preset environment](../presets/REPRODUCE.md) with the archived
source at `d0a741a` (later interval subdivision resolves additional boxes
as `clear`, which changes the unresolved-case assertion in `test_domain.py`).
The checks used mpmath 1.3.0, included in the `display` and `test` extras.
The R datasets and sources are named in [the runner](pilot.py).
For the optional Eyedata check and the release replay set
`HIGHDIM_DATA` to the nine-file cache in the preset instructions
and leave `FULL_N` unset.

```bash
work=$(mktemp -d)
git archive d0a741a src | tar -x -C "$work"
q=benchmarks/domain_stability
export PYTHONPATH="$work/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python "$q/summarize.py"
python -m pytest -q "$q/test_domain.py"
python "$q/pilot.py" --workers 12
python "$q/summarize.py"
python "$q/proximity.py"
python "$q/proximity.py" --eye
python "$q/report_audit.py" --pilot
python "$q/report_audit.py" --workers 12
```

The first two commands after setup use the saved records.
Rerunning fits replaces the archive and changes measured timings.
The cost and the extension are experimental choices. Future tests
need independent cases with natural in-domain failures, an explicit
description of feasible inputs and an assessment of other forms
of instability, including
polynomial growth and poorly conditioned coefficient fits.
