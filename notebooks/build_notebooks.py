"""Build the tutorial notebooks.

Notebooks are generated from source rather than hand-edited so that their code
stays in sync with the library and can be executed in CI. Run this script,
execute the notebooks to populate outputs, then run it again with --sync-docs
to copy the executed notebooks into docs/notebooks/, which is the copy the
documentation site publishes.
"""

from __future__ import annotations

import argparse
import pathlib
import shutil

import nbformat as nbf


def markdown(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(text.strip())


def build(
    path: pathlib.Path, cells: list[nbf.NotebookNode], title: str, requirement: str = '"beamfeat[all]"'
) -> None:
    notebook = nbf.v4.new_notebook()
    url = f"https://colab.research.google.com/github/LD-Shell/beamfeat/blob/main/notebooks/{path.name}"
    badge = markdown(
        f"[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)]({url})\n\n"
        "Run the cells in order (in Colab: Runtime → Run all)."
    )
    # A cell rather than a hint, so that Run all installs it. [all] brings
    # pint, sympy and pandas, which the units, LaTeX and export sections use;
    # where they are installed already, as in CI, pip has nothing to do.
    install = code(
        "# In Colab, or wherever beamfeat is not installed yet\n"
        f"%pip install -q {requirement}"
    )
    notebook.cells = [badge, install] + cells
    notebook.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
        "title": title,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, str(path))
    print(f"wrote {path}")


HERE = pathlib.Path(__file__).parent


def sync_docs() -> None:
    """Copy the executed notebooks over the documentation site's copies.

    Run after executing, not after building: the copies are wanted with their
    outputs. Keeping this in the build script is what stops the two trees
    drifting apart, which they have.
    """
    target = HERE.parent / "docs" / "notebooks"
    target.mkdir(parents=True, exist_ok=True)
    for path in sorted(HERE.glob("[0-9][0-9]_*.ipynb")):
        shutil.copyfile(path, target / path.name)
        print(f"copied {path.name} to docs/notebooks")


# --------------------------------------------------------------------------- #
# 01: Getting started
# --------------------------------------------------------------------------- #

getting_started = [
    markdown(
        """
# Getting started with beamfeat

beamfeat constructs interpretable features from tabular data. Given columns
`a`, `b`, and `c`, it searches expressions like `log(a)`, `a * b`, and
`(a * b) / c`, tests each against the null hypothesis that it is independent
of the target, and reports the ones whose null is rejected as readable
formulas.

Two things distinguish it from exhaustive feature engineering:

1. **The search is guided.** Candidates are scored against the target and only
   the best are extended, so cost does not compound with expression depth.
2. **Selection is calibrated.** A feature is retained only when a test rejects
   its null under false-discovery-rate control, not when it clears a heuristic
   threshold.

This notebook covers the basic workflow, with each output explained; the
[Quickstart](https://ld-shell.github.io/beamfeat/quickstart/) covers the same ground in a few
lines. [Search and scoring](https://ld-shell.github.io/beamfeat/notebooks/02_search_and_scoring/)
and [Selection](https://ld-shell.github.io/beamfeat/notebooks/03_selection_and_units/)
cover the search and selection machinery in detail.
        """
    ),
    code(
        """
import warnings

import numpy as np
import pandas as pd
from IPython.display import Math, display

warnings.filterwarnings("ignore")

from beamfeat import BeamFeatRegressor

rng = np.random.default_rng(0)
        """
    ),
    markdown(
        """
## A problem with a known answer

We generate data where the target is a known function of the inputs, so we can
check whether beamfeat recovers it. The relationship is `y = (a * b) / c`,
which no linear model on the raw columns can represent.
        """
    ),
    code(
        """
n = 500
a = rng.uniform(1.0, 6.0, n)
b = rng.uniform(1.0, 6.0, n)
c = rng.uniform(1.0, 6.0, n)
d = rng.uniform(1.0, 6.0, n)  # an irrelevant column

# A DataFrame rather than a bare array: beamfeat takes column names from it,
# so the formulas come back as `(a * b) / c` instead of `(x0 * x1) / x2`.
# A NumPy array works identically and reports columns as x0...xp.
X = pd.DataFrame({"a": a, "b": b, "c": c, "d": d})
y = (a * b) / c + rng.normal(0, 0.05, n)

print(f"{X.shape[0]} rows, {X.shape[1]} columns")
print(f"target range: {y.min():.2f} to {y.max():.2f}")
        """
    ),
    markdown(
        """
## Fitting

`BeamFeatRegressor` follows the usual scikit-learn interface. The two
parameters that matter most are `max_depth`, which bounds expression
complexity, and `beam_width`, which bounds how many expressions survive each
depth.
        """
    ),
    code(
        """
model = BeamFeatRegressor(max_depth=2, beam_width=30, random_state=0)
model.fit(X, y)

print(f"R^2: {model.score(X, y):.4f}")
print(f"features constructed: {model.n_features_out_}")
        """
    ),
    markdown(
        """
## Watching it work

`verbose` is a level. `0` is silent, `1` prints a line per stage, and `2` adds
per-depth search detail and the strongest certified candidates with their
p- and q-values. It is the quickest way to see where a fit spent its effort,
and to tell a search that found nothing from a screen that rejected no null.
        """
    ),
    code(
        """
BeamFeatRegressor(max_depth=2, beam_width=30, random_state=0, verbose=1).fit(X, y)
        """
    ),
    markdown(
        """
The box under the progress lines is scikit-learn's summary of the fitted
estimator. Expanded, it shows a parameter table on scikit-learn 1.7 or newer,
and recent versions (1.9) also list the fitted attributes. Colab's
preinstalled scikit-learn can be older: run `%pip install -U scikit-learn`,
then Runtime → Restart session, to see the full box. The fit is the same on
every supported version, and `model.get_params()`, `model.formulas()` and
`model.equation()` give the same information on any of them.
        """
    ),
    markdown(
        """
## Reading what it found

This is the part a gradient-boosted model cannot give you. The fitted model
exposes both the individual feature formulas and the full equation.
        """
    ),
    code(
        """
for formula in model.formulas()[:5]:
    print(" ", formula)
        """
    ),
    code(
        """
print(model.equation())
display(Math(model.latex(note=False)))
        """
    ),
    markdown(
        """
The true generating expression should appear among the selected features. Note
that `d` — the irrelevant column — should be largely absent.

The bracketed suffix is the equation telling you that it is a subset. Screening
certified a larger set; the parsimony step kept the compact predictive part of
it and fitted that, so the guarantee covers the set the terms came from rather
than the terms themselves.
[When a fit goes wrong](https://ld-shell.github.io/beamfeat/notebooks/04_reading_a_fit/) takes
that apart.

The typeset line under the printed equation is `model.latex(note=False)`: the
same equation as LaTeX, without the suffix.

## Comparing against a linear baseline

The point of constructing features is to let a simple model fit a relationship
it otherwise could not.
        """
    ),
    code(
        """
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)

baseline = Ridge().fit(X_train, y_train)
beamfeat = BeamFeatRegressor(max_depth=2, beam_width=30, random_state=0).fit(X_train, y_train)

print(f"Ridge on raw columns:  R^2 = {baseline.score(X_test, y_test):.4f}")
print(f"beamfeat features:     R^2 = {beamfeat.score(X_test, y_test):.4f}")
        """
    ),
    markdown(
        """
## Using it in a pipeline

`BeamFeatTransformer` constructs features without fitting a model, so it
composes with any downstream estimator. Because construction happens inside
`fit`, cross-validating the pipeline does not leak information across folds.
        """
    ),
    code(
        """
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

from beamfeat import BeamFeatTransformer

pipeline = Pipeline(
    [
        ("features", BeamFeatTransformer(max_depth=2, beam_width=20, random_state=0)),
        ("model", Ridge()),
    ]
)

scores = cross_val_score(pipeline, X, y, cv=5)
print(f"cross-validated R^2: {scores.mean():.4f} (+/- {scores.std():.4f})")
        """
    ),
    markdown(
        """
## Classification

`BeamFeatClassifier` works the same way, with `predict_proba` and
`decision_function` available as usual.
        """
    ),
    code(
        """
from beamfeat import BeamFeatClassifier

labels = ((a * b) > np.median(a * b)).astype(int)

classifier = BeamFeatClassifier(
    max_depth=2, beam_width=20, selector="permutation", target_fdr=0.1, random_state=0
)
classifier.fit(X, labels)

print(f"accuracy: {classifier.score(X, labels):.4f}")
print(f"features retained after FDR control: {classifier.n_features_out_}")
for formula in classifier.formulas():
    print(" ", formula)
        """
    ),
    markdown(
        """
## Choosing a setting

The default is built for prediction: the forward step keeps adding certified
formulas while each still raises R² a little, so on noisy data the equation
grows. Other settings ask for a shorter equation, test every column inside
each formula, or re-test the printed terms so that the guarantee covers them.
The [Comparing settings](https://ld-shell.github.io/beamfeat/notebooks/05_choosing_a_setting/)
tutorial fits a noisier version of this law under each of them and shows how
to choose between them on data with no known answer.
        """
    ),
    markdown(
        """
## What to read next

Tutorials:

- [When a fit goes wrong](https://ld-shell.github.io/beamfeat/notebooks/04_reading_a_fit/)
  — what to do when the equation contains columns you did not expect, how to
  read a fit in which no null was rejected, and how to list, typeset and
  export the equation.
- [Comparing settings](https://ld-shell.github.io/beamfeat/notebooks/05_choosing_a_setting/)
  — the settings that shorten the equation, test its columns or re-test its
  terms, compared on one problem.
- [Screening another tool's equation](https://ld-shell.github.io/beamfeat/notebooks/06_screening_an_equation/)
  — the terms of an equation from PySR, Operon, gplearn or PySINDy, tested on
  rows the tool never saw.

How it works:

- [Statistical guarantees](https://ld-shell.github.io/beamfeat/guarantees/) — what the
  guarantee covers, under which assumptions, and what was measured.
- [Search and scoring](https://ld-shell.github.io/beamfeat/notebooks/02_search_and_scoring/)
  — how the beam search works, how the scoring strategies differ in what they
  detect and what they cost, and how units prune the search.
- [Selection](https://ld-shell.github.io/beamfeat/notebooks/03_selection_and_units/)
  — how false discovery rate control works, and why the default is not
  knockoffs.
        """
    ),
]


# --------------------------------------------------------------------------- #
# 02: Search and scoring
# --------------------------------------------------------------------------- #

search_and_scoring = [
    markdown(
        """
# Search and scoring

This notebook covers how beamfeat explores the space of expressions, how the
choice of scorer changes what it finds, and how physical units prune the
search. The user guide's
[Search options](https://ld-shell.github.io/beamfeat/guide/search/) page is the
reference for the options that change what the search can build and what it
costs.

The core problem is that expression space is enormous. With 5 input columns, 5
unary operators, and 4 binary operators, exhaustive expansion to depth 3
produces well over a million candidates, and each must be evaluated before it
can be judged. Beam search avoids this by scoring candidates as they are
generated and extending only the most promising.
        """
    ),
    code(
        """
import warnings

import numpy as np

warnings.filterwarnings("ignore")

from beamfeat import BeamSearch

rng = np.random.default_rng(0)

n = 500
data = {name: rng.uniform(1.0, 6.0, n) for name in "abcd"}
target = (data["a"] * data["b"]) / data["c"] + rng.normal(0, 0.05, n)
        """
    ),
    markdown(
        """
## Running a search directly

`BeamSearch` is the layer beneath the estimators. Using it directly is useful
when you want to inspect the search rather than fit a model.
        """
    ),
    code(
        """
search = BeamSearch(max_depth=2, beam_width=30, random_state=0)
result = search.run(data, target)

print(result.summary())
        """
    ),
    markdown(
        """
## The trace

Every search records what happened at each depth. This is how you attribute
cost, and how you notice a beam that collapsed or saturated.
        """
    ),
    code(
        """
print(f"{'depth':>6} {'proposed':>10} {'evaluated':>10} {'kept':>6} {'best':>8} {'seconds':>8}")
for record in result.trace:
    print(
        f"{record.depth:>6} {record.n_proposed:>10} {record.n_evaluated:>10} "
        f"{record.n_kept:>6} {record.best_score:>8.4f} {record.elapsed:>8.3f}"
    )
        """
    ),
    markdown(
        """
## How beam width controls cost

Beam width is the parameter that bounds work. Widening it explores more of the
space at a cost that grows faster than the width, since each expression in the
beam is combined with every expression kept so far; narrowing it risks pruning
a parent whose children would have been valuable.
        """
    ),
    code(
        """
print(f"{'beam':>6} {'proposed':>10} {'kept':>6} {'seconds':>9}  top feature")
for width in (5, 10, 25, 50, 100):
    outcome = BeamSearch(max_depth=2, beam_width=width, random_state=0).run(data, target)
    top = outcome.names[0] if outcome.names else "-"
    print(
        f"{width:>6} {outcome.n_proposed_total:>10} {len(outcome):>6} "
        f"{outcome.elapsed:>9.3f}  {top}"
    )
        """
    ),
    markdown(
        """
Note that cost grows with beam width but the *quality* of the top feature
plateaus quickly. The proposals stop growing at 50 only because this problem
runs out of parents: four columns yield 52 evaluated depth-1 candidates (the
trace above), fewer than 50 of them survive the redundancy check described
below, and a wider beam has nothing more to extend. Timings this short are
noisy, so the proposed column is the steadier measure of cost. In practice a
moderate beam is usually enough, and the remaining budget is better spent on
depth.

## How depth controls expressiveness

Some relationships simply cannot be expressed below a certain depth. `(a * b) /
c` needs depth 2: one step to build `a * b`, another to divide by `c`.
        """
    ),
    code(
        """
for depth in (0, 1, 2, 3):
    outcome = BeamSearch(max_depth=depth, beam_width=25, random_state=0).run(data, target)
    found = any(all(token in name for token in "abc") for name in outcome.names)
    print(f"depth {depth}: {len(outcome):>3} features, "
          f"three-way interaction found: {found}")
        """
    ),
    markdown(
        """
## Units prune the search

If your columns carry physical units, supplying them restricts the search to
dimensionally valid expressions. Adding a mass to a length is ruled out at
construction time, before any numerical work happens, so the constraint is a
correctness feature and a performance one at once: it prunes large parts of
the search space for free.
        """
    ),
    code(
        """
import pint

ureg = pint.UnitRegistry()

# A generator of its own, so that this cell leaves the draws of the cells
# below unchanged.
unit_rng = np.random.default_rng(2)
physical = {name: unit_rng.uniform(1.0, 5.0, n) for name in ("mass", "length", "time")}
units = {
    "mass": 1.0 * ureg.kilogram,
    "length": 1.0 * ureg.meter,
    "time": 1.0 * ureg.second,
}

momentum = physical["mass"] * physical["length"] / physical["time"]
physical_target = momentum + unit_rng.normal(0, 0.05, n)

unconstrained = BeamSearch(max_depth=2, beam_width=25, random_state=0).run(physical, physical_target)
constrained = BeamSearch(max_depth=2, beam_width=25, random_state=0).run(
    physical, physical_target, units=units
)

print(f"without units: {unconstrained.n_proposed_total} candidates proposed")
print(f"with units:    {constrained.n_proposed_total} candidates proposed")
print(f"reduction:     {100 * (1 - constrained.n_proposed_total / unconstrained.n_proposed_total):.0f}%")
        """
    ),
    code(
        """
print("top features with units enforced:")
for name in constrained.names[:5]:
    print(f"  {name}")

invalid = [name for name in constrained.names if " + " in name or " - " in name]
print(f"\\ndimensionally invalid sums or differences: {len(invalid)}")
        """
    ),
    markdown(
        """
Mass plus length never appears, because it was never constructible. The
estimators take the same constraint through their `units` argument, as pint
quantities or as strings such as `"kg"`;
[When a fit goes wrong](https://ld-shell.github.io/beamfeat/notebooks/04_reading_a_fit/)
shows it clearing columns that do not belong out of a fit.
        """
    ),
    markdown(
        """
## Workers and memory

At the defaults a depth may propose up to 200,000 candidates
(`max_candidates_per_depth`), so the search evaluates and scores a depth in
chunks and keeps only the scores; the candidates the redundancy check reaches,
usually a small share of the round, are evaluated again. Memory stays bounded
however many candidates a depth proposes. `chunk_size` sets how many candidates
make a chunk, by default as many as fit in 8 MiB. Mutual information is the
exception: it draws its noise for the whole batch, so it still scores a depth
at once.

`n_jobs` spreads the chunks over joblib workers: threads, since numpy releases
the GIL, or processes for gradient boosting, whose model fits hold it. `-1`
uses every core. A depth of fewer than 4096 candidates stays in the calling
thread unless the scorer fits models, since starting workers would cost more
than it saves, so on the four-column problem above `n_jobs` changes nothing.
The estimators take the same argument.

Neither setting changes the result, for the scorers that draw random numbers
too: no seed depends on a worker or a chunk. On forty columns, where both
depths are large enough for workers:
        """
    ),
    code(
        """
# A generator of its own, so that this cell leaves the draws of the cells
# below unchanged.
wide_rng = np.random.default_rng(1)
wide = {f"x{index}": wide_rng.uniform(1.0, 6.0, n) for index in range(40)}
wide_target = wide["x3"] * wide["x17"] / wide["x31"] + wide_rng.normal(0, 0.05, n)

serial = BeamSearch(max_depth=2, beam_width=30, random_state=0).run(wide, wide_target)
print(f"candidates at depth 1: {serial.trace[1].n_proposed}, at depth 2: {serial.trace[2].n_proposed}")
print(f"top feature: {serial.names[0]}")
print()

for name, value in (("n_jobs", 2), ("n_jobs", -1), ("chunk_size", 100)):
    outcome = BeamSearch(max_depth=2, beam_width=30, random_state=0, **{name: value}).run(
        wide, wide_target
    )
    same = outcome.names == serial.names and np.array_equal(outcome.scores, serial.scores)
    label = f"{name}={value}"
    print(f"{label:>14}: same features and scores as n_jobs=1: {same}")
        """
    ),
    markdown(
        """
Whether workers save time depends on the machine and on the size of the round,
so they are not timed here. The 0.5.0 changelog measures the faster search as a
whole: a default fit on 1000 columns and 600 rows takes 7 s rather than 29 s
and peaks at 0.35 GB of memory rather than 2.6 GB, with the same features,
p-values and predictions.

## Choosing a scorer

Four scoring strategies are available, and they differ in what they can detect
and what they cost.

- `"correlation"` — absolute Pearson correlation against the residual. One
  dot product per candidate. The default.
- `"spearman"` — absolute rank correlation against the same residual, for a
  sort per column more. Sees any monotone relationship and is insensitive to
  outlying values.
- `"mutual_information"` — nearest-neighbour mutual information. Detects
  dependence that correlation misses.
- `"gradient_boosting"` — measured out-of-fold predictive improvement. Scores
  what is actually being optimised.

### Where they agree

On a relationship whose nonlinearity is captured by the expression itself, the
first three find the same thing, and correlation is much the cheapest. Gradient
boosting is left out: it fits models for every candidate, which on a round of
this size takes far longer still.
        """
    ),
    code(
        """
import time

for name in ("correlation", "spearman", "mutual_information"):
    started = time.perf_counter()
    outcome = BeamSearch(scorer=name, max_depth=2, beam_width=20, random_state=0).run(data, target)
    elapsed = time.perf_counter() - started
    print(f"{name:>20}: {elapsed:>6.2f}s   top: {outcome.names[0]}")
        """
    ),
    markdown(
        """
### Where they differ

Correlation is blind to symmetric relationships. If the target depends on the
*magnitude* of a feature but not its sign, correlation sees nothing while
mutual information sees the dependence clearly.
        """
    ),
    code(
        """
from beamfeat.scoring import CorrelationScorer, MutualInformationScorer

symmetric_feature = rng.uniform(-3, 3, n)
symmetric_target = symmetric_feature**2 + rng.normal(0, 0.3, n)
noise = rng.normal(size=n)

candidates = np.column_stack([symmetric_feature, noise])

corr = CorrelationScorer().score_batch(candidates, symmetric_target)
mutual = MutualInformationScorer().score_batch(candidates, symmetric_target)

print(f"{'':>12} {'true feature':>14} {'noise':>10}")
print(f"{'correlation':>12} {corr[0]:>14.4f} {corr[1]:>10.4f}")
print(f"{'mutual info':>12} {mutual[0]:>14.4f} {mutual[1]:>10.4f}")
        """
    ),
    markdown(
        """
Correlation cannot distinguish the true feature from noise here. Mutual
information can.

In practice this matters less than it appears, because beamfeat applies the
scorer to *transformed* columns. Once `square(x)` has been constructed, a
linear scorer detects it easily — which is why correlation remains a sensible
default despite this weakness.
        """
    ),
    code(
        """
squared = symmetric_feature**2  # what the search would hand the scorer
print(f"correlation on the raw column:       {CorrelationScorer().score(symmetric_feature, symmetric_target):.4f}")
print(f"correlation on the squared column:   {CorrelationScorer().score(squared, symmetric_target):.4f}")
        """
    ),
    markdown(
        """
## Redundancy control

A beam scored purely on individual merit fills with variants of the same
signal. beamfeat scores each candidate against the residual left by what the
beam already holds as well as against the target, and ranks it on the larger
of the two, so a refinement of a beam member survives while novelty is still
rewarded. It also drops a candidate too correlated with one already admitted at
the same depth; the final ranking applies the same check across depths.
        """
    ),
    code(
        """
from beamfeat import Evaluator

for threshold in (0.5, 0.9, 0.999):
    outcome = BeamSearch(
        max_depth=2, beam_width=30, redundancy_threshold=threshold, random_state=0
    ).run(data, target)

    evaluator = Evaluator(data)
    _, matrix = evaluator.evaluate_many(outcome.nodes)
    correlations = np.abs(np.corrcoef(matrix, rowvar=False))
    np.fill_diagonal(correlations, 0.0)

    print(
        f"threshold {threshold:<6}: {len(outcome):>3} features, "
        f"max pairwise correlation {np.nanmax(correlations):.3f}"
    )
        """
    ),
    markdown(
        """
## Auditing what the search ruled out

Candidates excluded during evaluation are recorded rather than silently
dropped. This matters when a search returns less than expected: the log tells
you whether candidates were outside an operator's domain — a logarithm of a
negative value, or a quotient whose denominator comes near zero — numerically
invalid, degenerate, copies of a column already there — `abs` of a column that
is never negative is the column itself — or simply never proposed.
        """
    ),
    code(
        """
signed_data = dict(data)
signed_data["e"] = rng.normal(0, 2, n)  # negative values break log and sqrt

outcome = BeamSearch(max_depth=1, beam_width=20, random_state=0).run(signed_data, target)

print("ruled out, by reason:")
for reason, count in outcome.evaluation_log.counts().items():
    print(f"  {reason.value:>15}: {count}")

print("\\nexamples:")
for record in list(outcome.evaluation_log)[:5]:
    print(f"  {record}")
        """
    ),
]


# --------------------------------------------------------------------------- #
# 03: Selection
# --------------------------------------------------------------------------- #

selection_and_units = [
    markdown(
        """
# Selection

Feature construction proposes far more candidates than any dataset can support.
Selection decides which of them are reported, and it is where most automated
feature engineering tools are weakest: an importance threshold gives no
guarantee about how many reported features are noise, and the expected number
of false discoveries grows with the size of the candidate pool.

beamfeat tests each candidate against its own null hypothesis, that the
candidate is independent of the target, and selects the candidates whose nulls
it rejects. It controls the **false discovery rate** — the expected proportion
of rejected nulls that are true, that is, of selected features that are
spurious.

The [Statistical guarantees](https://ld-shell.github.io/beamfeat/guarantees/)
page states what the guarantee covers, under which assumptions, and what was
measured. This notebook demonstrates the problem, measures the calibration and
compares the knockoff selectors.
        """
    ),
    code(
        """
import logging
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
# The selectors also log each diagnostic they record. The cells below print
# them from warnings_raised where they matter, so the logged copies are muted.
logging.getLogger("beamfeat").setLevel(logging.ERROR)

from beamfeat.selection import KnockoffSelector, PermutationSelector

rng = np.random.default_rng(0)
        """
    ),
    markdown(
        """
## The problem, demonstrated

With a pure-noise target every null is true, so every rejection is a false
rejection. A well-calibrated selector should reject almost nothing.
        """
    ),
    code(
        """
n_trials = 15
selections = []

for trial in range(n_trials):
    trial_rng = np.random.default_rng(100 + trial)
    features = trial_rng.standard_normal((200, 30))
    noise_target = trial_rng.standard_normal(200)

    result = PermutationSelector(target_fdr=0.1, n_permutations=20, random_state=trial).select(
        features, noise_target
    )
    selections.append(result.n_selected)

print(f"pure-noise target, {n_trials} trials, 30 candidate features each")
print(f"mean features selected: {np.mean(selections):.2f}")
print(f"trials selecting nothing: {sum(s == 0 for s in selections)}/{n_trials}")
        """
    ),
    markdown(
        """
## Measured calibration

More usefully: with real signal present, what fraction of the rejections are
false? This is the quantity the library claims to control.
        """
    ),
    code(
        """
def gaussian_design(seed, n=300, n_signal=5, n_noise=20, effect=3.0):
    trial_rng = np.random.default_rng(seed)
    n_features = n_signal + n_noise
    features = trial_rng.standard_normal((n, n_features))
    coefficients = np.zeros(n_features)
    coefficients[:n_signal] = effect
    target = features @ coefficients + trial_rng.standard_normal(n)
    truth = np.zeros(n_features, dtype=bool)
    truth[:n_signal] = True
    return features, target, truth


def realised_fdr(selector_factory, nominal, n_trials=15):
    false_rates, recalls = [], []
    for trial in range(n_trials):
        features, target, truth = gaussian_design(3000 + trial)
        result = selector_factory(nominal, trial).select(features, target)
        if result.n_selected:
            false_rates.append(np.sum(~truth[result.selected]) / result.n_selected)
        else:
            false_rates.append(0.0)
        recalls.append(np.sum(truth[result.selected]) / truth.sum())
    return np.mean(false_rates), np.mean(recalls)


print(f"{'nominal':>8} {'realised FDR':>14} {'power':>8}")
for nominal in (0.05, 0.1, 0.2):
    fdr, power = realised_fdr(
        lambda f, s: PermutationSelector(target_fdr=f, random_state=s, n_permutations=25), nominal
    )
    print(f"{nominal:>8.2f} {fdr:>14.3f} {power:>8.2f}")
        """
    ),
    markdown(
        """
Realised FDR tracks the nominal level, and power is full. Two reading notes,
both scientifically important. First, FDR is an **expectation**: individual
trials may exceed the level, and a mean over 15 trials carries visible Monte
Carlo noise, so values a little above nominal are consistent with control.
Second, a well-calibrated test *spends* its error budget — realised FDR near
nominal is the signature of a calibrated procedure, where a realised FDR
pinned at zero would signal wasted power.

## Knockoffs: two constructions, two sets of assumptions

The knockoff filter comes in two forms, and it matters which one you mean.

**Fixed-X knockoffs** (Barber & Candès, 2015) treat the design as fixed and
make *no assumption about the distribution of the features* — deterministic
engineered columns are admissible. The guarantee needs `n > 2p` and Gaussian
noise in `y = Xβ + ε`. Engineered designs strain it in two ways. Near-duplicate
columns drive the construction's `s` toward zero, the knockoffs become nearly
identical to the originals, and the filter loses the ability to tell them
apart: a cost in **power, not validity**. Exact dependence is worse. When the
design covariance has an eigenvalue below 1e-6 — a constant column, or one that
is a linear combination of others, as `a + b` is of `a` and `b` — the knockoffs
of the columns involved can only equal the originals, the lasso's tie-breaking
then favours the originals, and that costs validity. beamfeat leaves such
columns out of the construction, so they cannot be selected, and names them in
its warning.

**Model-X knockoffs** (Candès et al., 2018) instead assume the features are
jointly Gaussian — which engineered features are not: `log(a)` and `a * b`
are deterministic functions of shared parents. beamfeat only uses this
construction when `n <= 2p`, where the fixed-X construction does not exist,
and warns.

beamfeat routes between the two automatically and reports which assumptions
are under strain, rather than pretending otherwise.

One thing knockoffs will *not* do, since the conditional null invites the
inference: they cannot prune a term out of an expression. Selection operates
on whole candidate columns, so a candidate like `noise + (a * b) / c` is one
column with one null, rejected or not as a whole — switching the selector does
not reach inside it. Two levers do: constraining what gets *built*, which
[When a fit goes wrong](https://ld-shell.github.io/beamfeat/notebooks/04_reading_a_fit/)
does with units, and testing each column inside a candidate, which the
estimators' `input_test=True` does.
        """
    ),
    code(
        """
def engineered_design(seed, n=300):
    trial_rng = np.random.default_rng(seed)
    a = trial_rng.uniform(1.0, 5.0, n)
    b = trial_rng.uniform(1.0, 5.0, n)
    c = trial_rng.uniform(1.0, 5.0, n)
    columns = [
        a, b, c, np.log(a), np.log(b), np.sqrt(a), 1.0 / a,
        a * b, a / b, b / a, a * c, a - b, a + b, a**2, b**2,
    ]
    return np.column_stack(columns), a * b + trial_rng.normal(0, 0.1, n)


features, target = engineered_design(5000)

knockoff_result = KnockoffSelector(target_fdr=0.1).select(features, target)
print("knockoff selector on an engineered design:")
for message in knockoff_result.warnings_raised:
    print(f"  warning: {message}")

permutation_result = PermutationSelector(target_fdr=0.1, n_permutations=25).select(features, target)
print(f"\\npermutation selector warnings: {permutation_result.warnings_raised or 'none'}")
        """
    ),
    markdown(
        """
So the practical division of labour: the permutation selector is the default
because its validity does not depend on the design at all; fixed-X knockoffs
are a strong choice when there are more than twice as many rows as candidates
and the *noise* is roughly Gaussian (the features can be anything); model-X is
a last resort for `n <= 2p`.

One further caveat, measured rather than assumed: the `offset` parameter
dominates knockoff power on narrow designs. `offset=1` (knockoff+) requires
`(1 + #negatives) / #positives <= target_fdr`, which cannot be satisfied when
there are fewer than `1 / target_fdr` features, regardless of signal strength.
        """
    ),
    code(
        """
print(f"{'offset':>8} {'power':>8}")
for offset in (0, 1):
    recalls = []
    for trial in range(10):
        features, target, truth = gaussian_design(6000 + trial)
        result = KnockoffSelector(target_fdr=0.1, random_state=trial, offset=offset).select(
            features, target
        )
        recalls.append(np.sum(truth[result.selected]) / truth.sum())
    print(f"{offset:>8} {np.mean(recalls):>8.2f}")
        """
    ),
    markdown(
        """
## End to end

Putting search and selection together: construct candidates, then keep only
those whose nulls the FDR-controlled test rejects.
        """
    ),
    code(
        """
from beamfeat import BeamSearch, Evaluator

n = 500
data = {name: rng.uniform(1.0, 6.0, n) for name in "abcd"}
y = (data["a"] * data["b"]) / data["c"] + rng.normal(0, 0.05, n)

search_result = BeamSearch(max_depth=2, beam_width=40, random_state=0).run(data, y)
evaluator = Evaluator(data)
nodes, matrix = evaluator.evaluate_many(search_result.nodes)

selection = PermutationSelector(target_fdr=0.1, n_permutations=30).select(matrix, y)

print(f"proposed: {search_result.n_proposed_total}")
print(f"kept by search: {len(search_result)}")
print(f"nulls rejected by selection: {selection.n_selected}")
print("\\nselected features:")
for index in selection.selected:
    print(f"  {nodes[index].name}")
        """
    ),
    markdown(
        """
## What to read next

- [When a fit goes wrong](https://ld-shell.github.io/beamfeat/notebooks/04_reading_a_fit/)
  — where this guarantee applies in a fitted equation, and where it does not.
- [Screening another tool's equation](https://ld-shell.github.io/beamfeat/notebooks/06_screening_an_equation/)
  — the same test applied to the terms of an equation from PySR, Operon,
  gplearn or PySINDy.
        """
    ),
]


# --------------------------------------------------------------------------- #
# 04: When a fit goes wrong
# --------------------------------------------------------------------------- #

reading_a_fit = [
    markdown(
        """
# When a fit goes wrong

Getting started plants an answer and checks that beamfeat finds it. Real fits
do not arrive that way. They arrive as an equation you did
not write, containing columns you did not expect, with `fdr_controlled_`
reporting `True` and no obvious way to tell a triumph from a coincidence.

This notebook is about that moment. We take a problem with a known physical
answer, hide it among noise, and then get it wrong on purpose — because the
ways it goes wrong are more instructive than the way it goes right, and every
one of them has a fix.

The user guide's
[Reading a fit](https://ld-shell.github.io/beamfeat/guide/reading-a-fit/) page is
the reference for each part of a fit's output.
        """
    ),
    code(
        """
import sys
import warnings

import numpy as np
import pandas as pd
from IPython.display import Math, display


# beamfeat's warnings, in order with the printed output and without this
# machine's file paths
def show_warning(message, category, *_):
    sys.stdout.flush()
    print(f"{category.__name__}: {message}", file=sys.stderr, flush=True)


warnings.filterwarnings("default")
warnings.showwarning = show_warning

from beamfeat import BeamFeatRegressor

rng = np.random.default_rng(99)
n = 300
        """
    ),
    markdown(
        """
## The problem

Hydraulic power of a centrifugal pump, `P = rho * g * Q * H / eta`: density,
gravity, flow rate, head, efficiency. Five real variables, buried among eight
columns of plausible-looking nonsense — the ambient noise any plant historian
is full of.

Note that `g` is a constant. Keep an eye on it.
        """
    ),
    code(
        """
columns = {
    "rho": rng.uniform(800, 1200, n),   # density, kg/m^3
    "g": np.full(n, 9.81),              # gravity, m/s^2 — constant
    "Q": rng.uniform(0.01, 0.5, n),     # flow rate, m^3/s
    "H": rng.uniform(10, 100, n),       # head, m
    "eta": rng.uniform(0.6, 0.9, n),    # efficiency, dimensionless
}
power = columns["rho"] * columns["g"] * columns["Q"] * columns["H"] / columns["eta"]
y = power + rng.normal(0, 0.02 * power.std(), n)

for index in range(8):
    columns[f"noise_{index}"] = rng.uniform(0, 50, n)

X = pd.DataFrame(columns)
print(f"{X.shape[0]} rows, {X.shape[1]} columns, {X.shape[1] - 5} of them irrelevant")
        """
    ),
    markdown(
        """
## Start at the defaults

Always. The defaults are `max_depth=2`, `beam_width=50`.
        """
    ),
    code(
        """
model = BeamFeatRegressor(random_state=99).fit(X, y)

print(model.equation())
display(Math(model.latex(note=False)))
print(f"R^2: {model.score(X, y):.4f}")
        """
    ),
    markdown(
        """
`(H * Q) / (eta / rho)` is `rho * Q * H / eta` — the physics, exactly, with
none of the eight noise columns in it.

The suffix is the equation being honest about its own scope: screening
certified fifty-one formulas, most of them pairing the physics core with a
noise column, and one carries the model. Those fifty-one are the set the
guarantee covers. The one printed is a *whole equation*: besides its search,
the default fits short fixed lists of terms at once (`exact_form`), and such a
list held this law. `parsimony=None` prints the search's formulas, and
the section below on the marginal null explains why the noisy ones are there
and why rejecting their nulls is not an error.

### Where did gravity go?

It is in the coefficient. `g` never varies, so no expression containing it can
be distinguished from the same expression without it: `rho * g` is just
`9.81 * rho`, perfectly collinear with `rho`, and the redundancy pass keeps one
representative of the pair. The scaling then lands in the linear model, which
is why the coefficient reads 9.8 rather than 1: the simplest value the data do
not rule out (`exact_form`). Under `parsimony=None` the same scaling is shared
across fifty collinear terms and the leading coefficient reads lower, which is
why a constant is easiest to read off the compact fit.

This generalises. A multiplicative constant is absorbed into the coefficient
rather than recovered as a symbol, so its absence from the formula is not a
miss. Check the coefficient before concluding a factor was lost.
        """
    ),
    markdown(
        """
## Searching harder makes it worse

Five variables feels like it should need a deep search. Let us give it one:
depth 3, and a wider beam. `exact_form=False` leaves the whole equations out,
from here to the end of the section on units: they would print this law
whatever the search did, and a law that is not on their lists has only the
search. `verbose=1` shows what each stage did.
        """
    ),
    code(
        """
deep = BeamFeatRegressor(
    random_state=99, max_depth=3, beam_width=60, exact_form=False, verbose=1
).fit(X, y)

print()
print(deep.equation())
display(Math(deep.latex(note=False)))
print(f"R^2: {deep.score(X, y):.4f}")
print(f"fdr_controlled_: {deep.fdr_controlled_}")
print(
    f"candidates proposed: {deep.search_result_.n_proposed_total}, "
    f"against {model.search_result_.n_proposed_total} at the defaults"
)
        """
    ),
    markdown(
        """
The physics is still in there — `(H * Q) / (eta / rho)`, spelled as at the
defaults — but `noise_0` has been bolted onto it, and `fdr_controlled_` is
still `True`. The R^2 is unchanged to four decimals. We searched four times as many
candidates for an equation nobody can read.

### Why the flag is still True

This is the single most important thing to understand about the guarantee, and
it is not a defect.

The null being tested is **marginal**: is this expression, *as a whole*,
independent of the target? An expression that combines the true core with a
noise column is emphatically not independent of the target — the core sees to
that — so its null is false and rejecting it is not an error under the
criterion. The guarantee bounds the expected share of selected formulas that
are pure noise. It says nothing about whether every column inside a formula
earns its place.

So `fdr_controlled_ = True` means what it says, and it is not the property you
wanted here. Noise hitchhikes on a strong signal.
        """
    ),
    markdown(
        """
## Depth is not the number of variables

The instinct that sent us to `max_depth=3` was wrong arithmetic. Depth counts
*composition levels*, not variables, and a binary operator combines any two
surviving expressions — not a variable onto a chain.

So `rho * Q * H / eta`, four variables, is depth **two**:

| depth | built |
|---|---|
| 1 | `(Q * H)` and `(eta / rho)` |
| 2 | `(Q * H) / (eta / rho)` |

The default reached it on the first try. The extra level bought no accuracy and
gave the search room to decorate a finished answer with noise. Raise `max_depth`
when a target you expect is *not* being recovered, never speculatively: a deeper
search enlarges the candidate pool, every threshold scales as 1/m, and each
extra candidate costs power on the ones that matter.
        """
    ),
    markdown(
        """
## Units are the fix

The screen cannot tell that `noise_0` does not belong — as we just saw, the
expression is genuinely associated with the target once `noise_0` is attached
to the core. Physics can. You cannot add a dimensionless number to a quantity
in kg·m/s, and beamfeat rules out such expressions at construction, before they
are ever scored. (There is a statistical route too: `input_test=True` tests
each column inside each term, as the guide describes.)
        """
    ),
    code(
        r"""
units = {
    "rho": "kg/m**3", "g": "m/s**2", "Q": "m**3/s", "H": "m",
    "eta": "dimensionless",
    **{f"noise_{index}": "dimensionless" for index in range(8)},
}

gated = BeamFeatRegressor(
    random_state=99, max_depth=3, beam_width=60, exact_form=False, units=units
).fit(X, y)

print(gated.equation())
display(Math(gated.latex(note=False)))
print(f"R^2: {gated.score(X, y):.4f}")


from beamfeat import UnitError
from beamfeat.expression import combine, leaf, transform


# The same expression built with the units above; UnitError if they rule it out.
def with_units(node):
    if node.is_leaf:
        return leaf(node.column, units[node.column])
    children = [with_units(child) for child in node.children]
    if len(children) == 1:
        return transform(node.op, children[0], node.const)
    return combine(node.op, *children)


# Formulas of the whole certified set, not only the pruned equation, that the
# units rule out.
def ruled_out(model):
    full = BeamFeatRegressor(**{**model.get_params(), "parsimony": None, "verbose": 0}).fit(X, y)
    count = 0
    for node in full.features_:
        try:
            with_units(node)
        except UnitError:
            count += 1
    return count, full.n_features_out_


for label, m in (("no units", deep), ("units", gated)):
    count, total = ruled_out(m)
    print(f"certified formulas the units rule out, {label:8s}: {count} of {total}")
        """
    ),
    markdown(
        """
The same over-deep search now returns the clean core. Identical R^2, no
parasites — and the effect is not just in the pruned equation: rebuilt with the
units, almost every formula the unlabelled search certified is ruled out, most
of them for adding a noise column to a dimensioned quantity, and not one of
those certified under the units is. That is the general lesson — where a
statistical criterion cannot separate two candidates, a structural constraint
often can, and it costs nothing because it applies before any numerical work.

Two cautions about what units check.

They enforce that an expression is internally coherent, not that it matches the
target's dimension. `rho * Q * H / eta` is kg·m/s while power is watts, and
nothing objects, because `g` was absorbed. Units rule out nonsense; they will
not tell you a factor is missing.

And a *dimensionless* column is legal almost everywhere. `Q / noise_7` is still
m³/s, and `noise_3 + noise_5` adds one dimensionless column to another, so
noise can ride in even under a full labelling, and most of the certified set
still mentions one. What units removed is the whole class of violations —
adding a bare number to a physical quantity — not every appearance of an
irrelevant column.
        """
    ),
    markdown(
        """
### Cover every column

Labelling the five real measurements and leaving the noise columns blank looks
like the careful thing to do. It is not.
        """
    ),
    code(
        """
partial = {
    "rho": "kg/m**3", "g": "m/s**2", "Q": "m**3/s", "H": "m",
    "eta": "dimensionless",
}

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    half_gated = BeamFeatRegressor(
        random_state=99, max_depth=3, beam_width=60, exact_form=False, units=partial
    ).fit(X, y)

for entry in caught:
    if "units cover" in str(entry.message):
        print(str(entry.message)[:200])
        break

print()
print(half_gated.equation())
display(Math(half_gated.latex(note=False)))
        """
    ),
    markdown(
        """
`noise_0` is back, added directly to a kg·m/s quantity — the exact violation
the units pass exists to catch. An unlabelled column is dimensionally
*unconstrained*, so it combines freely with everything, and the gate stops
binding on precisely the columns you did not vouch for. Units are all or
nothing; give the genuinely unitless columns `"dimensionless"`.
        """
    ),
    markdown(
        """
## The equation is not the certified set

`equation()` prints the parsimony subset, and its suffix says so. The guarantee
covers the larger screened set, which `selection_report_` holds in full, with
a permutation p-value and its q-value per candidate.
        """
    ),
    code(
        """
report = deep.selection_report_
screened = [row for row in report if row["screened"]]
printed = [row for row in report if row["kept"]]

print(f"candidates screened: {len(report)}")
print(f"certified (guarantee applies here): {len(screened)}")
print(f"terms in equation(): {len(printed)}")
print(f"|S|/|S'|: {deep.fdp_inflation_:.2f}")
print(f"fdr_controlled_: {deep.fdr_controlled_}   fdr_scope_: {deep.fdr_scope_!r}")
print()
for row in sorted(screened, key=lambda r: r["p_value"])[:3]:
    formula = row["formula"]
    shown = formula if len(formula) <= 62 else formula[:59] + "..."
    print(f"  {shown:62} p={row['p_value']:.2e} q={row['q_value']:.2e}")
        """
    ),
    markdown(
        """
The gap matters. Parsimony picks a subset by greedy forward selection on the
same rows, and a data-dependent subset of an FDR-controlled set does not
inherit the guarantee: pruning cannot add false discoveries, but it can raise
the false discovery *proportion*, because the denominator shrinks faster than
the numerator, and `fdp_inflation_` reports by how much. This is why
`fdr_controlled_` and `fdr_scope_` are two attributes rather than one: the
flag is `True` and the scope is the screened set, not the printed equation. What that costs in
fit is small and has been measured — about a thousandth of R^2 across 308
paired fits, held out in every study but one scored in-sample, in
`benchmarks/PARSIMONY_COST.md`. Report the screened set
when you need the guarantee; use the equation when you need something to read.
        """
    ),
    markdown(
        """
## The equation at every size

The forward step adds terms one at a time and stops when the next would add
less than `parsimony_tol` to R^2. `equations()` continues it through the whole
screened set, one equation per number of terms, so you can see what the
stopping point traded away. When a whole equation is printed, the path holds
its terms only; `exact_form=False` shows the search's:
        """
    ),
    code(
        """
searched = BeamFeatRegressor(random_state=99, exact_form=False).fit(X, y)
print(searched.equations(max_n_terms=4))
        """
    ),
    markdown(
        """
Line 1, marked, is the fitted model. Lines 2 to 4 each add a term that pairs
part of the core with a noise column and gains less than 1e-4 of R^2 — the
noisy members of the fifty certified formulas, met one at a time, and the
reason the forward step stopped after line 1. Complexity counts the nodes of
each term's expression tree, plus one per term for its coefficient. The R^2 is
in-sample, on the rows screening used, and the lines carry no coefficients
because only the marked one has been fitted.

The last line of the output is the one to keep in mind. Every line is a subset
of the screened set chosen on the rows screening used, so picking line 3
because it reads well is the same kind of choice the forward step makes, and
the guarantee covers it no more than it covers line 1. It covers line 50, the
screened set itself, which is the equation `parsimony=None` fits. The records
behind the text are in `equations_`.
        """
    ),
    markdown(
        """
## When nothing is selected

Two very different situations produce an empty selection, and they have
different fixes. Here is the honest one — a target that is pure noise.
        """
    ),
    code(
        """
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    empty = BeamFeatRegressor(random_state=0).fit(X, rng.normal(0, 1, n))

print(f"features constructed: {empty.n_features_out_}")
print(f"fdr_controlled_: {empty.fdr_controlled_}")
for entry in caught:
    print(f"  warning: {str(entry.message)[:130]}")
        """
    ),
    markdown(
        """
An intercept-only model and a visible warning, which is the correct answer:
there was nothing to find, and the constructor declined to invent it.
`fdr_controlled_` reads `False` here rather than `True` — no feature was
returned, so nothing carries the guarantee, and the flag describes what came
back rather than how hard the procedure tried.

The other case looks identical from the outside but is not. If the candidate
pool is large enough that the multiplicity threshold falls below the smallest
p-value the permutation budget can produce, the correction cannot reject
*anything*, whatever the data say. The selector detects this and says so in its
warning, naming the correction and what to change. So read the warning before
concluding there is no signal: an empty selection with a budget warning means
that no null could have been rejected at that budget, not that the data are
silent.
        """
    ),
    markdown(
        """
## Writing it down

`latex()` typesets `equation()`, with the same terms, coefficients and note. It
returns a string without math delimiters, which a notebook renders with
`IPython.display.Math`, as under each printed equation above:
        """
    ),
    code(
        """
Math(model.latex())
        """
    ),
    code(
        """
print(model.latex(note=False))
print(model.latex_formulas())
        """
    ),
    markdown(
        """
`latex(note=False)` leaves the note off, for pasting into a document. The
guarantee still covers the fifty-one screened terms, so say so wherever the
equation appears. `latex_formulas()` gives the features alone, and the
transformer has it too. Both need sympy (`pip install "beamfeat[display]"`, or
`conda install -c conda-forge sympy`), as `to_sympy()` does.

## Running it elsewhere

`to_sympy()` returns each feature as a sympy expression in real symbols named
after the columns, so `sympy.lambdify` turns the features into a function of
plain arrays. Fold the model's standardisation into its coefficients and that
reproduces `predict`:
        """
    ),
    code(
        """
import sympy

symbols = sympy.symbols(list(X.columns), real=True)  # one per column, in order
features = sympy.lambdify(symbols, model.to_sympy(), modules="numpy")

raw = model.coef_ / model.scaler_.scale_
offset = model.intercept_ - raw @ model.scaler_.mean_
exported = np.column_stack(features(*X.to_numpy().T)) @ raw + offset

print(model.to_sympy())
print(f"agrees with predict(): {np.allclose(exported, model.predict(X))}")
        """
    ),
    markdown(
        """
`modules="jax"` or `modules="torch"` (sympy 1.14 or newer) gives the same
function on JAX or PyTorch arrays, with `jnp.stack(..., axis=1)` or `torch.stack(..., dim=1)` in place of
`np.column_stack`; the coefficients and offset are plain arrays to convert
once. Neither library is needed for this notebook, so only NumPy runs here. The
column names are valid identifiers, so the symbols carry them unchanged; other
names are sanitised, and the expressions' `free_symbols` show what they became.

Two differences from `predict` remain. sympy may rewrite an expression into an
equivalent form — `(H * Q) / (eta / rho)` came back as `H*Q*rho/eta` — so a
value can overflow in one and not the other. And a row outside a formula's
domain gives whatever the array library gives there, where `predict` gives NaN
and a warning.
        """
    ),
    markdown(
        """
## A checklist

- Start at the defaults. Raise `beam_width` when an expected target is missed;
  raise `max_depth` only when the target genuinely needs the depth, and count
  composition levels, not variables.
- An equation that grew noise terms is a sign you searched too deep, not that
  you need to search deeper.
- `fdr_controlled_ = True` says the guarantee holds: on average at most
  `target_fdr` of the certified formulas are noise. It does not say every
  column in a formula belongs; `input_test=True` tests that.
- On a noisy target the default equation can carry terms that each add a
  little by fitting noise; `parsimony_alpha=0.05` stops them, when you want an
  equation to read rather than the best prediction.
- Supply units when you have them, for every column.
- A missing constant is usually in the coefficient.
- Quote `selection_report_` when you need the guarantee; quote `equation()`
  when you need a sentence.
- An equation picked from `equations()` carries no more of the guarantee than
  `equation()` does, and `latex(note=False)` drops the note, not the caveat.
- Read the warnings. They distinguish states that look identical from outside.
        """
    ),
    markdown(
        """
## What to read next

- [Comparing settings](https://ld-shell.github.io/beamfeat/notebooks/05_choosing_a_setting/)
  — the settings that shorten the equation, test its columns or re-test its
  terms, compared on one problem.
- [Search and scoring](https://ld-shell.github.io/beamfeat/notebooks/02_search_and_scoring/)
  — beam width, depth and the scoring strategies, with the trace that shows
  where the cost went, and how units prune the search.
- [Selection](https://ld-shell.github.io/beamfeat/notebooks/03_selection_and_units/)
  — the calibration behind the guarantee, and why the default is not
  knockoffs.
        """
    ),
]


# --------------------------------------------------------------------------- #
# 05: Comparing settings
# --------------------------------------------------------------------------- #

choosing_a_setting = [
    markdown(
        """
# Comparing settings

The default fit is built for prediction: its forward step keeps adding
certified formulas while each still raises R² on the selection rows by at
least `parsimony_tol`, so on noisy data the equation runs to many terms. An
equation to read or report wants other things: fewer terms, every column
shown to matter, or a guarantee that covers the printed terms themselves.
Each has a setting. This notebook fits one problem under each, reads what it
prints, and then compares them the way your own data allows, with no law to
check against.

The [Choosing a setting](https://ld-shell.github.io/beamfeat/settings/) page
measures these settings on real data, and the user guide's page on
[the printed equation](https://ld-shell.github.io/beamfeat/guide/printed-equation/)
describes each in full.
        """
    ),
    code(
        """
import time
import warnings

import numpy as np
import pandas as pd
from IPython.display import Math, display
from sklearn.metrics import r2_score
from sklearn.model_selection import cross_val_score

warnings.filterwarnings("ignore")

from beamfeat import BeamFeatRegressor

rng = np.random.default_rng(0)
        """
    ),
    markdown(
        """
## The problem

The law from Getting started, `y = (a * b) / c`, with noise at three quarters
of the law's own spread, beside nine columns that play no part in it. That
much noise leaves about a third of the target's variance unexplained even by
the law, so each fit is also scored on 2,000 new rows against the law itself.
        """
    ),
    code(
        """
n = 500
X = pd.DataFrame(rng.uniform(1.0, 6.0, (n, 12)), columns=list("abcdefghijkl"))
law = X["a"] * X["b"] / X["c"]
y = law + rng.normal(0, 0.75 * law.std(), n)

# New rows, to score each equation against the law rather than the noise.
new = pd.DataFrame(rng.uniform(1.0, 6.0, (2000, 12)), columns=X.columns)
truth = new["a"] * new["b"] / new["c"]

settings, fitted, seconds = {}, {}, {}


def fit(label, **options):
    # Fit one setting, keep it for the comparison at the end, show its equation.
    started = time.perf_counter()
    fitted[label] = BeamFeatRegressor(random_state=0, **options).fit(X, y)
    seconds[label] = time.perf_counter() - started
    settings[label] = options
    print(fitted[label].equation())
    display(Math(fitted[label].latex(note=False)))
        """
    ),
    markdown(
        """
## The default

No options beyond the seed.
        """
    ),
    code(
        """
fit("default")
        """
    ),
    markdown(
        """
The first term is the law. The six after it each add a little by fitting
noise, and four of them read a column the law does not use: `e`, `i`, `j` or
`k`. The suffix says the equation is 7 of the 51 certified formulas, and it
already names the next setting.

## A short equation: `parsimony_alpha`

`parsimony_alpha=0.05` gives the forward step a stopping rule: it stops at
the first term whose gain a wild-bootstrap test cannot tell from the best
gain the remaining terms reach against noise. It is a rule for stopping, not
a guarantee.
        """
    ),
    code(
        """
fit("parsimony_alpha", parsimony_alpha=0.05)
        """
    ),
    markdown(
        """
The law itself. Its fitted coefficient and intercept were rounded to 1 and 0,
the simplest values the data do not rule out (`exact_form`, on by default).

## Charging for size: `node_penalty` and `beam_penalty`

The size costs charge a formula for the nodes of its expression tree.
`beam_penalty=0.002` subtracts 0.002 per node from a candidate's score when
the search decides what enters the beam, so smaller candidates survive.
`node_penalty=0.0001` subtracts 0.001 from a term's gain in R² for every ten
nodes it adds, in the forward step. `node_penalty=0.0003, beam_penalty=0.005`
prunes harder than that light pair. Both are regression options, and neither
costs rows.
        """
    ),
    code(
        """
fit("light size costs", node_penalty=0.0001, beam_penalty=0.002)
fit("heavier size costs", node_penalty=0.0003, beam_penalty=0.005)
        """
    ),
    markdown(
        """
Five terms and four, against the default's seven. A size cost charges for
size, not for irrelevance: both equations still read `i` and `j`, inside
terms short enough to pay their way.

## Every column tested: `input_test`

`input_test=True` tests each column inside each formula, by permuting that
column's rows inside the formula alone, and drops a certified formula when
the null for any of its columns is not rejected. It adds a guarantee of its
own: false discovery rate control over the (formula, column) pairs.
        """
    ),
    code(
        """
fit("input_test", input_test=True)
        """
    ),
    markdown(
        """
Every term is now built from `a`, `b` and `c`: the suffix says the test
dropped 27 of the 50 certified formulas. The equation is not short, though.
The forward step still keeps six terms, the law among five others built from
the same columns, and the test takes several times the default's fit time.

## The printed terms re-tested: `parsimony_holdout` and `certify_test`

Under every setting so far, the guarantee on the terms covers the screened
set, the certified formulas the equation is drawn from, rather than the
equation itself. `parsimony_holdout=0.3` holds back 30% of the selection rows
from the screen and the forward step, then re-tests the printed terms on
those rows, so that the guarantee covers what is printed.
`certify_test="conditional"` makes the re-test ask of each term whether it
adds anything given the other printed terms, so a term that only rides on
another is dropped. After the forward step it needs `parsimony_alpha`:
        """
    ),
    code(
        """
try:
    BeamFeatRegressor(parsimony_holdout=0.3, certify_test="conditional").fit(X, y)
except ValueError as error:
    print(f"ValueError: {error}")
        """
    ),
    code(
        """
fit("re-test", parsimony_alpha=0.05, parsimony_holdout=0.3, certify_test="conditional")
print(f"fdr_scope_: {fitted['re-test'].fdr_scope_}")
        """
    ),
    markdown(
        """
The law again, now with no suffix, and `fdr_scope_` says why: the guarantee
covers the printed equation. The conditional test had nothing to drop here,
since `parsimony_alpha` had stopped at one term; it matters when several
terms reach the re-test. Its p-values are approximate, and it is for
regression only. `certify_test` acts only in this re-test, so without
`parsimony_holdout` it changes nothing.

## Side by side

Each setting again under five-fold cross-validation on the noisy rows, which
is what your own data allows, beside the score against the law, which only a
known answer allows.
        """
    ),
    code(
        """
rows = {}
for label, options in settings.items():
    model = fitted[label]
    cv = cross_val_score(BeamFeatRegressor(random_state=0, **options), X, y)
    rows[label] = {
        "terms": len(model.formulas()),
        "equation_nodes_": model.equation_nodes_,
        "CV R², mean": cv.mean(),
        "CV R², worst fold": cv.min(),
        "R² against the law": r2_score(truth, model.predict(new)),
        "fdr_scope_": model.fdr_scope_,
        "fit seconds": round(seconds[label], 1),
    }

pd.DataFrame.from_dict(rows, orient="index").round(4)
        """
    ),
    markdown(
        """
## Choosing without a known law

On your own data there is no law to score against, but the cross-validated
R² and `equation_nodes_` are still there. Compare settings on those two: take
the smallest equation whose mean score is within about 0.005 of the best, and
check the worst fold as well as the mean, since on real data a setting can
lose badly on one split. Here that is the one-term law of
`parsimony_alpha=0.05`, whose worst fold is among the best too. The default's six
extra terms buy nothing on these rows: its mean score is below the law's. On
real data, whose targets carry many modest effects, the default usually
predicts better, and the documentation's
[Choosing a setting](https://ld-shell.github.io/beamfeat/settings/) page
measures by how much.

`input_test` comes within 0.008 of the best, at 52 nodes against 9. The
re-test chooses the same law as `parsimony_alpha` in every fold: the rows it
held back still left enough. Its mean score is a little lower because it keeps
the least-squares constants, where `parsimony_alpha` rounds them to the law's.
With fewer rows to choose on, a hold-back can cost the first term, so use it
when the selection rows number a few hundred or more.

## What each setting guarantees

`fdr_scope_` names the set the false discovery rate guarantee covers. Under
the first five settings it is the screened set: pruning to a shorter equation
cannot add false discoveries, but it can raise their share. `input_test` adds
a guarantee of its own over the columns inside each term; `parsimony_alpha`
and the size costs add none, since they only change which candidates reach
the screen or which certified formulas are printed. The re-test moves the
guarantee onto the printed terms, and with `certify_test="conditional"` a
term's null is that it adds nothing given the other printed terms, so a term
that rides on another counts as a false discovery.
[Statistical guarantees](https://ld-shell.github.io/beamfeat/guarantees/)
sets out each one.

## A rule of thumb

Keep the default for prediction. For an equation to read or report, use
`parsimony_alpha=0.05` or a size cost, and add `input_test=True` when every
column must be shown to matter, at several times the fit time. When the
printed terms themselves must carry the guarantee, add
`parsimony_holdout=0.3, certify_test="conditional"` to
`parsimony_alpha=0.05`, if the selection rows number a few hundred or more.
Whichever you choose, check it by cross-validation as above.
        """
    ),
    markdown(
        """
## What to read next

- [Screening another tool's equation](https://ld-shell.github.io/beamfeat/notebooks/06_screening_an_equation/)
  — the screen applied to an equation from PySR, Operon, gplearn or PySINDy.
- [Selection](https://ld-shell.github.io/beamfeat/notebooks/03_selection_and_units/)
  — how the screen's false discovery rate control works, and why the default
  is not knockoffs.
- The documentation's
  [Choosing a setting](https://ld-shell.github.io/beamfeat/settings/) page —
  these settings measured on real data, and the options not covered here.
        """
    ),
]


# --------------------------------------------------------------------------- #
# 06: Screening another tool's equation
# --------------------------------------------------------------------------- #

screening_an_equation = [
    markdown(
        """
# Screening another tool's equation

A symbolic regression tool such as PySR, Operon, gplearn or PySINDy reports
an equation with no statement about whether its terms are real.
`screen_equation` tests each term on rows the tool never saw, with the
permutation test beamfeat's own fits use, and keeps the terms whose null is
rejected under false discovery rate control. This notebook runs the whole
workflow: hold rows out, let a tool search the rest, screen its equation,
test the columns inside each term, and refit what is kept. The user guide's
[Another tool's equation](https://ld-shell.github.io/beamfeat/guide/other-tools/)
page is the reference for `screen_equation`.

`screen_equation` reads the equation with sympy, which `beamfeat[all]` in the
first cell installs.
        """
    ),
    code(
        """
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from beamfeat import screen_equation

rng = np.random.default_rng(0)
        """
    ),
    markdown(
        """
## Hold rows out first

The guarantee needs rows the tool did not search, so the split comes before
the tool sees anything. The target is `1.5*a + 0.8*b**2` plus noise; `c` to
`f` play no part in it.
        """
    ),
    code(
        """
from sklearn.model_selection import train_test_split

n = 600
X = pd.DataFrame(rng.uniform(1.0, 3.0, (n, 6)), columns=list("abcdef"))
y = 1.5 * X["a"] + 0.8 * X["b"] ** 2 + rng.normal(0, 0.5, n)

# The tool searches one half; the screen tests its equation on the other.
X_search, X_held, y_search, y_held = train_test_split(X, y, test_size=0.5, random_state=0)
        """
    ),
    markdown(
        """
## Another tool's equation

PySR needs Julia, so a stand-in plays the tool here: lasso regression over
every product of up to two columns, a sparse regression over a polynomial
library like PySINDy's. It sees `X_search` only, and its equation is written
out as text, the way a tool reports one.
        """
    ),
    code(
        """
from sklearn.linear_model import LassoCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

tool = make_pipeline(PolynomialFeatures(2, include_bias=False), LassoCV(cv=5))
tool.fit(X_search, y_search)

# The equation as text: each nonzero coefficient times its product of columns.
names = tool[0].get_feature_names_out()
lasso = tool[-1]
terms = [
    f"{coefficient:.4g}*{name.replace(' ', '*').replace('^', '**')}"
    for coefficient, name in zip(lasso.coef_, names)
    if coefficient != 0
]
reported = " + ".join(terms + [f"{lasso.intercept_:.4g}"]).replace("+ -", "- ")
print(reported)
        """
    ),
    markdown(
        """
Five terms. `a*f` and `c**2` read columns the target does not use, and there
is no `a` term: `a**2` and `a*b` stand in for it.

## Screening on the held-out rows
        """
    ),
    code(
        """
found = screen_equation(reported, X_held, y_held)
print(found.summary())
        """
    ),
    markdown(
        """
Each term of the sum is one candidate, and the constant is not a term. A
term's null is that it is independent of the target on these rows, and BY is
the Benjamini–Yekutieli step-up, which controls the false discovery rate
among the kept terms under any dependence between them. `c**2` is removed.
`a*f` is kept, although `f` has nothing to do with `y`: the term rides on
`a`, and is related to the target through it.

## Every column tested

`input_test=True` also tests each column inside each term of more than one,
by permuting that column's rows inside the term alone. A column's null is
that it is independent of the target and of the term's other columns
together.
        """
    ),
    code(
        """
found = screen_equation(reported, X_held, y_held, input_test=True)
print(found.summary())
        """
    ),
    markdown(
        """
`a*f` goes, since the null for `f` inside it is not rejected. `a*b` stays:
both of its columns belong to the target, although the product does not. A
screen keeps terms related to the target, which is not the same as finding
the law; no test of association can tell a stand-in from the term it stands
in for.

## Refitting what is kept

`found.kept_terms` holds the kept terms as the tool wrote them, coefficients
and all. To use them, refit the coefficients on the rows the tool searched,
never on `X_held`: those rows have done their job, and a refit on them would
use them twice.
        """
    ),
    code(
        """
import sympy
from sklearn.linear_model import LinearRegression

symbols = sympy.symbols(list(X.columns))
# Each kept term without its coefficient, as a function of the columns.
shapes = [term.as_coeff_Mul()[1] for term in found.kept_terms]
functions = [sympy.lambdify(symbols, shape, "numpy") for shape in shapes]


def design(frame):
    values = frame.to_numpy().T
    return np.column_stack([function(*values) for function in functions])


refit = LinearRegression().fit(design(X_search), y_search)
print(" + ".join(f"{c:.4g}*{s}" for c, s in zip(refit.coef_, shapes)) + f" + {refit.intercept_:.4g}")
        """
    ),
    markdown(
        """
New rows from the same source show what the screen cost:
        """
    ),
    code(
        """
from sklearn.metrics import r2_score

X_new = pd.DataFrame(rng.uniform(1.0, 3.0, (2000, 6)), columns=X.columns)
law = 1.5 * X_new["a"] + 0.8 * X_new["b"] ** 2

for label, predicted in (
    (f"the tool's {len(found.terms)} terms", tool.predict(X_new)),
    (f"the {len(shapes)} kept terms, refitted", refit.predict(design(X_new))),
):
    print(f"{label:>28}: R^2 against the law {r2_score(law, predicted):.4f}")
        """
    ),
    markdown(
        """
Two fewer terms, and the same accuracy against the law. A term the screen
removes has no support on the held-out rows, which is not a finding that it
is false: with a few dozen rows a real term of modest effect is often removed.

## With a real tool

With PySR, pass the model's equation as it is:
`screen_equation(model.sympy(), X_held, y_held)`. A model fitted on an array
names its columns `x0, x1, ...`; for a DataFrame, the equation uses its
column names, and `screen_equation` reads them from the DataFrame you pass.
sympy distributes a number over a sum, so a term such as `2*(x0 + x1)` is
read as two; pass a list of terms to test each one whole. The guide's
[Another tool's equation](https://ld-shell.github.io/beamfeat/guide/other-tools/)
page has the details, including terms that cannot be tested.
        """
    ),
    markdown(
        """
## What to read next

- [Selection](https://ld-shell.github.io/beamfeat/notebooks/03_selection_and_units/)
  — how the permutation test and its false discovery rate control are
  calibrated.
- [Getting started](https://ld-shell.github.io/beamfeat/notebooks/01_getting_started/)
  — beamfeat's own search, whose candidates go through the same screen.
        """
    ),
]



if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build the tutorial notebooks.")
    ap.add_argument("--sync-docs", action="store_true",
                    help="copy the executed notebooks into docs/notebooks/ instead of building")
    if ap.parse_args().sync_docs:
        sync_docs()
    else:
        build(HERE / "01_getting_started.ipynb", getting_started, "Getting started with beamfeat")
        build(HERE / "02_search_and_scoring.ipynb", search_and_scoring, "Search and scoring")
        build(HERE / "03_selection_and_units.ipynb", selection_and_units, "Selection")
        build(HERE / "04_reading_a_fit.ipynb", reading_a_fit, "When a fit goes wrong")
        build(HERE / "05_choosing_a_setting.ipynb", choosing_a_setting, "Comparing settings")
        build(HERE / "06_screening_an_equation.ipynb", screening_an_equation, "Screening another tool's equation")
