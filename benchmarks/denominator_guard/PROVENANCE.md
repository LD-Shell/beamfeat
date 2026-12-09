# Provenance

What this study ran, on what, and how to repeat it.

## Question

beamfeat 0.7.0 added a guard that rules out a reciprocal or a quotient whose
denominator comes within the pole margin of zero on the search rows: twice
the range of the ten values nearest zero, and at least 1% of the range
(`_clear_of_pole` in `beamfeat/_operators.py`). On small samples the guard
also rules out input columns that never come near zero, so that V²/R,
ln 2 / ln(1 + g) and the plain reciprocals 1/n and 1/S could not be built.
The proposed change keeps the full margin for computed denominators, such as
the differences of spectral channels that motivated the guard on tecator,
and asks only the floor, 1% of its range, of an input column on one side of
zero. A change to the defaults needs the full release comparison with the
change on and off for each item, plus the cases it targets: here tecator's
extrapolation sets and four laws that divide by an input column. It is made
the default only with a clear gain and no real-data cost.

## beamfeat

beamfeat 0.8.2 from PyPI, with the release comparison's stack: Python 3.12,
numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1, pandas 3.1.0
(`environment.txt` has every package). Nothing in beamfeat was modified.

`guard.py` replaces, at run time, the domain predicates of the `reciprocal`
and `div` operators with dispatchers. It also registers each evaluator's
input-column arrays, which the evaluator passes to the predicates by
identity. It refuses any release but 0.8.2, whose internals it switches. The
arms:

| arm | rule for a denominator |
| :-- | :-- |
| `default` | beamfeat 0.8.2's own predicates, unchanged |
| `fix` | an input column on one side of zero: only the floor margin, 1% of its range; any other denominator: beamfeat's margin |
| `none` | the rule before the guard (0.6.x): the reciprocal rules out an exact zero; division has no predicate, a zero denominator giving a floating-point error instead |

`check_guard.py` runs 16 checks, among them:
- the default arm gives beamfeat's own predicate values;
- input columns are recognised in a real fit;
- a computed denominator keeps beamfeat's margin under `fix`;
- arms restore the previous rule;
- a default fit after the other arms is unchanged;
- within the release harness's search memo, a fit under `fix` after one
  under `default` gets its own search.

## Sources

The run used copies of these files from commit 8ba7794 (main after 0.8.2),
identical to them:

| file | SHA-256 |
| :-- | :-- |
| `benchmarks/release_comparison/harness.py` | `804105fd26bd5b2e7c5126963bf5dd33ecce18ec776d87c2f0cce7162038cd04` |
| `benchmarks/run_benchmarks.py` | `11d6dcbe088ac4412d8327832d2c301bf135265a0bc2a10df546f3901467e1f4` |
| `benchmarks/feynman_panel.py` | `8cb1eee14d4a81dfec8321f6be79efad52f012016910a30fc3bc343f5d384828` |
| `benchmarks/search_stress/stress.py` | `642737ca4764b0d024ae8720bf9093818cbbf5a39e061195eef2005c2f984111` |
| `benchmarks/tecator_chemometrics/run.py` | `1dd07e0afbe425b047222a6fddfa4619ea31055aaeba777f2c33ed8f5b214df8` |

and the data of `benchmarks/release_comparison/` (its PROVENANCE has their
hashes). The shipped scripts read the repository's files instead.

`harness.py` is that `harness.py` with these changes only:
- the settings are the three arms above, and each fit runs inside its arm;
- the search memo's key includes the arm;
- each record adds the screen's and the re-test's sizes (`selection_detail`);
- `--configs` runs some of the arms;
- the knockoff and timing parts are removed.

The item definitions, rows, splits, seeds and measures are unchanged.
`tecator.py` keeps `tecator_chemometrics/run.py`'s split definitions and its
`savgol`, `derivative` and `outside` unchanged; `size` keeps only its beamfeat
branch. It fits beamfeat only, at its defaults, on raw and second-derivative
spectra. `cases.py` fits each law with its example's data, settings and seed;
the first run read the Balmer and Michaelis–Menten tables from files, and
`cases.py` draws them from the same seeds, which gives the same values and
the same records.

## The search memo

The harness memoises beam searches within an item, keyed by the search's
settings and data, so that settings differing only after the search share
one search. The denominator rule acts inside the search. The first run used
the upstream key, so a fit under `fix` or `none` was served the search of the
`default` fit before it. The harness's own check refits each job's first item
without the memo, and it stopped that run at `highdim communities:0` ("memo
changed the fit"). The first run's results were discarded. The key now
includes the arm, and `check_guard.py` checks that the arms get separate
searches; with the upstream key, the same check returns the `default` search.

## Against the releases

`check_reproduction.py` compares each arm with the release that ships its
rule (`results/reproduction.md`). On all 1,430 items of the release
comparison, the `default` arm gives 0.8.2's records and the `fix` arm gives
0.8.3's, equation and held-out score. On tecator, the `default` arm gives
0.8.2's 10 fits on the documented split (`run.py --release`), and the `fix`
arm gives 0.8.3's 20 fits on both protocols. Refitted with the shipped
scripts, the junk, Feynman and high-dimensional studies and tecator gave the
records of the run.

## Rerun

From this folder, with `benchmarks/data/` fetched as `run_benchmarks.py`
does:

```bash
uv venv --python 3.12 venv
uv pip install --python venv -r environment.txt
venv/bin/python -I -B check_guard.py
JOBS=4 ./run_release.sh
OPENBLAS_NUM_THREADS=1 venv/bin/python -I -B tecator.py
venv/bin/python -I -B cases.py
venv/bin/python -I -B check_reproduction.py
venv/bin/python -I -B report.py
```
