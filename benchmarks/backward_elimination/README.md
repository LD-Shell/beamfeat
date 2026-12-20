# Backward elimination on the regression benchmarks

> **Note for 0.10.0.** Backward elimination was
> `equation_selection="backward"` on the development branch of 0.10.0.
> The option was removed before the release (`531ad82`), so 0.10.0 has
> no backward elimination.

Keep backward elimination optional. It shortened every one of the 45
high-dimensional fits. Seven of nine datasets lost more than 0.005
in mean test R². No real dataset in the independent or release regression
suite improved in mean R². The controlled ablation examines how much of
the change came from holding rows back.

## High-dimensional data

The [nine-dataset study](../additional_experiments/bench.py) uses five
75/25 splits per dataset and model seed 0. Scores are means across splits.
Node counts are medians. The last row takes the mean of the dataset scores
and the median of the dataset sizes. Every test row had both predictions.

| Dataset | Default R² | Backward R² | Default nodes | Backward nodes |
| --- | ---: | ---: | ---: | ---: |
| BlogFeedback | 0.5292 | 0.4527 | 154 | 42 |
| Communities | 0.6407 | 0.6340 | 72 | 28 |
| CT slices | 0.6901 | 0.6771 | 59 | 46 |
| Eyedata | 0.4175 | 0.4300 | 291 | 39 |
| Geomusic | 0.8063 | 0.8008 | 54 | 29 |
| Riboflavin | 0.3888 | 0.4000 | 155 | 37 |
| Superconductivity | 0.7369 | 0.7300 | 150 | 74 |
| Tecator | 0.9898 | 0.9829 | 44 | 26 |
| UJIIndoorLoc | 0.8163 | 0.8076 | 102 | 88 |
| All nine | 0.6684 | 0.6572 | 102 | 39 |

The median change in the nine dataset means was −0.0068. On BlogFeedback,
split 1 fell from 0.5129 to 0.1282 and split 2 rose from 0.3570 to 0.4770.
Backward selection skipped at least one term within the chosen forward
prefix on 37 of 45 splits. The median paired fit CPU ratio was 0.89.

## Other studies

| Study | Pairs | Default R² | Backward R² | Median nodes | Fit CPU ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Independent, real | 20 | 0.6163 | 0.5987 | 148 → 54 | 0.89 |
| Independent, synthetic | 25 | 0.9536 | 0.9538 | 9 → 9 | 0.92 |
| Release suite, real | 30 | 0.6853 | 0.6711 | 73 → 33 | 0.95 |
| Release suite, synthetic | 90 | 0.9624 | 0.9607 | 9.5 → 10.5 | 0.96 |
| Release high-dimensional subset | 25 | 0.6433 | −0.9729 | 138 → 36 | 0.98 |
| Known laws | 60 | 0.9972 | 0.9979 | 10 → 10 | 0.91 |
| Search stress | 180 | 1.0000 | 1.0000 | 7 → 7 | 0.94 |
| Irrelevant inputs | 40 | 0.9417 | 0.9417 | 15.75 → 10.25 | 0.92 |

The [independent study](../independent/bench.py) uses 75/25 splits.
The [release comparison](../release_comparison/harness.py) uses 70/30
splits and the split number as model seed for its suite and five
high-dimensional datasets. Keep the two protocols separate. The latter
had two important failures.

- On Eyedata split 2 the backward model used a term with denominator
  `x133 - x157`. Its smallest absolute value was 1.783 in training and
  0.133 in testing. R² fell from 0.0159 to −37.6024. The median of the
  five Eyedata scores changed from 0.4432 to 0.3214.
- On Communities split 0 the backward equation divided by `x8`, zero on
  one of 598 test rows. That split has no full test R² for backward
  elimination. The table compares both fits on the 597 common rows.
  With the training mean filling the undefined value instead, the
  five-dataset averages are 0.6433 and −0.9729 to four decimals.
  All other pairs had full coverage.

The [outcomes](outcomes.csv) count equations with each property. Both
settings recovered the reference form on the same 40 of 45 checkable law
draws and all 180 stress trials. Fifteen law draws lack a reference term
list. The independent and suite recovery flags only check columns.

An irrelevant input appeared in 27 of 40 default equations and 6 of 40
backward equations. In 400 planted-signal trials the number with an extra
input fell from 338 to 143. The number with a term on exactly the true
columns and absolute correlation at least 0.999 with the signal fell
from 378 to 365. With correlated proxies these counts changed from 343
to 132 and 377 to 348, respectively. An extra input does not imply a
false rejection of marginal independence. Under the global null the
screen rejected at least one null in 2 and 4 of 200 trials.

## Reproduction

The [archive](paired.jsonl.gz) contains all 1,515 pairs. The [report](report.py)
checks 1,425 default fits against the earlier release comparison and writes
the [dataset table](datasets.csv), [study table](summary.csv) and outcomes.
The classifier is excluded because the option is regression-only.

```bash
d=benchmarks/backward_elimination
python "$d/report.py"
```

For new fits, extract the study's frozen source at `017b4d8` and use the
repository's benchmark dependencies and optional SymPy extra. Fetch all
nine high-dimensional files as described in the
[study instructions](../additional_experiments/README.md). Set
`HIGHDIM_DATA` if the nine-file cache is elsewhere. The runner checks the
file hashes. Leave `FULL_N` unset for the reference caps of 5,000 rows
on Superconductivity and 10,000 on CT, BlogFeedback and UJIIndoorLoc.
Use an empty `raw/` for a fresh run.

```bash
work=$(mktemp -d)
git archive 017b4d8 src | tar -x -C "$work"
export PYTHONPATH="$work/src" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
d=benchmarks/backward_elimination
python "$d/run.py" wide independent suite highdim designs stress junk feynman
python "$d/report.py" --pack
```

Only `equation_selection` changes. All test scoring follows fitting.
Counts use the entire automatically evaluated SymPy expression with
unrounded coefficients and intercept, as in the earlier benchmark.
SymPy may distribute sums, combine coefficients or cancel factors.
The conservative display export preserves the original operation domains
and has a different starting count. CPU ratios use paired fit times,
taking medians within datasets and then across datasets. Workers shared
the machine. The comparisons are exploratory.
