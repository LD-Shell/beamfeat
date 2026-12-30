# Should `exact_form` be on by default?

**On 246 published laws that played no part in choosing its term lists,
`exact_form` doubled the exact formulas printed without noise and helped more
under noise, and cost a median of 1.38 times the fit time. All five
conditions set beforehand held, so it is on by default.** The plan was written
before any fit ([`PLAN.md`](PLAN.md)); every table is in [`TABLES.md`](TABLES.md).

| condition, at the default search on 1,000 rows | result |
| :-- | :-- |
| exact formulas up by at least 5 points, 95% interval above 0 | +7.5 (5.1 to 10.3) |
| at most 1% of splits lose an exact formula | 4 of 3,690 (0.11%) |
| at each noise level, no more laws lose than gain 0.005 of test R² | 38 up and 2 down, 31 and 2, 30 and 4 |
| tables with more than seven inputs: no more lose than gain, none by over 0.01 | 78 tables, 42 up, at least 41 of them simulated data, and none down |
| median fit time at most 1.5 times | 1.38 |

| exact formula, `exact_form=False` / `exact_form` | noise 0 | noise 0.01 | noise 0.1 |
| :-- | --: | --: | --: |
| 1,000 rows | 8.8 / 18.1% | 3.2 / 10.3% | 0.3 / 6.4% |
| 200 rows | 8.4 / 17.6% | 2.8 / 7.5% | 0.1 / 3.9% |
| 1,000 rows, `max_depth=3` and fitted frequencies | 10.0 / 18.7% | 5.7 / 10.8% | 0.5 / 6.8% |

- **Three runs.** The first met every condition but time (2.11 times). The fits
  were then made faster without changing them, a denominator with a pole at the
  edge of the training rows was refused, and everything was run again. That
  check came from one of these laws, at 200 rows. In that run the default
  printed 18.3%, 10.5% and 6.4% of the formulas exactly. The step that first
  picks the relevant inputs ([`../relevant_inputs/`](../relevant_inputs/README.md))
  came later, and the figures here are of a third run with it. It is for laws
  among unrelated columns: these have none, and it lost a few of their exact
  formulas, while 42 of the 78 tables now rise instead of 6.
- **A scoring rule tightened afterwards.** The rule first credited some
  formulas on two laws with enormous values, most of them constants. A formula
  that does not vary is now never credited, and a factor must hold on 5% of
  the points. That removed 5 to 7 credits from every setting alike, so no
  condition's result changed.
- **Where it loses.** A whole equation can stand in for a law outside its
  lists with a slightly worse fit: Livermore2-Vars3-23 and Keijzer-1 lost 0.09
  of R². On 200 rows one fit of a law with a pole of its own
  (Livermore2-Vars2-13) fell from a poor fit to a far worse one.
- **Five laws with values above 1e154.** The harness first squared their targets
  as they were, which overflows, and left out 51 of the splits above and 63 of
  the other two runs. They are included now; no setting prints any of them
  exactly, so the counts are the same and the shares slightly lower.
- **What exact means here.** The printed formula, its constants rounded, agrees with the law on up to 400 points up to a constant
  or a factor. It is a numerical check, and the constants can still differ from the law's in the digits that rounding hides.
- **The laws were used again later.** The step that picks the relevant inputs was designed with these laws in view, with junk
  columns added; they are untouched data for the term lists only. The 78 tables had been fitted in earlier studies of other options.
- **How hard these laws are.** 147 of the 246 are formulas drawn at random by
  their authors, most beyond the reach of the search and the lists.

## The laws

`laws.py` takes every law of two collections and leaves out, by rule, those
with the form of one of SRBench's 130, repeats, and laws rarely finite on
their published range (`left_out.txt` lists all 139 with the reason). To
rebuild `laws.json`, put these in `sources/`:

| file | from | sha256 starts |
| :-- | :-- | :-- |
| `dso_benchmarks.csv` | [deep-symbolic-optimization](https://github.com/dso-org/deep-symbolic-optimization), `dso/dso/task/regression/benchmarks.csv` | `42525c6795f3ebc7` |
| `odebench.json` | [odeformer](https://github.com/sdascoli/odeformer), `odeformer/odebench/strogatz_extended.json` | `b11f8bda01ceee5c` |

```bash
python check.py      # the scoring, on formulas with a known answer
python run.py laws --out default
python run.py laws --rows 200 --seeds 0,1,2 --out 200
python run.py laws --search srbench --seeds 0,1,2 --out srbench
python run.py tables --out tables    # the tables named in results/tables.csv.gz, and no others, in $PMLB_CACHE
python report.py
```
