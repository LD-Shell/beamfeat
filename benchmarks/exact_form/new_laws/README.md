# Should `exact_form` be on by default?

**On 246 published laws that played no part in choosing its term lists,
`exact_form` doubled the exact formulas printed without noise and helped more
under noise, and cost a median of 1.42 times the fit time. All five
conditions set beforehand held, so it is on by default.** The plan was written
before any fit ([`PLAN.md`](PLAN.md)); every table is in [`TABLES.md`](TABLES.md).

| condition, at the default search on 1,000 rows | result |
| :-- | :-- |
| exact formulas up by at least 5 points, 95% interval above 0 | +7.6 (5.2 to 10.4) |
| at most 1% of splits lose an exact formula | 3 of 3,690 (0.08%) |
| at each noise level, no more laws lose than gain 0.005 of test R² | 39 up and 2 down, 32 and 4, 33 and 3 |
| tables with more than seven inputs: no more lose than gain, none by over 0.01 | 78 tables, 6 up, all of them simulated data, and none down |
| median fit time at most 1.5 times | 1.42 |

| exact formula, `exact_form=False` / `exact_form` | noise 0 | noise 0.01 | noise 0.1 |
| :-- | --: | --: | --: |
| 1,000 rows | 8.8 / 18.3% | 3.2 / 10.5% | 0.3 / 6.4% |
| 200 rows | 8.4 / 18.0% | 2.8 / 7.6% | 0.1 / 4.1% |
| 1,000 rows, `max_depth=3` and fitted frequencies | 10.0 / 18.8% | 5.7 / 11.0% | 0.5 / 6.8% |

- **Three runs.** The first met every condition but time (2.11 times). The fits
  were then made faster without changing them, a denominator with a pole at the
  edge of the training rows was refused, and everything was run again. That
  check came from one of these laws, at 200 rows. The step that tries the
  leading few of five to twelve inputs on their own
  ([`../few_inputs/`](../few_inputs/README.md)) came later still, so every fit
  it can change was repeated with it. It was developed on these laws with
  junk columns added; without them it changed no count of exact formulas here.
- **A scoring rule tightened afterwards.** The rule first credited some
  formulas on two laws with enormous values, most of them constants. A formula
  that does not vary is now never credited, and a factor must hold on 5% of
  the points. That removed 5 to 7 credits from every setting alike, so no
  condition's result changed.
- **Where it loses.** A whole equation can stand in for a law outside its
  lists with a slightly worse fit: Livermore2-Vars3-23 and Keijzer-1 lost 0.09
  of R². One fit of Korns-2, whose divisor crosses zero, fell from 0.03 to
  -2.69: on such a law a few rows near the pole decide R². On 200 rows one fit of a law with a pole of its own
  (Livermore2-Vars2-13) fell from a poor fit to a far worse one.
- **Five laws with values above 1e154.** The harness first squared their targets
  as they were, which overflows, and left out 51 of the splits above and 63 of
  the other two runs. They are included now; no setting prints any of them
  exactly, so the counts are the same and the shares slightly lower.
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
python run.py tables --out tables
python report.py
```
