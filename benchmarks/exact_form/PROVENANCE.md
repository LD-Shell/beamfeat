# Provenance

`run.py` makes the records and `report.py` writes `TABLES.md` from them.

- **`laws.csv.gz`**: 130 laws, ten seeds, four noise levels. Rows with `source`
  = `fitted` are fits: all 14 Strogatz laws, 38 Feynman laws in full, and 620
  splits of the others. The other 2,500 splits (`replayed`) apply the package's
  two steps to the searches recorded for `../srbench_2021_gt/`, whose equations
  `exact_form=False` reproduces. In place of the conditional permutation test
  the replay asks for an HC3 t-statistic above 3.5 on every term, so its R² and
  its `used` are close to a fit's but not always equal to them. Every split has
  also been fitted directly with `exact_form`: the verdict differed in four
  replayed splits at 10% noise, exact in the replay and not in the fit, and in
  one older fit. Those five were fitted again and their rows replaced, so each
  verdict of `exact` is a fit's. In the replayed rows left, `used` differs from
  the fit's in 339 and R² by more than 0.00001 in 142, by about 0.015 at most.
  `laws_fitted_check.csv.gz` has earlier fits of the 116 Feynman laws at seed
  14423 and noise 0 and 0.1. One recorded verdict is corrected, as in
  `../srbench_2021_gt/`.
- **`junk.csv.gz`**: fits of the same laws with three junk columns, 1,000
  training rows (300 for Strogatz, whose tables have 400 rows), seeds 1 to 3.
  Four splits at 1% noise, whose older fits predated the cancelling of inputs
  that divide out of a formula, were fitted again on the final code.
- **`real.csv.gz`**: PMLB regression tables with 40 rows or more, at most
  seven inputs and more than ten target values, without the Feynman and
  Strogatz ones, at the default search settings, splits 0-19, with no junk
  columns and with three.
- **`null.csv.gz`**: `run.py null 0-599`.
- **`suite.csv`, `feynman_panel.log`**: `../run_benchmarks.py --suite all
  --methods beamfeat` and `../feynman_panel.py` at 0.11.0's defaults, on an
  idle machine; `docs/benchmarks.md` quotes them, with the times of
  `../speed_by_dataset/`. Repeated on commit e1139b1, every formula and R² was
  the same but `threshold_step`'s, whose row is from that run; on commit
  841bd6f only `mpg`'s R² differed (0.8554, now 0.8534), and it was replaced.
- **Verdicts**: `run.py` applies SRBench's symbolic rule, and skips its slow
  part only for an equation that does not follow the law on the test rows.
  `check.py` compares it with verdicts archived with `../srbench_2021_gt/`: it
  agrees on all 1,914 exact ones and on 400 of the others.
- **Code**: `null` was fitted in full on commit e1139b1. `real` and
  `new_laws/`'s `tables` were fitted in full again on commit b4733ce, whose
  forward step no longer loses a column to its units: 597 of 12,040 and 22 of
  780 rows changed and were replaced. `new_laws/`'s three sets of laws were
  fitted in full again for the release: `default` and `200` on commit 92e476c,
  where 28 rows of 14,760, on two laws, and none of 8,856 changed, and
  `srbench` on commit bc99318, where 87 of 8,856 did: the same function in a
  shorter form or with other last digits, but for a law with values near 10²²⁷
  that no setting fits. (A first pass had one more rule on rounding; the rows
  it changed were fitted again without it.) No verdict changed. The rows that changed were replaced,
  but for their `cpu`, which stays that of the first run, made on a quieter
  machine, as in `real` and `tables`.
  For `laws` and `junk`, both steps, e1139b1's and the one the older rows were
  made with, were run on every split, and the 350 and 550 splits where they
  pick different equations were fitted again; the other rows are older fits of
  the same equations. In every split of these two so repeated,
  `exact_form=False` gave the R² recorded before, to the digits kept. The
  records in `few_inputs/` are of the step it replaced. The settings of a split
  share one beam search, which none of the options changes. "default" in the
  records is `exact_form=False`.
- **Ties**: from commit b8007a1 on, a whole equation that ties with the
  search's equation, the same law written another way, gives way to it; before,
  rounding chose, and could choose differently on another machine. Every split
  that had used a whole equation was fitted again, and every split of `junk`,
  whose rows do not say. 77 splits of `laws`, 48 of `junk` and 31 of
  `new_laws/`'s laws had such a tie, none of `real`, `null` or `tables`, and
  their rows were replaced. Three verdicts changed, all in `new_laws/` at 1%
  noise.
- **Rerun**: `../srbench_2021_gt/fetch_data.py` downloads the laws; set
  `PMLB_CACHE` to a folder of PMLB `<name>.tsv.gz` files for `real`: those named
  in `real.csv.gz` and no others, since `real` fits every table there with at
  most seven inputs and more than ten target values. `laws ... --replayed` fits
  only the splits whose stored rows are not fits.

```bash
python run.py laws 860,4426,5390,14423,15795,16850,21962,23654,28020,29910 0.0,0.001,0.01,0.1
python run.py junk 1,2,3 0.01,0.1,1.0
python run.py real 0-19
python run.py real 0-19 --settings default,round,whole --part steps
python run.py null 0-599
```
