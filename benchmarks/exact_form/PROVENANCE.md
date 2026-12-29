# Provenance

`run.py` makes the records and `report.py` writes `TABLES.md` from them.

- **`laws.csv.gz`**: 130 laws, ten seeds, four noise levels. Rows with `source`
  = `fitted` are fits: all 14 Strogatz laws, 37 Feynman laws in full, and 572
  splits of the others. The other 2,588 splits (`replayed`) apply the package's
  two steps to the searches recorded for `../srbench_2021_gt/`, whose equations
  `exact_form=False` reproduces. In place of the conditional permutation test
  the replay asks for an HC3 t-statistic above 3.5 on every term, so its R² and
  its `used` are close to a fit's but not always equal to them. Of 2,052
  replayed splits fitted since, 210 of them drawn at random, 4 changed their
  verdict, two to exact and two from it, none of them among the 210.
  `laws_fitted_check.csv.gz` has earlier fits of the 116 Feynman laws at seed
  14423 and noise 0 and 0.1. One recorded verdict is corrected, as in
  `../srbench_2021_gt/`.
- **`junk.csv.gz`**: fits of the same laws with three junk columns, 1,000
  training rows (300 for Strogatz, whose tables have 400 rows), seeds 1 to 3.
- **`real.csv.gz`**: PMLB regression tables with 40 rows or more, at most
  seven inputs and more than ten target values, without the Feynman and
  Strogatz ones, at the default search settings, splits 0-19, with no junk
  columns and with three.
- **`null.csv.gz`**: `run.py null 0-599`.
- **`suite.csv`, `feynman_panel.log`**: `../run_benchmarks.py --suite all
  --methods beamfeat` and `../feynman_panel.py` at 0.11.0's defaults, on an
  idle machine; `docs/benchmarks.md` quotes them.
- **Verdicts**: `run.py` applies SRBench's symbolic rule, and skips its slow
  part only for an equation that does not follow the law on the test rows.
  `check.py` compares it with verdicts archived with `../srbench_2021_gt/`: it
  agrees on all 1,914 exact ones and on 400 of the others.
- **Code**: the records are those of commit 62a203a. The release's input test
  is faster (commit 07a8860) and gave the same result in 6,330 fits of `real`
  and `junk` repeated with it. `junk` was run on it, and `real` repeated on it
  with the same result in all 8,600 fits. The other records are older. That
  commit's last change to the whole equations, a pole margin measured on the
  input, was switched on and off for every split of every record here, in
  `new_laws/` and in `few_inputs/`, and the splits where it matters were fitted
  again; so were the splits of `laws` whose whole equation differs from that of
  the code its older rows were made with. The settings of a split share one
  beam search, which none of the options changes. "default" in the records is
  `exact_form=False`.
- **Rerun**: `../srbench_2021_gt/fetch_data.py` downloads the laws; set
  `PMLB_CACHE` to a folder of PMLB `<name>.tsv.gz` files for `real`.

```bash
python run.py laws 860,4426,5390,14423,15795,16850,21962,23654,28020,29910 0.0,0.001,0.01,0.1
python run.py junk 1,2,3 0.01,0.1,1.0
python run.py real 0-19
python run.py real 0-19 --settings default,round,whole --part steps
python run.py null 0-599
```
