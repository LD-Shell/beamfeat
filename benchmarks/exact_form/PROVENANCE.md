# Provenance

`run.py` makes the records and `report.py` writes `TABLES.md` from them.

- **`laws.csv.gz`**: 130 laws, ten seeds, four noise levels. The Strogatz rows
  (`source` = `fitted`) are fits. The Feynman rows (`source` = `replayed`)
  apply the package's two steps to the searches recorded for
  `../srbench_2021_gt/`, whose equations `exact_form=False` reproduces, on
  the same splits. In place of the conditional permutation test the replay asks
  for an HC3 t-statistic above 3.5 on every term.
  `laws_fitted_check.csv.gz` has full fits of the 116 Feynman laws at seed
  14423 and noise 0 and 0.1: they agree with the replay on 231 of 232 splits,
  and their fits with `exact_form=False` equal the recorded one on all 232. One
  recorded verdict is corrected, as in `../srbench_2021_gt/`.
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
- **Code**: `real`, `null` and `new_laws/` were run on the release's code
  (commits f5f1a19 and da44204, which fit alike). `laws` and `junk` are from
  an earlier commit; repeated on da44204, 928 fits of seed 14423 and all 1,300
  fits of junk seed 1 at noise 0.01 and 0.1 gave the same R² and the same
  verdicts. The settings of a split share one beam search, which none of
  the options changes. "default" in the records is `exact_form=False`.
- **Rerun**: `../srbench_2021_gt/fetch_data.py` downloads the laws; set
  `PMLB_CACHE` to a folder of PMLB `<name>.tsv.gz` files for `real`.

```bash
python run.py laws 860,4426,5390,14423,15795,16850,21962,23654,28020,29910 0.0,0.001,0.01,0.1
python run.py junk 1,2,3 0.01,0.1,1.0
python run.py real 0-19
python run.py real 0-19 --settings default,round,whole --part steps
python run.py null 0-599
```
