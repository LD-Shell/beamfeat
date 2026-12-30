# SRBench, release by release

**0.11.0 prints SRBench's laws exactly far more often than 0.9.0 and 0.10.0, and is more accurate on 54 of the 122
black-box datasets and less on none.** The change is [`exact_form`](../exact_form/README.md), on by default. Every table
is in [`TABLES.md`](TABLES.md).

| measure | 0.9.0 | 0.10.0 | 0.11.0 |
| :-- | --: | --: | --: |
| exact formulas, no noise, 130 laws at their best setting | 40.0% | 43.3% | **60.5%** |
| exact formulas, 10% noise | 20.8% | 20.3% | **49.9%** |
| R² above 0.999, no noise | 50.0% | 53.8% | **74.9%** |
| R² above 0.999, 10% noise | 49.2% | 52.9% | **64.2%** |
| exact formulas, no noise, default settings, one seed | 26.9% | 26.9% | **60.0%** |
| exact formulas, 10% noise, default settings, one seed | 14.6% | 14.6% | **43.1%** |
| 122 black-box datasets: median R² | 0.537 | 0.537 | **0.761** |
| the 60 of them outside the `fri_c` simulations: median R² | 0.690 | 0.690 | 0.690 |
| 122 black-box datasets: median size, nodes | 56.0 | 55.5 | **39.5** |

The best setting is `max_depth=3`, with fitted sine and cosine from 0.10.0 on; 0.9.0 has none, and was run on one seed
where the other two have ten. 0.11.0's exact formulas are fits'; its R² rates rest in part on replayed fits and lie within about
0.6 points of the fits' ([`PROVENANCE.md`](../exact_form/PROVENANCE.md)).

What the table does not say:

- **The term lists were chosen with these laws in view.** The fair test is
  [246 published laws](../exact_form/new_laws/README.md) that played no part in it: 8.8% to 18.1% exact without noise, and 0.3% to
  6.4% at 10%.
- **The black-box gain is on simulated data, and on fewer than half the datasets.** A dataset gains when its median R² over ten
  splits rises by more than 0.005. 49 of the 54 that gained are the Friedman simulations named `fri_c`; of the 60 others 5 gained:
  two sleep-apnea tables, `690_visualizing_galaxy`, and `225_puma8NH` and `1201_BNG_breastTumor`, which are simulated too. The
  median change over the 122 is zero. Split by split, 383 of 1,220 rose by more than 0.005 and 5 fell by as much.
- **The 122 names are 120 tables**: `197_cpu_act` and `573_cpu_act` are the same file, and `227_cpu_small` and `562_cpu_small`.
- **Tuned as SRBench tunes, little changes.** With six settings chosen by cross-validation on SRBench 2025's 25 datasets,
  the median R² on the 12 black-box ones is 0.679, against 0.671 for both earlier releases, and on the 13 first-principles
  ones it is the same. Two datasets gained more than 0.005 over 0.10.0, `650_fri_c0_500_50` (0.845 to 0.904), a simulation, and
  `1089_USCrime` (0.752 to 0.768, 47 rows), and none fell by as much. A third, `678_visualizing_environmental`, had gained
  in 0.10.0 (0.327 to 0.363).
- **On SRBench 2025's 13 first-principles tables one dataset fell** at the default settings: the median of five splits of
  `first_principles_newton` (30 rows, in SI units) went from 0.993 to 0.953. The forward step and the search
  no longer lose a term to its units, and here keep others. One split fell from 0.996 to −156.5, almost all of it from one of
  its eight test rows, whose masses are outside the training range; `predict` warns of that row. The other 12 medians did not
  move by 0.005.
- **0.10.0's default scores as 0.9.0's**, so its columns differ only where sine and cosine are switched on. The one fit of these
  whose score differs is a split of `first_principles_kepler` with four training rows, on which 0.10.0 counts ties in the
  permutation test that 0.9.0 missed.
- **In the ten-seed rows, part of 0.11.0's come from recorded searches**, not from new fits
  ([`../exact_form/PROVENANCE.md`](../exact_form/PROVENANCE.md)).
- SRBench itself has not run these fits. The data, splits, noise and symbolic rule are its own ([`../srbench_2021_gt/`](../srbench_2021_gt/README.md)).

## Fit time

Median CPU seconds of a fit, the releases taking turns on the same cores; the last column is the geometric mean of the ratios.

| fits | 0.9.0 | 0.10.0 | 0.11.0 | 0.11.0 / 0.9.0 |
| :-- | --: | --: | --: | --: |
| 33 of the laws, default settings | **1.85** | 1.94 | 2.56 | 1.38 |
| the same laws, `max_depth=3` | **4.98** | 5.07 | 5.27 | 1.08 |
| 122 black-box datasets, default settings | **0.38** | 0.39 | 0.44 | 1.20 |

```bash
python run.py gt default,d3 860            # and the other calls in run.py, once per installed release
python timing.py 0.9.0=SRC 0.10.0=SRC 0.11.0=SRC
SRBENCH=<checkout> PANEL=<data> RUNS=<folder> python tuned.py
python report.py
```

`results_<version>.jsonl.gz` has one row a fit. The ten-seed rows of `TABLES.md` come from `../exact_form/results/laws.csv.gz`,
the tuned 0.9.0 from `../srbench_versions/`, and the tuned 0.10.0 and 0.11.0 from `tuned_<version>.csv`. Sizes count the nodes of the printed formula: the tree 0.10.0 and 0.11.0
hold before printing it is longer than 0.9.0's for the same formula.
