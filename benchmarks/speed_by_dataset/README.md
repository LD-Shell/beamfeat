# Fit time and held-out R² per dataset and release

**0.11.0's default fit takes 1.09 times 0.10.0's time over 70 benchmark configurations** (geometric mean). It is
slower on tables of few inputs, where it fits whole equations as well (`exact_form`), and faster on wide ones.
Sixteen of the 70 search deeper than the default, the Feynman panel and four search-depth targets; over the other 54 it takes 1.11 times.

| inputs | datasets | 0.11.0's time over 0.10.0's | median change per fit |
| :-- | --: | --: | --: |
| 1 to 4, default search | 24 | 1.16 | +0.03 s |
| 1 to 4, Feynman panel at depth 3 | 12 | 1.04 | +0.01 s |
| 5 to 9 | 12 | 1.19 | +0.05 s |
| 10 to 30 | 13 | 1.06 | +0.02 s |
| 81 to 4,088 | 9 | 0.90 | -0.27 s |

Against 0.4.2, the paper's release, 0.11.0 takes 0.90 times as long over the 67 datasets both can fit in
5 GB, and half as long or less on the wide ones except tecator (0.84) and superconduct (0.58). 0.5.0 was the fastest release: the fitted constants
(0.6.0) and the magnitude slots (0.7.0) cost time and raised accuracy.

[`TABLES.md`](TABLES.md) has every dataset: the 25 of the main suite, the nine high-dimensional ones, the
nine of the comparison study, the Feynman panel, and the search-depth and adversarial targets; the held-out
R² of each; and a grid of 100 to 10,000 rows by 2 to 20 inputs.

The largest ratios are on `diamonds` (2.12, 0.4 seconds more), `penguins` (1.66) and `mpg` (1.50). `exact_form=False` leaves the new
steps out.

Each fit is a fresh process on one core, the releases taking turns, and a time is the fastest of three to
six, two for the three largest tables, because other programs shared the machine. 0.11.0 was timed in a
later run, four fits each in turn with 0.10.0 (`pair.csv.gz`); its ratios to the older releases go through 0.10.0.
`concrete`, the one of the 70 that a later fix changed, was timed again on the final code, 14 fits each.

Against 0.10.0, held-out R² rose by 0.005 or more on 6 of the 70, all simulated, and fell by as much on none. It is the
mean of five splits, from [`../release_comparison/`](../release_comparison/TABLES.md), for the main suite, the Feynman panel and
five of the high-dimensional sets, and one split for the rest.

**`input_test="equation"`** prints the same terms as in 0.10.0 when `exact_form=False`, sooner (`input_test.csv`, CPU seconds, the
fastest of three fits in turn on the same core):

| dataset | training rows | 0.10.0 | 0.11.0 |
| :-- | --: | --: | --: |
| California housing | 14,448 | 43.2 | 15.4 |
| Friedman #1 | 10,000 | 5.6 | 3.8 |
| Friedman #1 | 3,000 | 2.1 | 1.5 |

```bash
mkdir -p /tmp/speed                                   # datasets.py reads seaborn's datasets from ../data, which run_benchmarks.py fills
python datasets.py /tmp/speed /path/to/large/tables   # writes the training rows of each dataset
python run.py /tmp/speed                              # needs ../release_comparison/venvs/<release>
python run.py /tmp/speed --repeats 4 --releases 0.10.0,0.11.0 --out pair.csv.gz
python report.py
python input_test.py                                  # input_test.csv
```
