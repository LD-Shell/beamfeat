# Fit time and held-out R² per dataset and release

**0.11.0's default fit takes 1.11 times 0.10.0's time over 70 datasets** (geometric mean). It is slower
on tables of few inputs, where it fits whole equations as well (`exact_form`), and faster on wide ones.

| inputs | datasets | 0.11.0's time over 0.10.0's | median change per fit |
| :-- | --: | --: | --: |
| 1 to 4, default search | 24 | 1.34 | +0.09 s |
| 1 to 4, Feynman panel at depth 3 | 12 | 1.05 | +0.03 s |
| 5 to 9 | 12 | 1.10 | +0.04 s |
| 10 to 30 | 13 | 0.98 | -0.03 s |
| 81 to 4,088 | 9 | 0.87 | -0.58 s |

Against 0.4.2, the paper's release, 0.11.0 takes 0.92 times as long over the 67 datasets both can fit in
5 GB, and half as long or less on the wide ones except tecator (0.83). 0.5.0 was the fastest release: the fitted constants
(0.6.0) and the magnitude slots (0.7.0) cost time and raised accuracy.

[`TABLES.md`](TABLES.md) has every dataset: the 25 of the main suite, the nine high-dimensional ones, the
nine of the comparison study, the Feynman panel, and the search-depth and adversarial targets; the held-out
R² of each; and a grid of 100 to 10,000 rows by 2 to 20 inputs.

Each fit is a fresh process on one core, the releases taking turns, and a time is the fastest of three to
six, two for the three largest tables, because other programs shared the machine.

Against 0.10.0, held-out R² rose by more than 0.005 on 5 of the 70 datasets, all simulated, and fell by as much on none. It is the
mean of five splits, from [`../release_comparison/`](../release_comparison/TABLES.md), for the main suite, the Feynman panel and
five of the high-dimensional sets, and one split for the rest.

```bash
python datasets.py /tmp/speed /path/to/large/tables   # writes the training rows of each dataset
python run.py /tmp/speed                              # needs ../release_comparison/venvs/<release>
python report.py
```
