# Classification that does not depend on the names of the classes

Up to 0.10.0 the search and the forward step treated class numbers as quantities, so class 2 was twice as far from class 0
as class 1, and naming the classes differently gave another model. 0.11.0 ranks by one 0/1 indicator column per class, the sum of
their squared correlations, and numbers the classes in the order they first appear, for the final logistic fit and for ties as well:
no naming changed an accuracy, a formula or, beyond rounding, a probability.

`run.py` fits each of 90 tables (87 from PMLB, and scikit-learn's iris, wine and digits; 11 of the 87 are regression tables of a few
values, used as classes) on five stratified 70/30 splits, each under three namings of the classes (with two classes, two of the
three are the same, so that one counts twice in its averages), with 0.10.0 (`before`) and
0.11.0 (`after`). `report.py` writes [`TABLES.md`](TABLES.md). Tables are cut to 4,000 rows and to classes of at least ten rows,
which leaves `lymphography`, one of the 37 new tables, two classes; the 25 tables with two classes are a control group chosen beforehand.
The records keep each fit's accuracy, log loss and a digest of its formulas.

| tables | accuracy | log loss | splits whose formulas depend on the names |
| :-- | --: | --: | --: |
| 28 used to choose the method | 72.0 to 73.1% | 0.691 to 0.652 | 133 to 0 of 140 |
| 37 not looked at before | 72.4 to 76.1% | 0.733 to 0.618 | 178 to 0 of 185 |
| 25 of two classes, as a control | 81.5 to 81.5% | 0.383 to 0.383 | 22 to 0 of 125 |

- **On the 37 new tables** accuracy rose by more than a point on 27 and fell by more than a point on 2. The rises are largest with
  many classes: `mfeat_karhunen` 70.2 to 94.0%, `collins` 59.8 to 80.7%, `optdigits` 77.2 to 91.4%.
- **One table lost more than the rule allowed.** The rule set before the new tables were fitted asked that none lose over 3 points;
  `nursery` lost 5.0 (82.2 to 77.2%). Its classes are ordered, and in 0.10.0 the figure ranged from 81.2 to 82.7% with their
  names. The change was made all the same, since a fit that depends on names is wrong whatever its score.
- **Equations are longer**, 25.7 terms where they were 17.2 on the new tables, because a class that lies between two others can now be told apart.
- **Two classes.** The names decided only how exact ties between candidates were broken; no table's accuracy moved by more than 0.2 points.
- **Fit time.** On the 37 new tables, each fitted three times in turn by both versions on the same core, a fit took a median of 0.92
  times as long as in 0.10.0, from 0.55 to 1.78 times. It was slower on 11, most with many classes: 26 for `letter`, the slowest.

```bash
export PMLB_CACHE=...                # PMLB's <name>.tsv.gz files, for the names in tables.txt
python run.py --out before           # with beamfeat 0.10.0 installed
python run.py --out after
python report.py
python timing.py 0.10.0=SRC 0.11.0=SRC   # results/times.csv; SRC holds a release's beamfeat package
```
