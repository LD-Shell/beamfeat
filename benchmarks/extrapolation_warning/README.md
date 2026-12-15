# ExtrapolationWarning on features that divide by an input column

0.8.3 lets an input column be a denominator with only 1% of its range
between zero and its values on the search rows. A feature built that way can
move fast on a new row a little nearer zero than every training row. On tips,
suite split 1, a bill of 3.07, below training bills of 5.75 to 48.33, took
`sqrt(1/(x0))` 0.56 widths beyond its training range. The one-term equation
that `parsimony_alpha=0.05` prints there, `7.04 - 16.93*sqrt(1/(x0))`,
predicted −2.62 for a tip of 1.00, and 0.8.3, which warned only beyond one
width, said nothing. Measured on the bill itself, the row is 0.06 widths
below the training minimum, so a check on the input columns' ranges would
not have flagged it either.

0.8.4, named below, was not released: the warning ships in 0.9.0. 0.9.0
also asks an input column for two mean gaps between its values nearest zero
(`../denominator_gaps/`); on tips, split 1, it gives the same two fits.

## What was measured

`study.py` fits the release comparison's suite (its 24 regression datasets)
and its five high-dimensional datasets on the same five 70/30 splits, at the
default and at `parsimony_alpha=0.05`: 290 fits and 118,660 held-out rows,
on 0.8.3 from PyPI. Fits at these settings are the same on 0.8.4, which
changes only what `predict` warns about. For every held-out row it records
how far each term lies beyond its training range, in widths of that range,
the same for the terms that divide by an input column, how much nearer zero
than every training row such a column comes, and the row's error.

The four rules, and how to choose among them, were fixed in `study.py`
before the fits were run:

- now: a term more than 1 width beyond its range (0.8.3);
- (a) more than 0.5 width, for every term;
- (b) more than 0.5 width for a term that divides by an input column, a
  reciprocal of a column or a quotient with a column as its denominator, and
  more than 1 width for any other;
- (c) a column such a term divides by comes more than a third nearer zero
  than every training row, or a term more than 1 width beyond its range.

A flagged row's error is ordinary when it is at most twice `s`, the fit's
root mean squared error on its held-out rows with every term inside its
training range, and large above three times `s`. The rule chosen flags the
tips row at `parsimony_alpha=0.05` with the fewest flags on rows of ordinary
error.

## Results

`report.py results/fits_0.8.3.jsonl.gz`:

| rule | rows flagged | ordinary error | large error |
| :-- | --: | --: | --: |
| now: 1 width | 6 | 2 | 2 |
| (a) 0.5 width, every term | 15 | 6 | 7 |
| (b) 0.5 width for a term that divides by a column | 13 | 5 | 6 |
| (c) a column a third nearer zero | 11 | 6 | 3 |

No rule flagged a row of the 18 synthetic datasets. All three candidates
flag the tips row at both settings; at the default, whose eight terms
predicted 0.15 for the tip of 1.00, its error is ordinary for that fit.
Rule (b) flags the fewest rows of ordinary error and is the rule 0.8.4
adopts.

Rules (a) and (b) differ on two rows. On California housing, split 2, at
the default, `((x0 * x3) + (x0 - x2))`, which divides by nothing, lies 0.80
widths beyond its range, and the prediction, 17.8 for a target of 5.0, is
off by 20.6 times `s`; (a) flags it and (b) does not. On riboflavin, split 0,
a sum of three channels lies 0.62 widths beyond its range with an ordinary
error; (a) flags it. Rule (c), which looks at the column rather than the
term, missed three rows of large error that (b) flags (California housing
split 0 at the default, and superconduct split 1 at both settings), where
the term leaves its range while the column stays far from zero, and flagged
two superconduct rows whose terms all stayed inside their ranges.

Rerun on 0.9.0 (`results/fits_0.9.0.jsonl.gz`, in the same environment
with 0.9.0 in place of 0.8.3), `report.py` gives the same table.

## Rerun

```bash
cd benchmarks/extrapolation_warning
../release_comparison/venvs/0.8.3/bin/python -I -B study.py --out results/fits_0.8.3.jsonl --workers 6
gzip -9 -n results/fits_0.8.3.jsonl
python -I -B report.py results/fits_0.8.3.jsonl.gz
```

`venvs/0.8.3` is the release comparison's environment for 0.8.3
(`../release_comparison/PROVENANCE.md`). The study took under two minutes on
six workers.
