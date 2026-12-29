# exact_form

**On compact laws of a few inputs `exact_form` prints the exact formula far
more often, above all under noise, and on real tables with few inputs it
rarely changes the fit. It is on by default because it met five conditions
set beforehand on published laws that played no part in its design
([`new_laws/`](new_laws/README.md)).** This folder is the study it was
designed with. Every table is in [`TABLES.md`](TABLES.md).

The setting has two steps. The first fits short fixed lists of terms at once on
the search rows, cuts each down by backward elimination, and tests the terms
of the best one on the selection rows, each given the others. The second gives
each coefficient the simplest value within its error. "Whole equation only"
and "rounding only" below run one step without the other, which the package
does not offer. Of 5,200 splits of the first study, none lost an exact formula
that `exact_form=False` had.

## Exact formulas

SRBench 2021's 130 ground-truth problems, its splits, noise and symbolic rule,
ten seeds, with the setting of [`srbench_2021_gt/`](../srbench_2021_gt/README.md)
(`max_depth=3` and the fitted frequencies):

| noise | `exact_form=False` | whole equation only | `exact_form` |
| --: | --: | --: | --: |
| 0 | 43.3% | 60.5% | 60.5% |
| 0.001 | 42.6% | 57.2% | 57.8% |
| 0.01 | 40.6% | 48.0% | 55.0% |
| 0.1 | 20.3% | 22.5% | 50.4% |

Without noise the gain is the whole equations'. Under noise it is mostly the
rounding's: the search often had the right terms and missed the law by a
slightly wrong constant.

## Junk columns

The same laws, each with three junk columns (permutations of its own inputs)
and 1,000 training rows, three seeds:

| noise | setting | equations that read a junk column | every input of the law and no other | exact |
| --: | :-- | --: | --: | --: |
| 0.01 | `exact_form=False` | 22.1% | 74.6% | 32.6% |
| 0.01 | `exact_form` | 19.5% | 78.7% | 44.6% |
| 0.01 | rounding only, `input_test="equation"` | 2.1% | 91.5% | 41.8% |
| 0.01 | `exact_form`, `input_test="equation"` | 0.8% | 93.8% | 45.1% |
| 0.01 | the same with `parsimony_alpha=0.05` | 0.3% | 92.8% | 45.1% |
| 0.1 | `exact_form=False` | 33.8% | 64.1% | 10.8% |
| 0.1 | `exact_form` | 27.2% | 70.5% | 40.8% |
| 0.1 | rounding only, `input_test="equation"` | 2.3% | 89.2% | 33.1% |
| 0.1 | `exact_form`, `input_test="equation"` | 0.8% | 90.0% | 41.3% |
| 0.1 | the same with `parsimony_alpha=0.05` | 0.0% | 89.0% | 41.5% |
| 1 | `exact_form=False` | 95.4% | 3.1% | 0.0% |
| 1 | `exact_form` | 95.4% | 3.1% | 0.0% |
| 1 | rounding only, `input_test="equation"` | 22.1% | 56.7% | 0.3% |
| 1 | `exact_form`, `input_test="equation"` | 13.6% | 60.8% | 0.3% |
| 1 | the same with `parsimony_alpha=0.05` | 5.4% | 65.1% | 3.6% |

Of these 1,170 splits `exact_form` gained the exact formula in 166 and lost it
in 2, where its whole equation took in a junk column.

The certified terms are true discoveries by the screen's null, since
a term such as `x0*junk` is associated with the target through `x0`; the input
test asks about the column.

## PMLB tables

43 PMLB regression tables with at most seven inputs, 16 of them Friedman
simulations (`fri`), at the default search settings. Better / worse: tables whose mean held-out R² moves by more than
0.005 from that of `exact_form=False`. The rounding rule and the minimum of 50
selection rows were set on splits 0-9; 10-19 were fitted afterwards.

| setting | splits | better / worse | largest fall |
| :-- | --: | --: | --: |
| `exact_form` | 0-19 | 8 / 0 | -0.001 |
| `exact_form` | 10-19 | 5 / 1 | -0.006 |
| rounding only, `input_test="equation"` | 0-19 | 5 / 13 | -0.888 |
| `exact_form`, `input_test="equation"` | 0-19 | 12 / 13 | -0.888 |
| the same with `parsimony_alpha=0.05` | 0-19 | 12 / 19 | -0.887 |

The whole equation was used in about 13% of the fits. The rounding alone
moved no table by 0.005, since few of these fits fix every coefficient to
within a tenth. The input test, with or without `exact_form`, costs accuracy on
small tables, `519_vinnie` (380 rows, two inputs) the most: a column whose null
it fails to reject takes its terms with it. With three junk columns added,
76.0% of the equations read one, 80.9% with `exact_form=False`, and 22.4% with
the input test, which then loses more: 22 tables fell and 10 rose.

## False discoveries

In 600 replicates of each of four designs the false discovery rate of the
certified set was at most 2.3% with `exact_form` and 2.8% without it, both on
pure noise, at a nominal 10%.

## Limits

- **The lists were chosen with SRBench's laws in view**, so the first table
  flatters them. Two shapes seen only there, a square root of
  `1 - x**2/y**2` and products of squared sines, were left out; the distance
  `sqrt((a - b)**2 + (c - d)**2)` was kept as ordinary geometry.
- Lists with ratios, logarithms, exponentials, more roots or fourth powers
  added nothing: the search already finds those.
- The lists cover up to seven inputs, and fractions up to four, not counting
  inputs in a power that multiplies the whole law. With five to twelve inputs
  the leading two to four are also tried on their own
  ([`few_inputs/`](few_inputs/README.md)). Beyond that only the constants
  change.
- At 5% noise a fraction whose values vary little can be matched as well by
  another formula, which is then the one printed.

[`PROVENANCE.md`](PROVENANCE.md) says how the records were made.
