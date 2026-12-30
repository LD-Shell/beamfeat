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
that `exact_form=False` had. Here and below a formula is exact by SRBench's
rule, which rounds constants to three decimals: the form is the law's, the
constants agree with it to about that much.

## Exact formulas

SRBench 2021's 130 ground-truth problems, its splits, noise and symbolic rule,
ten seeds, with the setting of [`srbench_2021_gt/`](../srbench_2021_gt/README.md)
(`max_depth=3` and the fitted frequencies):

| noise | `exact_form=False` | whole equation only | `exact_form` |
| --: | --: | --: | --: |
| 0 | 43.3% | 60.5% | 60.5% |
| 0.001 | 42.6% | 57.2% | 57.8% |
| 0.01 | 40.6% | 47.8% | 54.8% |
| 0.1 | 20.3% | 22.4% | 49.9% |

Without noise the gain is the whole equations'. Under noise it is mostly the
rounding's: the search often had the right terms and missed the law by a
slightly wrong constant.

## Junk columns

The same laws, each with three junk columns (permutations of its own inputs)
and 1,000 training rows, three seeds:

| noise | setting | equations that read a junk column | every input of the law and no other | exact |
| --: | :-- | --: | --: | --: |
| 0.01 | `exact_form=False` | 22.1% | 74.6% | 32.6% |
| 0.01 | `exact_form` | 11.5% | 85.9% | 53.6% |
| 0.01 | rounding only, `input_test="equation"` | 2.1% | 91.5% | 41.8% |
| 0.01 | `exact_form`, `input_test="equation"` | 0.5% | 95.6% | 53.8% |
| 0.01 | the same with `parsimony_alpha=0.05` | 0.0% | 94.9% | 53.8% |
| 0.1 | `exact_form=False` | 33.8% | 64.1% | 10.8% |
| 0.1 | `exact_form` | 20.8% | 75.9% | 45.6% |
| 0.1 | rounding only, `input_test="equation"` | 2.3% | 89.2% | 33.1% |
| 0.1 | `exact_form`, `input_test="equation"` | 0.8% | 90.8% | 46.2% |
| 0.1 | the same with `parsimony_alpha=0.05` | 0.0% | 90.5% | 46.4% |
| 1 | `exact_form=False` | 95.4% | 3.1% | 0.0% |
| 1 | `exact_form` | 95.1% | 3.1% | 0.0% |
| 1 | rounding only, `input_test="equation"` | 22.1% | 56.7% | 0.3% |
| 1 | `exact_form`, `input_test="equation"` | 11.8% | 59.7% | 0.3% |
| 1 | the same with `parsimony_alpha=0.05` | 4.1% | 64.1% | 3.8% |

Of these 1,170 splits `exact_form` gained the exact formula in 218 and lost it
in none.

A term such as `x0*junk` is associated with the target through `x0`, so
rejecting the screen's null for it is right; whether the column belongs in it
is the question of the input test. "Reads" goes by the printed formula: a
column that cancels in it counts as well.

## PMLB tables

43 PMLB regression tables with at most seven inputs, 16 of them Friedman
simulations (`fri`), at the default search settings. Better / worse: tables whose mean held-out R² moves by more than
0.005 from that of `exact_form=False`. The rounding rule and the minimum of 50
selection rows were set on splits 0-9; 10-19 were fitted afterwards.

| setting | splits | better / worse | largest fall |
| :-- | --: | --: | --: |
| `exact_form` | 0-19 | 14 / 0 | -0.001 |
| `exact_form` | 10-19 | 11 / 1 | -0.068 |
| rounding only, `input_test="equation"` | 0-19 | 5 / 12 | -17.648 |
| `exact_form`, `input_test="equation"` | 0-19 | 21 / 7 | -17.648 |
| the same with `parsimony_alpha=0.05` | 0-19 | 19 / 14 | -0.798 |

The whole equation was used in 21% of the fits. Of the 14 tables that rose, 9
are Friedman simulations. The rounding alone
moved no table by 0.005, since few of these fits fix every coefficient to
within a tenth. Two of the 43 tables, those on sleep apnea, repeat 25 pairs of
codes over 19 subjects, and rows of every subject are on both sides of a split. The input test can cost accuracy on small tables: a column whose null
it fails to reject takes its terms with it. The fall of 17.6 is one split of
`678_visualizing_environmental` (111 rows), where a test row outside the range
of the training rows is missed by 350; without that split the largest falls are
0.89 on `519_vinnie` (380 rows, two inputs) without the whole equation and 0.17
on `230_machine_cpu` (209 rows) with it. With three junk columns added,
65.1% of the equations read one, 81.2% with `exact_form=False`, and 17.0% with
the input test, which then loses more: 18 tables fell and 18 rose.

## False discoveries

In 600 replicates of each of four designs, all with constant normal noise, the
false discovery rate of the certified set was at most 2.3% with `exact_form`
and 2.8% without it, both on pure noise, at a nominal 10%. A rare outcome or
errors that are skewed where a term is large can break that:
[`../conditional_test/`](../conditional_test/README.md) has a design with 31%.

## Limits

- **The lists were chosen with SRBench's laws in view**, so the first table
  flatters them. Two shapes seen only there, a square root of
  `1 - x**2/y**2` and products of squared sines, were left out; the distance
  `sqrt((a - b)**2 + (c - d)**2)` was kept as ordinary geometry.
- Lists with ratios, logarithms, exponentials, more roots or fourth powers
  added nothing: the search already finds those.
- The lists cover up to seven inputs, and fractions up to four, not counting
  inputs in a power that multiplies the whole law. Only the relevant ones
  count ([`relevant_inputs/`](relevant_inputs/README.md), which replaced
  [`few_inputs/`](few_inputs/README.md)). Beyond that only the constants
  change.
- At 5% noise a fraction whose values vary little can be matched as well by
  another formula, which is then the one printed.

[`PROVENANCE.md`](PROVENANCE.md) says how the records were made.
