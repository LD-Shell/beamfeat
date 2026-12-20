Misses are counted by the first stage that lost the law: `unproposed` (the depth-1
product the law needs was never proposed), `pruned` (proposed, not kept in the
depth-1 beam), `search` (kept, but the law is not in the search's output), `screen`
(in the output, not passed), `printed` (passed, but the printed equation is not
exact). Means carry their Monte Carlo standard errors.

### The base: beam 50, 500 rows, 10% noise

| law, inputs, p | fits | exact | unproposed | pruned | search | screen | printed | held-out R² (median) | distractor term printed | fit s (median) |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| x0*x1, unif, 1000 | 50 | 0.32 ± 0.07 | 34 | · | · | · | · | -0.0001 | 0.00 ± 0.00 | 6.3 |
| x0*x1*x2, unif, 20 | 50 | 0.76 ± 0.06 | · | 12 | · | · | · | 1.0000 | 0.00 ± 0.00 | 0.2 |
| x0*x1*x2, unif, 100 | 50 | 0.22 ± 0.06 | · | 39 | · | · | · | -0.0006 | 0.00 ± 0.00 | 0.9 |
| x0*x1*x2, unif, 300 | 50 | 0.12 ± 0.05 | · | 44 | · | · | · | -0.0005 | 0.04 ± 0.03 | 3.9 |
| x0*x1*x2, shifted, 20 | 50 | 1.00 ± 0.00 | · | · | · | · | · | 1.0000 | 0.00 ± 0.00 | 0.3 |
| x0*x1*x2, shifted, 100 | 50 | 1.00 ± 0.00 | · | · | · | · | · | 1.0000 | 0.00 ± 0.00 | 1.1 |
| x0*x1*x2, shifted, 300 | 50 | 1.00 ± 0.00 | · | · | · | · | · | 1.0000 | 0.00 ± 0.00 | 4.4 |

### Beam width: 200 against the base's 50 (500 rows, 10% noise)

| law, inputs, p | exact, beam 50 | exact, beam 200 | paired difference | fit s, 50 | fit s, 200 | misses at 200 (unproposed, pruned, search, screen, printed) |
| :-- | --: | --: | --: | --: | --: | :-- |
| x0*x1*x2, unif, 20 | 0.76 ± 0.06 | 0.96 ± 0.03 | 0.20 ± 0.06 | 0.2 | 2.4 | 0, 2, 0, 0, 0 |
| x0*x1*x2, unif, 100 | 0.22 ± 0.06 | 0.40 ± 0.07 | 0.18 ± 0.05 | 0.9 | 3.8 | 0, 30, 0, 0, 0 |

### Noise and rows (beam 50)

| law, inputs, p | exact: 500 rows, 10% | 500 rows, 1% | 2,000 rows, 1% | held-out R² (median), same order | fit s (median), same order |
| :-- | --: | --: | --: | :-- | :-- |

### Every cell

| cell | fits | exact | unproposed | pruned | search | screen | printed | held-out R² (median) | distractor term printed | fit s (median) |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| pair_unif_p1000_n500_e10_b50 | 50 | 0.32 ± 0.07 | 34 | · | · | · | · | -0.0001 | 0.00 ± 0.00 | 6.3 |
| triple_unif_p20_n500_e10_b50 | 50 | 0.76 ± 0.06 | · | 12 | · | · | · | 1.0000 | 0.00 ± 0.00 | 0.2 |
| triple_unif_p20_n500_e10_b200 | 50 | 0.96 ± 0.03 | · | 2 | · | · | · | 1.0000 | 0.00 ± 0.00 | 2.4 |
| triple_unif_p100_n500_e10_b50 | 50 | 0.22 ± 0.06 | · | 39 | · | · | · | -0.0006 | 0.00 ± 0.00 | 0.9 |
| triple_unif_p100_n500_e10_b200 | 50 | 0.40 ± 0.07 | · | 30 | · | · | · | -0.0001 | 0.00 ± 0.00 | 3.8 |
| triple_unif_p300_n500_e10_b50 | 50 | 0.12 ± 0.05 | · | 44 | · | · | · | -0.0005 | 0.04 ± 0.03 | 3.9 |
| triple_shifted_p20_n500_e10_b50 | 50 | 1.00 ± 0.00 | · | · | · | · | · | 1.0000 | 0.00 ± 0.00 | 0.3 |
| triple_shifted_p100_n500_e10_b50 | 50 | 1.00 ± 0.00 | · | · | · | · | · | 1.0000 | 0.00 ± 0.00 | 1.1 |
| triple_shifted_p300_n500_e10_b50 | 50 | 1.00 ± 0.00 | · | · | · | · | · | 1.0000 | 0.00 ± 0.00 | 4.4 |
