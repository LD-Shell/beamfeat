# The extra search on a few of the inputs: tables

Written by `run.py --report`; `README.md` reads them.

| laws | splits | exact, without / with | gained / lost | points (95% interval over laws) | reads a junk column | laws up / down by 0.005 of R² | largest fall | time |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: |
| srbench_junk | 774 | 31.8 / 36.7% | 38 / 0 | +4.9 (2.1 to 8.4) | 25.1 / 22.7% | 18 / 1 | -0.011 (feynman_I_18_14) | 1.12 |
| srbench | 204 | 14.2 / 14.2% | 0 / 0 | +0.0 (0.0 to 0.0) | 0.0 / 0.0% | 1 / 0 | -0.002 (feynman_I_41_16) | 1.18 |
| new_laws_junk | 1182 | 7.2 / 10.3% | 37 / 0 | +3.1 (1.3 to 5.4) | 34.8 / 25.5% | 48 / 3 | -0.360 (Livermore2-Vars2-22) | 1.11 |
| new_laws | 526 | 4.2 / 4.2% | 0 / 0 | +0.0 (0.0 to 0.0) | 0.0 / 0.0% | 14 / 0 | -0.000 (Livermore2-Vars5-10) | 1.10 |

| PMLB tables, 5 to 12 inputs | tables up / down by 0.005 of R² | largest fall | time |
| :-- | --: | --: | --: |
| 59, of which 34 named `fri` | 9 / 0 | 0.000 (1193_BNG_lowbwt) | 1.00 |

The 9 that rose: 225_puma8NH, 564_fried, 593_fri_c1_1000_10, 599_fri_c2_1000_5, 606_fri_c2_1000_10, 608_fri_c3_1000_10, 612_fri_c1_1000_5, 623_fri_c4_1000_10, 628_fri_c3_1000_5.

| 300 replicates, 600 rows | false discovery rate, without | with | whole equation used, with |
| :-- | --: | --: | --: |
| cubic, 5 inputs | 1.0% | 0.9% | 97% |
| cubic, 8 inputs | 1.2% | 1.1% | 97% |
| curved, 5 inputs | 1.6% | 1.5% | 88% |
| curved, 8 inputs | 1.7% | 1.3% | 80% |
| linear, 5 inputs | 1.3% | 1.3% | 0% |
| linear, 8 inputs | 1.3% | 1.2% | 0% |
| none, 5 inputs | 1.0% | 1.0% | 0% |
| none, 8 inputs | 2.0% | 2.0% | 0% |
| skewed, 5 inputs | 2.1% | 2.1% | 0% |
| skewed, 8 inputs | 1.3% | 1.3% | 0% |
| wave, 5 inputs | 0.9% | 1.0% | 97% |
| wave, 8 inputs | 1.2% | 1.2% | 98% |
