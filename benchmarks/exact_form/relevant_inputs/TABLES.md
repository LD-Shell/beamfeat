# The relevant inputs tried first: tables

Written by `run.py --report`; `README.md` reads them.

| data | fits | right, before / after | gained / lost | points (95% interval) | reads an added column | up / down by 0.005 of R² | largest fall | time |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: |
| second_3, noise 0 | 135 | 45.2% / 48.9% | 5 / 0 | +3.7 (0.0 to 9.6) | 37.8% / 24.4% | 7 / 0 | 0.000 (F1 score) | 0.88 |
| second_3, noise 0.1 | 135 | 29.6% / 36.3% | 11 / 2 | +6.7 (1.5 to 12.6) | 41.5% / 25.9% | 5 / 0 | -0.001 (new infections) | 0.92 |
| second_20, noise 0 | 135 | 18.5% / 42.2% | 32 / 0 | +23.7 (13.3 to 35.6) | 55.6% / 28.1% | 13 / 0 | 0.000 (Larmor radius) | 1.13 |
| second_20, noise 0.1 | 135 | 14.8% / 32.6% | 24 / 0 | +17.8 (8.9 to 27.4) | 55.6% / 25.9% | 13 / 0 | -0.000 (wind power) | 1.14 |
| second_0, noise 0 | 135 | 48.9% / 48.9% | 0 / 0 | +0.0 (0.0 to 0.0) | 0.0% / 0.0% | 0 / 0 | -0.000 (cost of capital) | 0.96 |
| second_0, noise 0.1 | 135 | 35.6% / 36.3% | 1 / 0 | +0.7 (0.0 to 2.2) | 0.0% / 0.0% | 0 / 0 | 0.000 (Coriolis force) | 0.95 |
| srbench_3, noise 0 | 390 | 43.6% / 55.9% | 48 / 0 | +12.3 (7.2 to 17.9) | 17.2% / 7.9% | 24 / 2 | -0.046 (feynman_test_13) | 0.95 |
| srbench_3, noise 0.1 | 390 | 32.8% / 38.7% | 23 / 0 | +5.9 (2.8 to 9.5) | 25.4% / 15.4% | 23 / 1 | -0.081 (feynman_test_13) | 0.96 |
| srbench_0, noise 0 | 390 | 56.2% / 56.2% | 0 / 0 | +0.0 (0.0 to 0.0) | 0.0% / 0.0% | 3 / 2 | -0.095 (feynman_test_9) | 0.98 |
| srbench_0, noise 0.1 | 390 | 39.5% / 39.5% | 0 / 0 | +0.0 (0.0 to 0.0) | 0.0% / 0.0% | 1 / 2 | -0.028 (feynman_test_13) | 0.95 |

| PMLB tables, 2 to 100 inputs | up / down by 0.005 of R² | largest fall | time |
| :-- | --: | --: | --: |
| 105 | 48 / 3 | -0.019 (615_fri_c4_250_10) | 1.15 |

615_fri_c4_250_10 -0.019, 623_fri_c4_1000_10 -0.011, 608_fri_c3_1000_10 -0.007, 606_fri_c2_1000_10 +0.007, 593_fri_c1_1000_10 +0.009, 590_fri_c0_1000_50 +0.011, 1201_BNG_breastTumor +0.012, 628_fri_c3_1000_5 +0.013, 201_pol +0.026, 598_fri_c0_1000_25 +0.029, 556_analcatdata_apnea2 +0.033, 633_fri_c0_500_25 +0.033, 584_fri_c4_500_25 +0.042, 617_fri_c3_500_5 +0.052, 650_fri_c0_500_50 +0.055, 603_fri_c0_250_50 +0.061, 653_fri_c0_250_25 +0.106, 658_fri_c3_250_25 +0.128, 599_fri_c2_1000_5 +0.137, 557_analcatdata_apnea1 +0.158, 626_fri_c2_500_50 +0.162, 612_fri_c1_1000_5 +0.192, 644_fri_c4_250_25 +0.204, 657_fri_c2_250_10 +0.204, 646_fri_c3_500_10 +0.209, 647_fri_c1_250_10 +0.212, 602_fri_c3_250_10 +0.218, 604_fri_c4_500_10 +0.227, 605_fri_c2_250_25 +0.237, 645_fri_c3_500_50 +0.250, 601_fri_c1_250_5 +0.272, 581_fri_c3_500_25 +0.275, 582_fri_c1_500_25 +0.287, 597_fri_c2_500_5 +0.289, 631_fri_c1_500_5 +0.290, 618_fri_c3_1000_50 +0.305, 648_fri_c1_250_50 +0.321, 616_fri_c4_500_50 +0.344, 613_fri_c3_250_5 +0.345, 588_fri_c4_1000_100 +0.348, 592_fri_c4_1000_25 +0.352, 637_fri_c1_500_50 +0.373, 607_fri_c4_1000_50 +0.378, 627_fri_c2_500_10 +0.380, 586_fri_c3_1000_25 +0.418, 589_fri_c2_1000_25 +0.483, 622_fri_c2_1000_50 +0.484, 641_fri_c1_500_10 +0.540, 583_fri_c1_1000_50 +0.549, 620_fri_c1_1000_25 +0.562, 643_fri_c2_500_25 +0.674

| 200 replicates, 600 rows | false discovery rate, before | after |
| :-- | --: | --: |
| cubic, 20 inputs | 0.0% | 0.0% |
| cubic, 3 inputs | 1.3% | 1.3% |
| cubic, 8 inputs | 1.0% | 1.0% |
| curved, 20 inputs | 2.0% | 1.9% |
| curved, 3 inputs | 0.8% | 0.9% |
| curved, 8 inputs | 1.1% | 1.1% |
| linear, 20 inputs | 0.0% | 0.0% |
| linear, 3 inputs | 0.9% | 0.9% |
| linear, 8 inputs | 1.3% | 1.3% |
| none, 20 inputs | 2.5% | 2.5% |
| none, 3 inputs | 1.0% | 1.0% |
| none, 8 inputs | 1.0% | 1.0% |
| skewed, 20 inputs | 0.0% | 0.0% |
| skewed, 3 inputs | 1.2% | 1.2% |
| skewed, 8 inputs | 1.1% | 1.1% |
| wave, 20 inputs | 0.1% | 0.1% |
| wave, 3 inputs | 1.3% | 1.3% |
| wave, 8 inputs | 1.3% | 1.3% |

`second_3`, both noise levels: 16 gained and 2 lost of 270, +5.2 (1.1 to 10.4) points.
Fit time, all 2,685 pairs of fits: a median of 0.99 times that of before.
