# The split between search and screen: tables

`report.py` on the records in `../release_comparison/results/` (0.9.0.dev0, 0.8.4's code).

The 50/50 default gives 0.8.4's equation and score on 1430 of 1430 items.

## Calibration designs by signal to noise, every split

Planted and proxy designs together, 8 cells of 50 seeds each: terms printed, conditional FDR (riders) and power (the generating term printed).

| setting | signal to noise | 50/50 | 60/40 | 70/30 | 80/20 |
| :-- | --: | :-- | :-- | :-- | :-- |
| default | 1 | 18.4 terms, 0.723, 0.887 | 21.6 terms, 0.713, 0.897 | 25.4 terms, 0.717, 0.892 | 30.5 terms, 0.728, 0.902 |
| default | 3 | 4.0 terms, 0.425, 1.000 | 5.2 terms, 0.496, 1.000 | 7.1 terms, 0.562, 0.995 | 10.5 terms, 0.654, 1.000 |
| `parsimony_alpha=0.05` | 1 | 1.1 terms, 0.061, 0.870 | 1.1 terms, 0.070, 0.845 | 1.0 terms, 0.135, 0.743 | 1.0 terms, 0.180, 0.640 |
| `parsimony_alpha=0.05` | 3 | 1.1 terms, 0.020, 1.000 | 1.1 terms, 0.021, 1.000 | 1.1 terms, 0.019, 0.995 | 1.0 terms, 0.015, 1.000 |

## 60/40 (`selection_holdout=0.4`) against 50/50

#### Calibration designs, 60/40, default

Paired over the 50 seeds of a cell; changes are the split minus 50/50, ± their standard error.

| cell | terms | FDR marginal | change | FDR conditional | change | power | change | held-out R² change |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: |
| null_n1000_p20 | 0.0 → 0.0 | 0.000 | +0.000 ± 0.000 | 0.000 | +0.000 ± 0.000 | — | — | +0.0000 ± 0.0000 |
| null_n1000_p5 | 0.2 → 0.1 | 0.020 | -0.020 ± 0.020 | 0.020 | -0.020 ± 0.020 | — | — | +0.0000 ± 0.0000 |
| null_n300_p20 | 0.0 → 0.0 | 0.000 | +0.000 ± 0.000 | 0.000 | +0.000 ± 0.000 | — | — | +0.0000 ± 0.0000 |
| null_n300_p5 | 0.0 → 0.0 | 0.000 | +0.000 ± 0.000 | 0.000 | +0.000 ± 0.000 | — | — | +0.0000 ± 0.0000 |
| planted_snr1_n1000_k20 | 11.6 → 13.4 | 0.000 | +0.000 ± 0.000 | 0.730 | -0.020 ± 0.017 | 1.000 | +0.000 ± 0.000 | +0.0003 ± 0.0006 |
| planted_snr1_n1000_k5 | 8.3 → 9.4 | 0.000 | +0.000 ± 0.000 | 0.606 | -0.031 ± 0.024 | 1.000 | +0.000 ± 0.000 | -0.0001 ± 0.0004 |
| planted_snr1_n300_k20 | 27.9 → 32.0 | 0.000 | +0.000 ± 0.000 | 0.758 | -0.021 ± 0.012 | 0.900 | +0.120 ± 0.068 | +0.0019 ± 0.0011 |
| planted_snr1_n300_k5 | 24.9 → 31.5 | 0.000 | +0.000 ± 0.000 | 0.686 | +0.017 ± 0.013 | 0.780 | +0.000 ± 0.070 | +0.0020 ± 0.0010 |
| planted_snr3_n1000_k20 | 1.8 → 2.4 | 0.000 | +0.000 ± 0.000 | 0.386 | +0.107 ± 0.043 | 1.000 | +0.000 ± 0.000 | -0.0000 ± 0.0001 |
| planted_snr3_n1000_k5 | 1.6 → 2.0 | 0.000 | +0.000 ± 0.000 | 0.280 | +0.074 ± 0.032 | 1.000 | +0.000 ± 0.000 | -0.0001 ± 0.0000 |
| planted_snr3_n300_k20 | 7.7 → 10.2 | 0.000 | +0.000 ± 0.000 | 0.656 | -0.006 ± 0.023 | 1.000 | +0.000 ± 0.000 | -0.0001 ± 0.0004 |
| planted_snr3_n300_k5 | 4.5 → 6.4 | 0.000 | +0.000 ± 0.000 | 0.583 | +0.043 ± 0.038 | 1.000 | +0.000 ± 0.000 | -0.0004 ± 0.0003 |
| proxy_snr1_n1000_k20 | 11.2 → 12.8 | 0.000 | +0.000 ± 0.000 | 0.733 | -0.007 ± 0.017 | 1.000 | +0.000 ± 0.000 | +0.0008 ± 0.0005 |
| proxy_snr1_n1000_k5 | 8.3 → 9.5 | 0.000 | +0.000 ± 0.000 | 0.643 | -0.008 ± 0.023 | 1.000 | +0.020 ± 0.020 | +0.0004 ± 0.0004 |
| proxy_snr1_n300_k20 | 28.0 → 32.1 | 0.000 | +0.000 ± 0.000 | 0.799 | -0.012 ± 0.011 | 0.840 | -0.020 ± 0.073 | +0.0023 ± 0.0010 |
| proxy_snr1_n300_k5 | 27.3 → 32.4 | 0.001 | +0.001 ± 0.001 | 0.747 | -0.001 ± 0.014 | 0.660 | -0.040 ± 0.070 | +0.0033 ± 0.0013 |
| proxy_snr3_n1000_k20 | 1.9 → 2.2 | 0.000 | +0.000 ± 0.000 | 0.378 | +0.083 ± 0.040 | 1.000 | +0.000 ± 0.000 | -0.0000 ± 0.0001 |
| proxy_snr3_n1000_k5 | 1.6 → 2.1 | 0.000 | +0.000 ± 0.000 | 0.344 | +0.137 ± 0.033 | 1.000 | +0.000 ± 0.000 | -0.0001 ± 0.0001 |
| proxy_snr3_n300_k20 | 7.7 → 9.8 | 0.000 | +0.000 ± 0.000 | 0.710 | +0.049 ± 0.028 | 1.000 | +0.000 ± 0.000 | -0.0005 ± 0.0004 |
| proxy_snr3_n300_k5 | 5.0 → 6.8 | 0.000 | +0.000 ± 0.000 | 0.631 | +0.081 ± 0.031 | 1.000 | +0.000 ± 0.000 | -0.0003 ± 0.0003 |

Global null, fits printing any term: 2 of 200 at 50/50, 1 of 200 at this split.

#### Real datasets, 60/40, default

Mean held-out score over the 5 splits (accuracy for breast_cancer); terms printed in brackets.

| dataset | 50/50 | this split | change |
| :-- | --: | --: | --: |
| diabetes | 0.433 (6.6) | 0.425 (7.0) | -0.0078 |
| breast_cancer | 0.975 (24.4) | 0.972 (22.0) | -0.0035 |
| mpg | 0.868 (9.4) | 0.869 (14.4) | +0.0010 |
| diamonds | 0.852 (3.4) | 0.851 (5.0) | -0.0014 |
| penguins | 0.803 (7.8) | 0.807 (11.0) | +0.0042 |
| tips | 0.470 (11.8) | 0.457 (12.4) | -0.0128 |
| california_housing | 0.686 (19.6) | 0.677 (18.2) | -0.0089 |
| communities | 0.646 (11.0) | 0.647 (14.6) | +0.0015 |
| superconduct | 0.746 (17.4) | 0.741 (16.2) | -0.0044 |
| tecator | 0.992 (3.0) | 0.989 (3.2) | -0.0025 |
| eyedata | 0.321 (30.6) | 0.504 (22.4) | +0.1825 |
| riboflavin | 0.513 (18.2) | 0.516 (14.8) | +0.0033 |

Better / same / worse by more than 0.005: 1 / 8 / 3. Mean terms printed: 13.6 → 13.4.

#### The other studies, 60/40, default

- Synthetic suite (90 fits): held-out score -0.0001 ± 0.0010; recovered 1.000 → 1.000; false-feature rate 0.000 → 0.000.
- Stress laws (180 fits): exact 180 → 179; fits with a distractor-only term 0 → 0.
- Feynman laws (60 fits): solved 50 → 50; exact form 40 → 40.
- Junk columns (40 fits): equations with a junk column 27 → 29.

#### Calibration designs, 60/40, `parsimony_alpha=0.05`

Paired over the 50 seeds of a cell; changes are the split minus 50/50, ± their standard error.

| cell | terms | FDR marginal | change | FDR conditional | change | power | change | held-out R² change |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: |
| null_n1000_p20 | 0.0 → 0.0 | 0.000 | +0.000 ± 0.000 | 0.000 | +0.000 ± 0.000 | — | — | +0.0000 ± 0.0000 |
| null_n1000_p5 | 0.0 → 0.0 | 0.020 | -0.020 ± 0.020 | 0.020 | -0.020 ± 0.020 | — | — | +0.0001 ± 0.0001 |
| null_n300_p20 | 0.0 → 0.0 | 0.000 | +0.000 ± 0.000 | 0.000 | +0.000 ± 0.000 | — | — | +0.0000 ± 0.0000 |
| null_n300_p5 | 0.0 → 0.0 | 0.000 | +0.000 ± 0.000 | 0.000 | +0.000 ± 0.000 | — | — | +0.0000 ± 0.0000 |
| planted_snr1_n1000_k20 | 1.0 → 1.0 | 0.000 | +0.000 ± 0.000 | 0.020 | +0.010 ± 0.010 | 1.000 | +0.000 ± 0.000 | -0.0000 ± 0.0000 |
| planted_snr1_n1000_k5 | 1.1 → 1.1 | 0.000 | +0.000 ± 0.000 | 0.040 | +0.010 ± 0.017 | 1.000 | +0.000 ± 0.000 | -0.0001 ± 0.0002 |
| planted_snr1_n300_k20 | 1.1 → 1.0 | 0.000 | +0.000 ± 0.000 | 0.050 | -0.030 ± 0.036 | 0.820 | +0.060 ± 0.072 | -0.0019 ± 0.0049 |
| planted_snr1_n300_k5 | 1.1 → 1.1 | 0.000 | +0.000 ± 0.000 | 0.140 | +0.080 ± 0.052 | 0.640 | -0.100 ± 0.071 | -0.0106 ± 0.0048 |
| planted_snr3_n1000_k20 | 1.0 → 1.0 | 0.000 | +0.000 ± 0.000 | 0.020 | +0.000 ± 0.000 | 1.000 | +0.000 ± 0.000 | +0.0000 ± 0.0000 |
| planted_snr3_n1000_k5 | 1.1 → 1.1 | 0.000 | +0.000 ± 0.000 | 0.040 | +0.000 ± 0.020 | 1.000 | +0.000 ± 0.000 | -0.0000 ± 0.0000 |
| planted_snr3_n300_k20 | 1.0 → 1.0 | 0.000 | +0.000 ± 0.000 | 0.010 | +0.010 ± 0.010 | 1.000 | +0.000 ± 0.000 | +0.0000 ± 0.0000 |
| planted_snr3_n300_k5 | 1.1 → 1.1 | 0.000 | +0.000 ± 0.000 | 0.010 | -0.020 ± 0.020 | 1.000 | +0.000 ± 0.000 | +0.0000 ± 0.0001 |
| proxy_snr1_n1000_k20 | 1.0 → 1.1 | 0.000 | +0.000 ± 0.000 | 0.030 | +0.020 ± 0.014 | 1.000 | +0.000 ± 0.000 | +0.0000 ± 0.0000 |
| proxy_snr1_n1000_k5 | 1.1 → 1.1 | 0.000 | +0.000 ± 0.000 | 0.040 | -0.010 ± 0.027 | 1.000 | +0.020 ± 0.020 | -0.0000 ± 0.0002 |
| proxy_snr1_n300_k20 | 1.0 → 1.0 | 0.000 | +0.000 ± 0.000 | 0.030 | -0.050 ± 0.043 | 0.760 | -0.040 ± 0.075 | -0.0053 ± 0.0055 |
| proxy_snr1_n300_k5 | 1.1 → 1.0 | 0.000 | +0.000 ± 0.000 | 0.210 | +0.040 ± 0.059 | 0.540 | -0.140 ± 0.070 | -0.0129 ± 0.0045 |
| proxy_snr3_n1000_k20 | 1.0 → 1.1 | 0.000 | +0.000 ± 0.000 | 0.040 | +0.020 ± 0.014 | 1.000 | +0.000 ± 0.000 | -0.0000 ± 0.0000 |
| proxy_snr3_n1000_k5 | 1.1 → 1.1 | 0.000 | +0.000 ± 0.000 | 0.030 | +0.010 ± 0.017 | 1.000 | +0.000 ± 0.000 | -0.0000 ± 0.0000 |
| proxy_snr3_n300_k20 | 1.0 → 1.0 | 0.000 | +0.000 ± 0.000 | 0.010 | +0.010 ± 0.010 | 1.000 | +0.000 ± 0.000 | -0.0000 ± 0.0000 |
| proxy_snr3_n300_k5 | 1.1 → 1.1 | 0.000 | +0.000 ± 0.000 | 0.010 | -0.020 ± 0.014 | 1.000 | +0.000 ± 0.000 | +0.0000 ± 0.0000 |

Global null, fits printing any term: 2 of 200 at 50/50, 1 of 200 at this split.

#### Real datasets, 60/40, `parsimony_alpha=0.05`

Mean held-out score over the 5 splits (accuracy for breast_cancer); terms printed in brackets.

| dataset | 50/50 | this split | change |
| :-- | --: | --: | --: |
| diabetes | 0.381 (1.4) | 0.378 (1.2) | -0.0032 |
| breast_cancer | 0.960 (3.4) | 0.959 (2.2) | -0.0012 |
| mpg | 0.858 (1.6) | 0.861 (1.4) | +0.0032 |
| diamonds | 0.851 (1.0) | 0.851 (2.0) | +0.0001 |
| penguins | 0.768 (1.4) | 0.756 (1.2) | -0.0125 |
| tips | 0.405 (1.0) | 0.362 (1.0) | -0.0432 |
| california_housing | 0.675 (13.4) | 0.666 (10.4) | -0.0085 |
| communities | 0.630 (2.4) | 0.628 (2.4) | -0.0027 |
| superconduct | 0.737 (12.4) | 0.729 (8.8) | -0.0077 |
| tecator | 0.991 (2.2) | 0.988 (2.2) | -0.0027 |
| eyedata | 0.330 (1.0) | 0.369 (1.0) | +0.0395 |
| riboflavin | 0.478 (1.0) | 0.305 (1.0) | -0.1731 |

Better / same / worse by more than 0.005: 1 / 6 / 5. Mean terms printed: 3.5 → 2.9.

#### The other studies, 60/40, `parsimony_alpha=0.05`

- Synthetic suite (90 fits): held-out score -0.0004 ± 0.0009; recovered 1.000 → 1.000; false-feature rate 0.000 → 0.000.
- Stress laws (180 fits): exact 180 → 179; fits with a distractor-only term 0 → 0.
- Feynman laws (60 fits): solved 50 → 50; exact form 40 → 40.
- Junk columns (40 fits): equations with a junk column 6 → 3.

## 70/30 (`selection_holdout=0.3`) against 50/50

#### Calibration designs, 70/30, default

Paired over the 50 seeds of a cell; changes are the split minus 50/50, ± their standard error.

| cell | terms | FDR marginal | change | FDR conditional | change | power | change | held-out R² change |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: |
| null_n1000_p20 | 0.0 → 0.0 | 0.000 | +0.000 ± 0.000 | 0.000 | +0.000 ± 0.000 | — | — | +0.0000 ± 0.0000 |
| null_n1000_p5 | 0.2 → 0.0 | 0.000 | -0.040 ± 0.028 | 0.000 | -0.040 ± 0.028 | — | — | +0.0002 ± 0.0002 |
| null_n300_p20 | 0.0 → 0.0 | 0.000 | +0.000 ± 0.000 | 0.000 | +0.000 ± 0.000 | — | — | +0.0000 ± 0.0000 |
| null_n300_p5 | 0.0 → 0.0 | 0.000 | +0.000 ± 0.000 | 0.000 | +0.000 ± 0.000 | — | — | +0.0000 ± 0.0000 |
| planted_snr1_n1000_k20 | 11.6 → 17.4 | 0.000 | +0.000 ± 0.000 | 0.733 | -0.017 ± 0.020 | 1.000 | +0.000 ± 0.000 | -0.0006 ± 0.0007 |
| planted_snr1_n1000_k5 | 8.3 → 13.7 | 0.000 | +0.000 ± 0.000 | 0.612 | -0.024 ± 0.031 | 0.980 | -0.020 ± 0.020 | -0.0009 ± 0.0005 |
| planted_snr1_n300_k20 | 27.9 → 36.9 | 0.000 | +0.000 ± 0.000 | 0.766 | -0.013 ± 0.012 | 0.780 | +0.000 ± 0.086 | +0.0050 ± 0.0010 |
| planted_snr1_n300_k5 | 24.9 → 34.8 | 0.000 | +0.000 ± 0.000 | 0.668 | -0.001 ± 0.016 | 0.820 | +0.040 ± 0.075 | +0.0022 ± 0.0010 |
| planted_snr3_n1000_k20 | 1.8 → 3.4 | 0.000 | +0.000 ± 0.000 | 0.499 | +0.220 ± 0.044 | 1.000 | +0.000 ± 0.000 | -0.0002 ± 0.0001 |
| planted_snr3_n1000_k5 | 1.6 → 2.6 | 0.000 | +0.000 ± 0.000 | 0.330 | +0.123 ± 0.031 | 1.000 | +0.000 ± 0.000 | -0.0001 ± 0.0001 |
| planted_snr3_n300_k20 | 7.7 → 13.1 | 0.000 | +0.000 ± 0.000 | 0.749 | +0.087 ± 0.020 | 0.980 | -0.020 ± 0.020 | -0.0014 ± 0.0006 |
| planted_snr3_n300_k5 | 4.5 → 9.2 | 0.000 | +0.000 ± 0.000 | 0.613 | +0.072 ± 0.042 | 1.000 | +0.000 ± 0.000 | -0.0006 ± 0.0004 |
| proxy_snr1_n1000_k20 | 11.2 → 16.9 | 0.000 | +0.000 ± 0.000 | 0.746 | +0.006 ± 0.020 | 0.980 | -0.020 ± 0.020 | +0.0004 ± 0.0007 |
| proxy_snr1_n1000_k5 | 8.3 → 12.3 | 0.000 | +0.000 ± 0.000 | 0.690 | +0.038 ± 0.025 | 0.980 | +0.000 ± 0.029 | +0.0003 ± 0.0005 |
| proxy_snr1_n300_k20 | 28.0 → 35.9 | 0.000 | +0.000 ± 0.000 | 0.781 | -0.030 ± 0.013 | 0.800 | -0.060 ± 0.083 | +0.0025 ± 0.0023 |
| proxy_snr1_n300_k5 | 27.3 → 35.1 | 0.000 | +0.000 ± 0.000 | 0.738 | -0.010 ± 0.012 | 0.800 | +0.100 ± 0.065 | +0.0031 ± 0.0015 |
| proxy_snr3_n1000_k20 | 1.9 → 3.4 | 0.000 | +0.000 ± 0.000 | 0.520 | +0.226 ± 0.046 | 1.000 | +0.000 ± 0.000 | -0.0002 ± 0.0001 |
| proxy_snr3_n1000_k5 | 1.6 → 2.6 | 0.000 | +0.000 ± 0.000 | 0.396 | +0.190 ± 0.036 | 1.000 | +0.000 ± 0.000 | -0.0002 ± 0.0001 |
| proxy_snr3_n300_k20 | 7.7 → 12.8 | 0.000 | +0.000 ± 0.000 | 0.753 | +0.092 ± 0.020 | 0.980 | -0.020 ± 0.020 | -0.0012 ± 0.0005 |
| proxy_snr3_n300_k5 | 5.0 → 9.3 | 0.000 | +0.000 ± 0.000 | 0.635 | +0.085 ± 0.029 | 1.000 | +0.000 ± 0.000 | -0.0006 ± 0.0004 |

Global null, fits printing any term: 2 of 200 at 50/50, 0 of 200 at this split.

#### Real datasets, 70/30, default

Mean held-out score over the 5 splits (accuracy for breast_cancer); terms printed in brackets.

| dataset | 50/50 | this split | change |
| :-- | --: | --: | --: |
| diabetes | 0.433 (6.6) | 0.423 (8.0) | -0.0098 |
| breast_cancer | 0.975 (24.4) | 0.967 (27.8) | -0.0082 |
| mpg | 0.868 (9.4) | 0.867 (12.4) | -0.0002 |
| diamonds | 0.852 (3.4) | 0.855 (4.4) | +0.0030 |
| penguins | 0.803 (7.8) | 0.803 (9.6) | -0.0004 |
| tips | 0.470 (11.8) | 0.464 (12.0) | -0.0062 |
| california_housing | 0.686 (19.6) | 0.674 (14.0) | -0.0121 |
| communities | 0.646 (11.0) | 0.652 (19.6) | +0.0055 |
| superconduct | 0.746 (17.4) | 0.739 (17.2) | -0.0062 |
| tecator | 0.992 (3.0) | 0.987 (3.2) | -0.0052 |
| eyedata | 0.321 (30.6) | 0.479 (19.8) | +0.1577 |
| riboflavin | 0.513 (18.2) | 0.311 (7.8) | -0.2020 |

Better / same / worse by more than 0.005: 2 / 3 / 7. Mean terms printed: 13.6 → 13.0.

#### The other studies, 70/30, default

- Synthetic suite (90 fits): held-out score +0.0002 ± 0.0007; recovered 1.000 → 1.000; false-feature rate 0.000 → 0.000.
- Stress laws (180 fits): exact 180 → 177; fits with a distractor-only term 0 → 0.
- Feynman laws (60 fits): solved 50 → 50; exact form 40 → 40.
- Junk columns (40 fits): equations with a junk column 27 → 35.

#### Calibration designs, 70/30, `parsimony_alpha=0.05`

Paired over the 50 seeds of a cell; changes are the split minus 50/50, ± their standard error.

| cell | terms | FDR marginal | change | FDR conditional | change | power | change | held-out R² change |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: |
| null_n1000_p20 | 0.0 → 0.0 | 0.000 | +0.000 ± 0.000 | 0.000 | +0.000 ± 0.000 | — | — | +0.0000 ± 0.0000 |
| null_n1000_p5 | 0.0 → 0.0 | 0.000 | -0.040 ± 0.028 | 0.000 | -0.040 ± 0.028 | — | — | +0.0004 ± 0.0004 |
| null_n300_p20 | 0.0 → 0.0 | 0.000 | +0.000 ± 0.000 | 0.000 | +0.000 ± 0.000 | — | — | +0.0000 ± 0.0000 |
| null_n300_p5 | 0.0 → 0.0 | 0.000 | +0.000 ± 0.000 | 0.000 | +0.000 ± 0.000 | — | — | +0.0000 ± 0.0000 |
| planted_snr1_n1000_k20 | 1.0 → 1.1 | 0.000 | +0.000 ± 0.000 | 0.030 | +0.020 ± 0.014 | 0.980 | -0.020 ± 0.020 | -0.0010 ± 0.0010 |
| planted_snr1_n1000_k5 | 1.1 → 1.0 | 0.000 | +0.000 ± 0.000 | 0.010 | -0.020 ± 0.020 | 0.980 | -0.020 ± 0.020 | +0.0000 ± 0.0003 |
| planted_snr1_n300_k20 | 1.1 → 1.0 | 0.000 | +0.000 ± 0.000 | 0.240 | +0.160 ± 0.060 | 0.540 | -0.220 ± 0.082 | -0.0244 ± 0.0059 |
| planted_snr1_n300_k5 | 1.1 → 1.0 | 0.000 | +0.000 ± 0.000 | 0.220 | +0.160 ± 0.065 | 0.520 | -0.220 ± 0.082 | -0.0234 ± 0.0061 |
| planted_snr3_n1000_k20 | 1.0 → 1.1 | 0.000 | +0.000 ± 0.000 | 0.030 | +0.010 ± 0.010 | 1.000 | +0.000 ± 0.000 | -0.0000 ± 0.0000 |
| planted_snr3_n1000_k5 | 1.1 → 1.1 | 0.000 | +0.000 ± 0.000 | 0.020 | -0.020 ± 0.025 | 1.000 | +0.000 ± 0.000 | +0.0000 ± 0.0000 |
| planted_snr3_n300_k20 | 1.0 → 1.0 | 0.000 | +0.000 ± 0.000 | 0.000 | +0.000 ± 0.000 | 0.980 | -0.020 ± 0.020 | -0.0009 ± 0.0009 |
| planted_snr3_n300_k5 | 1.1 → 1.1 | 0.000 | +0.000 ± 0.000 | 0.020 | -0.010 ± 0.017 | 1.000 | +0.000 ± 0.000 | +0.0000 ± 0.0000 |
| proxy_snr1_n1000_k20 | 1.0 → 1.1 | 0.000 | +0.000 ± 0.000 | 0.040 | +0.030 ± 0.017 | 0.980 | -0.020 ± 0.020 | -0.0010 ± 0.0010 |
| proxy_snr1_n1000_k5 | 1.1 → 1.0 | 0.000 | +0.000 ± 0.000 | 0.000 | -0.050 ± 0.026 | 0.980 | +0.000 ± 0.029 | +0.0000 ± 0.0003 |
| proxy_snr1_n300_k20 | 1.0 → 1.0 | 0.000 | +0.000 ± 0.000 | 0.220 | +0.140 ± 0.055 | 0.520 | -0.280 ± 0.091 | -0.0255 ± 0.0062 |
| proxy_snr1_n300_k5 | 1.1 → 1.0 | 0.000 | +0.000 ± 0.000 | 0.320 | +0.150 ± 0.061 | 0.440 | -0.240 ± 0.067 | -0.0299 ± 0.0059 |
| proxy_snr3_n1000_k20 | 1.0 → 1.1 | 0.000 | +0.000 ± 0.000 | 0.050 | +0.030 ± 0.017 | 1.000 | +0.000 ± 0.000 | -0.0000 ± 0.0000 |
| proxy_snr3_n1000_k5 | 1.1 → 1.1 | 0.000 | +0.000 ± 0.000 | 0.020 | +0.000 ± 0.014 | 1.000 | +0.000 ± 0.000 | -0.0000 ± 0.0000 |
| proxy_snr3_n300_k20 | 1.0 → 1.0 | 0.000 | +0.000 ± 0.000 | 0.000 | +0.000 ± 0.000 | 0.980 | -0.020 ± 0.020 | -0.0009 ± 0.0009 |
| proxy_snr3_n300_k5 | 1.1 → 1.0 | 0.000 | +0.000 ± 0.000 | 0.010 | -0.020 ± 0.020 | 1.000 | +0.000 ± 0.000 | +0.0001 ± 0.0000 |

Global null, fits printing any term: 2 of 200 at 50/50, 0 of 200 at this split.

#### Real datasets, 70/30, `parsimony_alpha=0.05`

Mean held-out score over the 5 splits (accuracy for breast_cancer); terms printed in brackets.

| dataset | 50/50 | this split | change |
| :-- | --: | --: | --: |
| diabetes | 0.381 (1.4) | 0.389 (1.4) | +0.0078 |
| breast_cancer | 0.960 (3.4) | 0.958 (2.4) | -0.0023 |
| mpg | 0.858 (1.6) | 0.858 (1.2) | +0.0008 |
| diamonds | 0.851 (1.0) | 0.850 (1.0) | -0.0007 |
| penguins | 0.768 (1.4) | 0.768 (1.2) | -0.0009 |
| tips | 0.405 (1.0) | 0.407 (1.0) | +0.0025 |
| california_housing | 0.675 (13.4) | 0.662 (10.6) | -0.0126 |
| communities | 0.630 (2.4) | 0.623 (2.2) | -0.0073 |
| superconduct | 0.737 (12.4) | 0.715 (5.8) | -0.0219 |
| tecator | 0.991 (2.2) | 0.985 (1.8) | -0.0055 |
| eyedata | 0.330 (1.0) | 0.421 (1.0) | +0.0908 |
| riboflavin | 0.478 (1.0) | 0.101 (0.8) | -0.3764 |

Better / same / worse by more than 0.005: 2 / 5 / 5. Mean terms printed: 3.5 → 2.5.

#### The other studies, 70/30, `parsimony_alpha=0.05`

- Synthetic suite (90 fits): held-out score -0.0000 ± 0.0010; recovered 1.000 → 1.000; false-feature rate 0.000 → 0.000.
- Stress laws (180 fits): exact 180 → 177; fits with a distractor-only term 0 → 0.
- Feynman laws (60 fits): solved 50 → 50; exact form 40 → 40.
- Junk columns (40 fits): equations with a junk column 6 → 3.

## 80/20 (`selection_holdout=0.2`) against 50/50

#### Calibration designs, 80/20, default

Paired over the 50 seeds of a cell; changes are the split minus 50/50, ± their standard error.

| cell | terms | FDR marginal | change | FDR conditional | change | power | change | held-out R² change |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: |
| null_n1000_p20 | 0.0 → 0.0 | 0.020 | +0.020 ± 0.020 | 0.020 | +0.020 ± 0.020 | — | — | -0.0000 ± 0.0000 |
| null_n1000_p5 | 0.2 → 0.3 | 0.020 | -0.020 ± 0.035 | 0.020 | -0.020 ± 0.035 | — | — | +0.0003 ± 0.0002 |
| null_n300_p20 | 0.0 → 0.0 | 0.000 | +0.000 ± 0.000 | 0.000 | +0.000 ± 0.000 | — | — | +0.0000 ± 0.0000 |
| null_n300_p5 | 0.0 → 0.0 | 0.000 | +0.000 ± 0.000 | 0.000 | +0.000 ± 0.000 | — | — | +0.0000 ± 0.0000 |
| planted_snr1_n1000_k20 | 11.6 → 21.1 | 0.000 | +0.000 ± 0.000 | 0.730 | -0.020 ± 0.021 | 0.980 | -0.020 ± 0.020 | +0.0010 ± 0.0007 |
| planted_snr1_n1000_k5 | 8.3 → 21.9 | 0.000 | +0.000 ± 0.000 | 0.647 | +0.011 ± 0.024 | 0.960 | -0.040 ± 0.028 | -0.0001 ± 0.0005 |
| planted_snr1_n300_k20 | 27.9 → 39.6 | 0.000 | +0.000 ± 0.000 | 0.770 | -0.009 ± 0.011 | 0.840 | +0.060 ± 0.072 | +0.0050 ± 0.0012 |
| planted_snr1_n300_k5 | 24.9 → 39.8 | 0.000 | +0.000 ± 0.000 | 0.675 | +0.007 ± 0.013 | 0.860 | +0.080 ± 0.075 | +0.0024 ± 0.0011 |
| planted_snr3_n1000_k20 | 1.8 → 5.5 | 0.000 | +0.000 ± 0.000 | 0.675 | +0.395 ± 0.042 | 1.000 | +0.000 ± 0.000 | -0.0004 ± 0.0001 |
| planted_snr3_n1000_k5 | 1.6 → 3.7 | 0.000 | +0.000 ± 0.000 | 0.519 | +0.312 ± 0.043 | 1.000 | +0.000 ± 0.000 | -0.0002 ± 0.0001 |
| planted_snr3_n300_k20 | 7.7 → 17.9 | 0.000 | +0.000 ± 0.000 | 0.752 | +0.090 ± 0.021 | 1.000 | +0.000 ± 0.000 | -0.0019 ± 0.0004 |
| planted_snr3_n300_k5 | 4.5 → 14.2 | 0.000 | +0.000 ± 0.000 | 0.654 | +0.114 ± 0.039 | 1.000 | +0.000 ± 0.000 | -0.0015 ± 0.0004 |
| proxy_snr1_n1000_k20 | 11.2 → 21.6 | 0.000 | +0.000 ± 0.000 | 0.758 | +0.018 ± 0.019 | 0.960 | -0.040 ± 0.028 | +0.0006 ± 0.0007 |
| proxy_snr1_n1000_k5 | 8.3 → 19.2 | 0.000 | +0.000 ± 0.000 | 0.704 | +0.052 ± 0.026 | 0.960 | -0.020 ± 0.035 | -0.0001 ± 0.0006 |
| proxy_snr1_n300_k20 | 28.0 → 40.4 | 0.000 | +0.000 ± 0.000 | 0.801 | -0.010 ± 0.012 | 0.800 | -0.060 ± 0.083 | +0.0049 ± 0.0013 |
| proxy_snr1_n300_k5 | 27.3 → 40.2 | 0.000 | +0.000 ± 0.000 | 0.741 | -0.007 ± 0.013 | 0.860 | +0.160 ± 0.072 | +0.0032 ± 0.0014 |
| proxy_snr3_n1000_k20 | 1.9 → 5.6 | 0.000 | +0.000 ± 0.000 | 0.680 | +0.386 ± 0.041 | 1.000 | +0.000 ± 0.000 | -0.0004 ± 0.0001 |
| proxy_snr3_n1000_k5 | 1.6 → 3.6 | 0.000 | +0.000 ± 0.000 | 0.510 | +0.303 ± 0.036 | 1.000 | +0.000 ± 0.000 | -0.0002 ± 0.0001 |
| proxy_snr3_n300_k20 | 7.7 → 17.7 | 0.000 | +0.000 ± 0.000 | 0.781 | +0.121 ± 0.021 | 1.000 | +0.000 ± 0.000 | -0.0021 ± 0.0005 |
| proxy_snr3_n300_k5 | 5.0 → 15.9 | 0.000 | +0.000 ± 0.000 | 0.662 | +0.113 ± 0.033 | 1.000 | +0.000 ± 0.000 | -0.0015 ± 0.0004 |

Global null, fits printing any term: 2 of 200 at 50/50, 2 of 200 at this split.

#### Real datasets, 80/20, default

Mean held-out score over the 5 splits (accuracy for breast_cancer); terms printed in brackets.

| dataset | 50/50 | this split | change |
| :-- | --: | --: | --: |
| diabetes | 0.433 (6.6) | 0.429 (9.4) | -0.0038 |
| breast_cancer | 0.975 (24.4) | 0.965 (27.0) | -0.0105 |
| mpg | 0.868 (9.4) | 0.868 (15.8) | -0.0001 |
| diamonds | 0.852 (3.4) | 0.856 (3.6) | +0.0038 |
| penguins | 0.803 (7.8) | 0.801 (10.4) | -0.0020 |
| tips | 0.470 (11.8) | 0.449 (8.6) | -0.0210 |
| california_housing | 0.686 (19.6) | 0.670 (17.4) | -0.0156 |
| communities | 0.646 (11.0) | 0.649 (26.8) | +0.0035 |
| superconduct | 0.746 (17.4) | 0.745 (20.6) | -0.0012 |
| tecator | 0.992 (3.0) | 0.989 (3.2) | -0.0034 |
| eyedata | 0.321 (30.6) | 0.187 (3.0) | -0.1337 |
| riboflavin | 0.513 (18.2) | 0.521 (7.2) | +0.0081 |

Better / same / worse by more than 0.005: 1 / 7 / 4. Mean terms printed: 13.6 → 12.8.

#### The other studies, 80/20, default

- Synthetic suite (90 fits): held-out score +0.0006 ± 0.0004; recovered 1.000 → 1.000; false-feature rate 0.000 → 0.000.
- Stress laws (180 fits): exact 180 → 165; fits with a distractor-only term 0 → 0.
- Feynman laws (60 fits): solved 50 → 50; exact form 40 → 40.
- Junk columns (40 fits): equations with a junk column 27 → 37.

#### Calibration designs, 80/20, `parsimony_alpha=0.05`

Paired over the 50 seeds of a cell; changes are the split minus 50/50, ± their standard error.

| cell | terms | FDR marginal | change | FDR conditional | change | power | change | held-out R² change |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: |
| null_n1000_p20 | 0.0 → 0.0 | 0.020 | +0.020 ± 0.020 | 0.020 | +0.020 ± 0.020 | — | — | -0.0000 ± 0.0000 |
| null_n1000_p5 | 0.0 → 0.0 | 0.020 | -0.020 ± 0.035 | 0.020 | -0.020 ± 0.035 | — | — | +0.0004 ± 0.0004 |
| null_n300_p20 | 0.0 → 0.0 | 0.000 | +0.000 ± 0.000 | 0.000 | +0.000 ± 0.000 | — | — | +0.0000 ± 0.0000 |
| null_n300_p5 | 0.0 → 0.0 | 0.000 | +0.000 ± 0.000 | 0.000 | +0.000 ± 0.000 | — | — | +0.0000 ± 0.0000 |
| planted_snr1_n1000_k20 | 1.0 → 1.1 | 0.000 | +0.000 ± 0.000 | 0.060 | +0.050 ± 0.021 | 0.920 | -0.080 ± 0.039 | -0.0062 ± 0.0030 |
| planted_snr1_n1000_k5 | 1.1 → 1.0 | 0.000 | +0.000 ± 0.000 | 0.010 | -0.020 ± 0.020 | 0.960 | -0.040 ± 0.028 | -0.0007 ± 0.0009 |
| planted_snr1_n300_k20 | 1.1 → 1.0 | 0.000 | +0.000 ± 0.000 | 0.400 | +0.320 ± 0.075 | 0.420 | -0.340 ± 0.089 | -0.0469 ± 0.0084 |
| planted_snr1_n300_k5 | 1.1 → 1.0 | 0.000 | +0.000 ± 0.000 | 0.220 | +0.160 ± 0.068 | 0.280 | -0.460 ± 0.091 | -0.0411 ± 0.0076 |
| planted_snr3_n1000_k20 | 1.0 → 1.1 | 0.000 | +0.000 ± 0.000 | 0.040 | +0.020 ± 0.014 | 1.000 | +0.000 ± 0.000 | -0.0000 ± 0.0000 |
| planted_snr3_n1000_k5 | 1.1 → 1.0 | 0.000 | +0.000 ± 0.000 | 0.010 | -0.030 ± 0.022 | 1.000 | +0.000 ± 0.000 | +0.0001 ± 0.0000 |
| planted_snr3_n300_k20 | 1.0 → 1.0 | 0.000 | +0.000 ± 0.000 | 0.000 | +0.000 ± 0.000 | 1.000 | +0.000 ± 0.000 | +0.0000 ± 0.0000 |
| planted_snr3_n300_k5 | 1.1 → 1.1 | 0.000 | +0.000 ± 0.000 | 0.020 | -0.010 ± 0.017 | 1.000 | +0.000 ± 0.000 | +0.0000 ± 0.0000 |
| proxy_snr1_n1000_k20 | 1.0 → 1.0 | 0.000 | +0.000 ± 0.000 | 0.040 | +0.030 ± 0.017 | 0.920 | -0.080 ± 0.039 | -0.0061 ± 0.0030 |
| proxy_snr1_n1000_k5 | 1.1 → 1.0 | 0.000 | +0.000 ± 0.000 | 0.030 | -0.020 ± 0.035 | 0.940 | -0.040 ± 0.040 | -0.0022 ± 0.0017 |
| proxy_snr1_n300_k20 | 1.0 → 1.0 | 0.000 | +0.000 ± 0.000 | 0.400 | +0.320 ± 0.077 | 0.380 | -0.420 ± 0.091 | -0.0501 ± 0.0087 |
| proxy_snr1_n300_k5 | 1.1 → 1.0 | 0.000 | +0.000 ± 0.000 | 0.280 | +0.110 ± 0.082 | 0.300 | -0.380 ± 0.090 | -0.0427 ± 0.0086 |
| proxy_snr3_n1000_k20 | 1.0 → 1.1 | 0.000 | +0.000 ± 0.000 | 0.020 | +0.000 ± 0.014 | 1.000 | +0.000 ± 0.000 | +0.0000 ± 0.0000 |
| proxy_snr3_n1000_k5 | 1.1 → 1.1 | 0.000 | +0.000 ± 0.000 | 0.020 | +0.000 ± 0.020 | 1.000 | +0.000 ± 0.000 | +0.0000 ± 0.0000 |
| proxy_snr3_n300_k20 | 1.0 → 1.0 | 0.000 | +0.000 ± 0.000 | 0.000 | +0.000 ± 0.000 | 1.000 | +0.000 ± 0.000 | +0.0000 ± 0.0000 |
| proxy_snr3_n300_k5 | 1.1 → 1.0 | 0.000 | +0.000 ± 0.000 | 0.010 | -0.020 ± 0.020 | 1.000 | +0.000 ± 0.000 | +0.0001 ± 0.0001 |

Global null, fits printing any term: 2 of 200 at 50/50, 2 of 200 at this split.

#### Real datasets, 80/20, `parsimony_alpha=0.05`

Mean held-out score over the 5 splits (accuracy for breast_cancer); terms printed in brackets.

| dataset | 50/50 | this split | change |
| :-- | --: | --: | --: |
| diabetes | 0.381 (1.4) | 0.356 (1.0) | -0.0253 |
| breast_cancer | 0.960 (3.4) | 0.951 (1.2) | -0.0094 |
| mpg | 0.858 (1.6) | 0.857 (1.2) | -0.0006 |
| diamonds | 0.851 (1.0) | 0.855 (1.0) | +0.0039 |
| penguins | 0.768 (1.4) | 0.769 (1.4) | +0.0003 |
| tips | 0.405 (1.0) | 0.385 (1.0) | -0.0197 |
| california_housing | 0.675 (13.4) | 0.661 (7.0) | -0.0133 |
| communities | 0.630 (2.4) | 0.612 (1.4) | -0.0186 |
| superconduct | 0.737 (12.4) | 0.700 (4.2) | -0.0371 |
| tecator | 0.991 (2.2) | 0.989 (2.0) | -0.0021 |
| eyedata | 0.330 (1.0) | 0.113 (0.4) | -0.2172 |
| riboflavin | 0.478 (1.0) | 0.441 (1.0) | -0.0363 |

Better / same / worse by more than 0.005: 0 / 4 / 8. Mean terms printed: 3.5 → 1.9.

#### The other studies, 80/20, `parsimony_alpha=0.05`

- Synthetic suite (90 fits): held-out score -0.0013 ± 0.0009; recovered 1.000 → 1.000; false-feature rate 0.000 → 0.000.
- Stress laws (180 fits): exact 180 → 172; fits with a distractor-only term 0 → 0.
- Feynman laws (60 fits): solved 50 → 50; exact form 40 → 40.
- Junk columns (40 fits): equations with a junk column 6 → 2.

## Against the criteria

| split | setting | design cells beyond 2 SE | real datasets worse | better / same / worse | global null (of 200) | other studies worse |
| :-- | :-- | :-- | :-- | --: | --: | :-- |
| 60/40 | default | planted_snr3_n1000_k20, conditional FDR +0.107 ± 0.043; planted_snr3_n1000_k5, conditional FDR +0.074 ± 0.032; proxy_snr3_n1000_k20, conditional FDR +0.083 ± 0.040; proxy_snr3_n1000_k5, conditional FDR +0.137 ± 0.033; proxy_snr3_n300_k5, conditional FDR +0.081 ± 0.031 | diabetes -0.0078; tips -0.0128; california_housing -0.0089 | 1 / 8 / 3 | 2 → 1 | stress exact, junk |
| 60/40 | `parsimony_alpha=0.05` | none | penguins -0.0125; tips -0.0432; california_housing -0.0085; superconduct -0.0077; riboflavin -0.1731 | 1 / 6 / 5 | 2 → 1 | stress exact |
| 70/30 | default | planted_snr3_n1000_k20, conditional FDR +0.220 ± 0.044; planted_snr3_n1000_k5, conditional FDR +0.123 ± 0.031; planted_snr3_n300_k20, conditional FDR +0.087 ± 0.020; proxy_snr3_n1000_k20, conditional FDR +0.226 ± 0.046; proxy_snr3_n1000_k5, conditional FDR +0.190 ± 0.036; proxy_snr3_n300_k20, conditional FDR +0.092 ± 0.020; proxy_snr3_n300_k5, conditional FDR +0.085 ± 0.029 | diabetes -0.0098; breast_cancer -0.0082; tips -0.0062; california_housing -0.0121; superconduct -0.0062; tecator -0.0052; riboflavin -0.2020 | 2 / 3 / 7 | 2 → 0 | stress exact, junk |
| 70/30 | `parsimony_alpha=0.05` | planted_snr1_n300_k20, conditional FDR +0.160 ± 0.060; planted_snr1_n300_k20, power -0.220 ± 0.082; planted_snr1_n300_k5, conditional FDR +0.160 ± 0.065; planted_snr1_n300_k5, power -0.220 ± 0.082; proxy_snr1_n300_k20, conditional FDR +0.140 ± 0.055; proxy_snr1_n300_k20, power -0.280 ± 0.091; proxy_snr1_n300_k5, conditional FDR +0.150 ± 0.061; proxy_snr1_n300_k5, power -0.240 ± 0.067 | california_housing -0.0126; communities -0.0073; superconduct -0.0219; tecator -0.0055; riboflavin -0.3764 | 2 / 5 / 5 | 2 → 0 | stress exact |
| 80/20 | default | planted_snr3_n1000_k20, conditional FDR +0.395 ± 0.042; planted_snr3_n1000_k5, conditional FDR +0.312 ± 0.043; planted_snr3_n300_k20, conditional FDR +0.090 ± 0.021; planted_snr3_n300_k5, conditional FDR +0.114 ± 0.039; proxy_snr1_n1000_k5, conditional FDR +0.052 ± 0.026; proxy_snr3_n1000_k20, conditional FDR +0.386 ± 0.041; proxy_snr3_n1000_k5, conditional FDR +0.303 ± 0.036; proxy_snr3_n300_k20, conditional FDR +0.121 ± 0.021; proxy_snr3_n300_k5, conditional FDR +0.113 ± 0.033 | breast_cancer -0.0105; tips -0.0210; california_housing -0.0156; eyedata -0.1337 | 1 / 7 / 4 | 2 → 2 | stress exact, junk |
| 80/20 | `parsimony_alpha=0.05` | planted_snr1_n1000_k20, conditional FDR +0.050 ± 0.021; planted_snr1_n1000_k20, power -0.080 ± 0.039; planted_snr1_n300_k20, conditional FDR +0.320 ± 0.075; planted_snr1_n300_k20, power -0.340 ± 0.089; planted_snr1_n300_k5, conditional FDR +0.160 ± 0.068; planted_snr1_n300_k5, power -0.460 ± 0.091; proxy_snr1_n1000_k20, power -0.080 ± 0.039; proxy_snr1_n300_k20, conditional FDR +0.320 ± 0.077; proxy_snr1_n300_k20, power -0.420 ± 0.091; proxy_snr1_n300_k5, power -0.380 ± 0.090 | diabetes -0.0253; breast_cancer -0.0094; tips -0.0197; california_housing -0.0133; communities -0.0186; superconduct -0.0371; eyedata -0.2172; riboflavin -0.0363 | 0 / 4 / 8 | 2 → 2 | stress exact |

Splits meeting every criterion at both settings: none.
