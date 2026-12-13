# input_test="equation" as the regression default: tables

`report.py` on the records in `../release_comparison/results/`, version 0.9.0.

The merged code at its default gives 0.8.4's equation and score on 1430 of 1430 items.

## default

#### Calibration designs, default

Paired over the 50 seeds of a cell; changes are the equation test minus 0.8.4, ± their standard error.

| cell | terms | FDR marginal | change | FDR conditional | change | power | change | held-out R² change |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: |
| null_n1000_p20 | 0.0 → 0.0 | 0.000 | +0.000 ± 0.000 | 0.000 | +0.000 ± 0.000 | — | — | +0.0000 ± 0.0000 |
| null_n1000_p5 | 0.2 → 0.2 | 0.040 | +0.000 ± 0.000 | 0.040 | +0.000 ± 0.000 | — | — | +0.0000 ± 0.0000 |
| null_n300_p20 | 0.0 → 0.0 | 0.000 | +0.000 ± 0.000 | 0.000 | +0.000 ± 0.000 | — | — | +0.0000 ± 0.0000 |
| null_n300_p5 | 0.0 → 0.0 | 0.000 | +0.000 ± 0.000 | 0.000 | +0.000 ± 0.000 | — | — | +0.0000 ± 0.0000 |
| planted_snr1_n1000_k20 | 11.6 → 3.4 | 0.000 | +0.000 ± 0.000 | 0.020 | -0.730 ± 0.021 | 1.000 | +0.000 ± 0.000 | +0.0072 ± 0.0006 |
| planted_snr1_n1000_k5 | 8.3 → 3.7 | 0.000 | +0.000 ± 0.000 | 0.034 | -0.602 ± 0.028 | 1.000 | +0.000 ± 0.000 | +0.0037 ± 0.0005 |
| planted_snr1_n300_k20 | 27.9 → 6.8 | 0.000 | +0.000 ± 0.000 | 0.033 | -0.745 ± 0.024 | 0.780 | +0.000 ± 0.029 | +0.0037 ± 0.0044 |
| planted_snr1_n300_k5 | 24.9 → 7.4 | 0.000 | +0.000 ± 0.000 | 0.048 | -0.621 ± 0.023 | 0.760 | -0.020 ± 0.035 | -0.0013 ± 0.0056 |
| planted_snr3_n1000_k20 | 1.8 → 1.2 | 0.000 | +0.000 ± 0.000 | 0.010 | -0.269 ± 0.040 | 1.000 | +0.000 ± 0.000 | +0.0003 ± 0.0001 |
| planted_snr3_n1000_k5 | 1.6 → 1.2 | 0.000 | +0.000 ± 0.000 | 0.000 | -0.207 ± 0.037 | 1.000 | +0.000 ± 0.000 | +0.0002 ± 0.0000 |
| planted_snr3_n300_k20 | 7.7 → 2.7 | 0.000 | +0.000 ± 0.000 | 0.012 | -0.650 ± 0.020 | 1.000 | +0.000 ± 0.000 | +0.0033 ± 0.0004 |
| planted_snr3_n300_k5 | 4.5 → 2.3 | 0.000 | +0.000 ± 0.000 | 0.010 | -0.530 ± 0.038 | 1.000 | +0.000 ± 0.000 | +0.0020 ± 0.0003 |
| proxy_snr1_n1000_k20 | 11.2 → 3.5 | 0.000 | +0.000 ± 0.000 | 0.086 | -0.654 ± 0.027 | 1.000 | +0.000 ± 0.000 | +0.0069 ± 0.0006 |
| proxy_snr1_n1000_k5 | 8.3 → 3.5 | 0.000 | +0.000 ± 0.000 | 0.117 | -0.535 ± 0.031 | 0.980 | +0.000 ± 0.000 | +0.0039 ± 0.0005 |
| proxy_snr1_n300_k20 | 28.0 → 8.6 | 0.000 | +0.000 ± 0.000 | 0.268 | -0.543 ± 0.040 | 0.780 | -0.080 ± 0.039 | -0.0000 ± 0.0051 |
| proxy_snr1_n300_k5 | 27.3 → 8.9 | 0.000 | +0.000 ± 0.000 | 0.274 | -0.474 ± 0.035 | 0.720 | +0.020 ± 0.035 | +0.0078 ± 0.0020 |
| proxy_snr3_n1000_k20 | 1.9 → 1.2 | 0.000 | +0.000 ± 0.000 | 0.010 | -0.284 ± 0.041 | 1.000 | +0.000 ± 0.000 | +0.0003 ± 0.0001 |
| proxy_snr3_n1000_k5 | 1.6 → 1.2 | 0.000 | +0.000 ± 0.000 | 0.000 | -0.207 ± 0.036 | 1.000 | +0.000 ± 0.000 | +0.0002 ± 0.0001 |
| proxy_snr3_n300_k20 | 7.7 → 2.9 | 0.000 | +0.000 ± 0.000 | 0.105 | -0.556 ± 0.032 | 1.000 | +0.000 ± 0.000 | +0.0030 ± 0.0004 |
| proxy_snr3_n300_k5 | 5.0 → 2.7 | 0.000 | +0.000 ± 0.000 | 0.131 | -0.418 ± 0.039 | 1.000 | +0.000 ± 0.000 | +0.0017 ± 0.0003 |

Global null, fits printing any term: 2 of 200 at 0.8.4, 2 with the equation test (0 only with it, 0 only without; exact paired test p = 1.00).

#### Real datasets, default

Mean held-out score over the 5 splits; terms printed in brackets. breast_cancer is classification, where the option is not offered, and keeps 0.8.4's fit.

| dataset | 0.8.4 | equation test | change |
| :-- | --: | --: | --: |
| diabetes | 0.433 (6.6) | 0.422 (4.8) | -0.0105 |
| mpg | 0.868 (9.4) | 0.863 (8.2) | -0.0051 |
| diamonds | 0.852 (3.4) | 0.854 (3.0) | +0.0015 |
| penguins | 0.803 (7.8) | 0.803 (7.8) | +0.0000 |
| tips | 0.470 (11.8) | 0.448 (10.6) | -0.0219 |
| california_housing | 0.686 (19.6) | 0.685 (19.4) | -0.0006 |
| communities | 0.646 (11.0) | 0.636 (4.8) | -0.0099 |
| superconduct | 0.746 (17.4) | 0.741 (14.0) | -0.0048 |
| tecator | 0.992 (3.0) | 0.991 (2.4) | -0.0006 |
| eyedata | 0.321 (30.6) | 0.321 (30.6) | +0.0000 |
| riboflavin | 0.513 (18.2) | 0.513 (18.2) | +0.0000 |

Better / same / worse by more than 0.005: 0 / 7 / 4; mean change -0.0047; worst -0.0219. Mean terms printed: 12.6 → 11.3.

#### The other studies, default

- Synthetic suite (90 fits): held-out score -0.0011 ± 0.0011; recovered 1.000 → 1.000; false-feature rate 0.000 → 0.000.
- Stress laws (180 fits): exact 180 → 180; fits with a distractor-only term 0 → 0.
- Feynman laws (60 fits): solved 50 → 50; exact form 40 → 40.
- Junk columns (40 fits): equations with a junk column 27 → 1.

## `parsimony_alpha=0.05`

#### Calibration designs, `parsimony_alpha=0.05`

Paired over the 50 seeds of a cell; changes are the equation test minus 0.8.4, ± their standard error.

| cell | terms | FDR marginal | change | FDR conditional | change | power | change | held-out R² change |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: |
| null_n1000_p20 | 0.0 → 0.0 | 0.000 | +0.000 ± 0.000 | 0.000 | +0.000 ± 0.000 | — | — | +0.0000 ± 0.0000 |
| null_n1000_p5 | 0.0 → 0.0 | 0.040 | +0.000 ± 0.000 | 0.040 | +0.000 ± 0.000 | — | — | +0.0001 ± 0.0001 |
| null_n300_p20 | 0.0 → 0.0 | 0.000 | +0.000 ± 0.000 | 0.000 | +0.000 ± 0.000 | — | — | +0.0000 ± 0.0000 |
| null_n300_p5 | 0.0 → 0.0 | 0.000 | +0.000 ± 0.000 | 0.000 | +0.000 ± 0.000 | — | — | +0.0000 ± 0.0000 |
| planted_snr1_n1000_k20 | 1.0 → 1.0 | 0.000 | +0.000 ± 0.000 | 0.000 | -0.010 ± 0.010 | 1.000 | +0.000 ± 0.000 | +0.0000 ± 0.0001 |
| planted_snr1_n1000_k5 | 1.1 → 1.0 | 0.000 | +0.000 ± 0.000 | 0.000 | -0.030 ± 0.017 | 1.000 | +0.000 ± 0.000 | +0.0002 ± 0.0001 |
| planted_snr1_n300_k20 | 1.1 → 1.1 | 0.000 | +0.000 ± 0.000 | 0.000 | -0.080 ± 0.033 | 0.780 | +0.020 ± 0.020 | +0.0040 ± 0.0021 |
| planted_snr1_n300_k5 | 1.1 → 1.1 | 0.000 | +0.000 ± 0.000 | 0.000 | -0.060 ± 0.031 | 0.740 | +0.000 ± 0.000 | +0.0009 ± 0.0009 |
| planted_snr3_n1000_k20 | 1.0 → 1.0 | 0.000 | +0.000 ± 0.000 | 0.000 | -0.020 ± 0.014 | 1.000 | +0.000 ± 0.000 | +0.0000 ± 0.0000 |
| planted_snr3_n1000_k5 | 1.1 → 1.0 | 0.000 | +0.000 ± 0.000 | 0.000 | -0.040 ± 0.019 | 1.000 | +0.000 ± 0.000 | +0.0000 ± 0.0000 |
| planted_snr3_n300_k20 | 1.0 → 1.0 | 0.000 | +0.000 ± 0.000 | 0.000 | +0.000 ± 0.000 | 1.000 | +0.000 ± 0.000 | +0.0000 ± 0.0000 |
| planted_snr3_n300_k5 | 1.1 → 1.1 | 0.000 | +0.000 ± 0.000 | 0.000 | -0.030 ± 0.017 | 1.000 | +0.000 ± 0.000 | +0.0000 ± 0.0000 |
| proxy_snr1_n1000_k20 | 1.0 → 1.0 | 0.000 | +0.000 ± 0.000 | 0.000 | -0.010 ± 0.010 | 1.000 | +0.000 ± 0.000 | +0.0000 ± 0.0001 |
| proxy_snr1_n1000_k5 | 1.1 → 1.1 | 0.000 | +0.000 ± 0.000 | 0.020 | -0.030 ± 0.017 | 0.980 | +0.000 ± 0.000 | +0.0001 ± 0.0001 |
| proxy_snr1_n300_k20 | 1.0 → 1.1 | 0.000 | +0.000 ± 0.000 | 0.100 | +0.020 ± 0.059 | 0.740 | -0.060 ± 0.044 | +0.0010 ± 0.0031 |
| proxy_snr1_n300_k5 | 1.1 → 1.1 | 0.000 | +0.000 ± 0.000 | 0.160 | -0.010 ± 0.050 | 0.680 | +0.000 ± 0.029 | +0.0022 ± 0.0036 |
| proxy_snr3_n1000_k20 | 1.0 → 1.0 | 0.000 | +0.000 ± 0.000 | 0.000 | -0.020 ± 0.014 | 1.000 | +0.000 ± 0.000 | +0.0000 ± 0.0000 |
| proxy_snr3_n1000_k5 | 1.1 → 1.0 | 0.000 | +0.000 ± 0.000 | 0.000 | -0.020 ± 0.014 | 1.000 | +0.000 ± 0.000 | -0.0000 ± 0.0000 |
| proxy_snr3_n300_k20 | 1.0 → 1.0 | 0.000 | +0.000 ± 0.000 | 0.000 | +0.000 ± 0.000 | 1.000 | +0.000 ± 0.000 | -0.0001 ± 0.0001 |
| proxy_snr3_n300_k5 | 1.1 → 1.1 | 0.000 | +0.000 ± 0.000 | 0.000 | -0.030 ± 0.017 | 1.000 | +0.000 ± 0.000 | +0.0000 ± 0.0000 |

Global null, fits printing any term: 2 of 200 at 0.8.4, 2 with the equation test (0 only with it, 0 only without; exact paired test p = 1.00).

#### Real datasets, `parsimony_alpha=0.05`

Mean held-out score over the 5 splits; terms printed in brackets. breast_cancer is classification, where the option is not offered, and keeps 0.8.4's fit.

| dataset | 0.8.4 | equation test | change |
| :-- | --: | --: | --: |
| diabetes | 0.381 (1.4) | 0.391 (1.2) | +0.0095 |
| mpg | 0.858 (1.6) | 0.858 (1.2) | +0.0000 |
| diamonds | 0.851 (1.0) | 0.850 (1.2) | -0.0009 |
| penguins | 0.768 (1.4) | 0.769 (1.0) | +0.0002 |
| tips | 0.405 (1.0) | 0.397 (1.2) | -0.0081 |
| california_housing | 0.675 (13.4) | 0.675 (13.4) | +0.0000 |
| communities | 0.630 (2.4) | 0.624 (2.4) | -0.0064 |
| superconduct | 0.737 (12.4) | 0.734 (11.4) | -0.0031 |
| tecator | 0.991 (2.2) | 0.991 (2.0) | -0.0002 |
| eyedata | 0.330 (1.0) | 0.266 (1.0) | -0.0636 |
| riboflavin | 0.478 (1.0) | 0.478 (1.0) | +0.0000 |

Better / same / worse by more than 0.005: 1 / 7 / 3; mean change -0.0066; worst -0.0636. Mean terms printed: 3.5 → 3.4.

#### The other studies, `parsimony_alpha=0.05`

- Synthetic suite (90 fits): held-out score -0.0000 ± 0.0000; recovered 1.000 → 1.000; false-feature rate 0.000 → 0.000.
- Stress laws (180 fits): exact 180 → 180; fits with a distractor-only term 0 → 0.
- Feynman laws (60 fits): solved 50 → 50; exact form 40 → 40.
- Junk columns (40 fits): equations with a junk column 6 → 0.

## Against the criteria

| setting | criterion | met | measured |
| :-- | :-- | :-- | :-- |
| default | 1. false discoveries fall | yes | junk 27 → 1; FDR cells beyond 2 SE: none |
| default | 2. power holds | no | power cells beyond 2 SE: proxy_snr1_n300_k20, power -0.080 ± 0.039; stress exact 180 → 180; Feynman solved 50 → 50 |
| default | 3. global null no worse | yes | 2 → 2 fits printing a term (paired p = 1.00) |
| default | 4. real data costs little | no | worst -0.0219, mean -0.0047, better / same / worse 0 / 7 / 4; synthetic recovered 1.000 → 1.000 |
| default | split study's point 4 (reported) | no | no dataset worse by more than 0.005 and more better than worse |
| `parsimony_alpha=0.05` | 1. false discoveries fall | yes | junk 6 → 0; FDR cells beyond 2 SE: none |
| `parsimony_alpha=0.05` | 2. power holds | yes | power cells beyond 2 SE: none; stress exact 180 → 180; Feynman solved 50 → 50 |
| `parsimony_alpha=0.05` | 3. global null no worse | yes | 2 → 2 fits printing a term (paired p = 1.00) |
| `parsimony_alpha=0.05` | 4. real data costs little | no | worst -0.0636, mean -0.0066, better / same / worse 1 / 7 / 3; synthetic recovered 1.000 → 1.000 |
| `parsimony_alpha=0.05` | split study's point 4 (reported) | no | no dataset worse by more than 0.005 and more better than worse |

Identity of the merged default with 0.8.4: 1430 of 1430 items. Not every criterion is met at the default (or the identity check failed): the default stays `input_test=False`.
