# Input-column denominators: two gaps against the 1% floor

## 25 small PMLB datasets, default (median R² over 5 splits)

| dataset | 0.8.2 (18 gaps) | 0.8.3 (1% floor) | gaps (2 gaps) | gaps − 0.8.3 |
| :-- | --: | --: | --: | --: |
| 1028_SWD | 0.398 | 0.398 | 0.398 | +0.000 |
| 1089_USCrime | **0.778** | 0.763 | 0.761 | -0.003 |
| 1193_BNG_lowbwt | 0.585 | 0.585 | 0.585 | +0.000 |
| 1199_BNG_echoMonths | 0.439 | **0.439** | **0.439** | +0.000 |
| 192_vineyard | **0.648** | 0.631 | 0.631 | +0.000 |
| 210_cloud | **0.823** | 0.766 | **0.823** | +0.056 |
| 522_pm10 | **0.220** | 0.176 | 0.176 | +0.000 |
| 557_analcatdata_apnea1 | 0.065 | 0.065 | 0.065 | +0.000 |
| 579_fri_c0_250_5 | 0.872 | 0.872 | 0.872 | +0.000 |
| 606_fri_c2_1000_10 | 0.330 | 0.330 | 0.330 | +0.000 |
| 650_fri_c0_500_50 | 0.819 | 0.819 | 0.819 | +0.000 |
| 678_visualizing_environmental | **0.314** | 0.309 | 0.288 | -0.021 |
| first_principles_absorption | **0.985** | 0.970 | **0.985** | +0.015 |
| first_principles_bode | -1.366 | -1.366 | -1.366 | +0.000 |
| first_principles_hubble | **0.581** | 0.455 | **0.581** | +0.126 |
| first_principles_ideal_gas | 0.976 | **0.978** | 0.976 | -0.002 |
| first_principles_kepler | **1.000** | -0.662 | **1.000** | +1.662 |
| first_principles_leavitt | **0.862** | 0.666 | 0.666 | +0.000 |
| first_principles_newton | 0.997 | 0.997 | 0.997 | +0.000 |
| first_principles_planck | 0.896 | **0.996** | **0.996** | +0.000 |
| first_principles_rydberg | 0.996 | **0.999** | **0.999** | +0.000 |
| first_principles_schechter | 0.991 | 0.991 | 0.991 | +0.000 |
| first_principles_supernovae_zg | 0.961 | 0.961 | 0.961 | +0.000 |
| first_principles_supernovae_zr | 0.849 | 0.849 | 0.849 | +0.000 |
| first_principles_tully_fisher | 0.919 | 0.919 | 0.919 | +0.000 |

black-box median: 0.8.2 (18 gaps) 0.512, 0.8.3 (1% floor) 0.512, gaps (2 gaps) 0.512

first-principles median: 0.8.2 (18 gaps) 0.961, 0.8.3 (1% floor) 0.961, gaps (2 gaps) 0.976

## PMLB

Black-box, 138 datasets × 5 seeds, mean test R² per dataset, then over datasets:

| rule | median over datasets | mean over datasets |
| :-- | --: | --: |
| 0.8.2 (18 gaps) | 0.5500 | -3.4451 |
| 0.8.3 (1% floor) | 0.5543 | -3.4332 |
| gaps (2 gaps) | 0.5504 | -3.4337 |

gaps − 0.8.3, per dataset: median +0.0000; better / same / worse by more than 0.005: 2 / 130 / 6; by more than 0.02: 2 up, 2 down.

| dataset | 0.8.2 (18 gaps) | 0.8.3 (1% floor) | gaps (2 gaps) | gaps − 0.8.3 |
| :-- | --: | --: | --: | --: |
| first_principles_ideal_gas | 0.8498 | 0.9892 | 0.8498 | -0.1395 |
| 678_visualizing_environmental | 0.3096 | 0.2103 | 0.1900 | -0.0204 |
| 659_sleuth_ex1714 | 0.6282 | 0.5569 | 0.5400 | -0.0169 |
| 210_cloud | 0.6799 | 0.6905 | 0.6850 | -0.0055 |
| 522_pm10 | 0.2953 | 0.2776 | 0.2723 | -0.0053 |
| 1089_USCrime | 0.7380 | 0.7370 | 0.7320 | -0.0051 |
| first_principles_hubble | 0.6480 | 0.6157 | 0.6480 | +0.0323 |
| 542_pollution | 0.4596 | 0.3704 | 0.4494 | +0.0790 |

Feynman and Strogatz laws, solved (R² > 0.999 on the noise-free test target), 399 (law, seed) pairs:

| noise | 0.8.2 (18 gaps) | 0.8.3 (1% floor) | gaps (2 gaps) | only 0.8.3 | only gaps | paired p |
| --: | --: | --: | --: | --: | --: | --: |
| 0.0 | 133 | 134 | 134 | 0 | 0 | 1.000 |
| 0.1 | 130 | 131 | 131 | 0 | 0 | 1.000 |

## Release comparison (1,430 items)

gaps gives 0.8.3's equation and score on 1428 of 1430 items.

| measure | 0.8.2 | 0.8.3 | gaps |
| :-- | --: | --: | --: |
| stress laws exact (of 180) | 180 | 180 | 180 |
| Feynman laws solved (of 60) | 50 | 50 | 50 |
| junk-column equations (of 40) | 27 | 27 | 27 |
| global null, fits printing a term (of 200) | 2 | 2 | 2 |

| real dataset (mean of 5 splits) | 0.8.2 | 0.8.3 | gaps | gaps − 0.8.3 |
| :-- | --: | --: | --: | --: |
| diabetes | 0.4328 | 0.4328 | 0.4328 | +0.0000 |
| breast_cancer | 0.9708 | 0.9754 | 0.9754 | +0.0000 |
| mpg | 0.8677 | 0.8677 | 0.8677 | +0.0000 |
| diamonds | 0.8522 | 0.8522 | 0.8522 | +0.0000 |
| penguins | 0.8032 | 0.8032 | 0.8032 | +0.0000 |
| tips | 0.4723 | 0.4703 | 0.4703 | +0.0000 |
| california_housing | 0.6900 | 0.6858 | 0.6858 | +0.0000 |
| communities | 0.6484 | 0.6460 | 0.6465 | +0.0005 |
| superconduct | 0.7466 | 0.7457 | 0.7457 | +0.0000 |
| tecator | 0.9919 | 0.9919 | 0.9919 | +0.0000 |
| eyedata | 0.3212 | 0.3212 | 0.3212 | +0.0000 |
| riboflavin | 0.5165 | 0.5129 | 0.5129 | +0.0000 |

## Against the criteria

| criterion | met | measured |
| :-- | :-- | :-- |
| 1. the four laws | yes | TestInputColumnDenominators passes on the code of v0.9.0 |
| 2. small datasets | no | datasets falling by more than 0.02 against 0.8.3: 678_visualizing_environmental -0.021; kepler and leavitt back within 0.02 of 0.8.2: {'first_principles_kepler': True, 'first_principles_leavitt': False} |
| 3. PMLB | yes | median +0.0000, 2 up / 2 down by more than 0.02; laws: no fewer solved |
| 4. release comparison | yes | worse: none; real datasets down by more than 0.005: none |
