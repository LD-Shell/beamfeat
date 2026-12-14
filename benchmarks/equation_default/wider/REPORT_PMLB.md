# input_test="equation" on PMLB: tables

2976 fits, 0 with an error.

## 1. Black-box (PMLB regression, 5 seeds)

| measure | default | equation |
| :-- | --: | --: |
| datasets | 138 | 138 |
| median of datasets' mean test R² | 0.5543 | 0.5668 |
| mean terms printed | 11.6 | 7.8 |
| total fit time (s) | 1977 | 14764 |

Per dataset, change in mean test R² (equation − default): median +0.0000; better / same / worse by more than 0.005: 26 / 82 / 30; worse by more than 0.02: 20 of 138. Fit time, geometric mean ratio over fits: 2.12×.

Datasets that moved by more than 0.005:

| dataset | default | equation | change |
| :-- | --: | --: | --: |
| 656_fri_c1_100_5 | 0.4977 | 0.2873 | -0.2104 |
| 678_visualizing_environmental | 0.2103 | 0.0702 | -0.1402 |
| 1089_USCrime | 0.7370 | 0.6420 | -0.0951 |
| 527_analcatdata_election2000 | 0.9995 | 0.9045 | -0.0950 |
| 601_fri_c1_250_5 | 0.4075 | 0.3306 | -0.0770 |
| 637_fri_c1_500_50 | 0.2450 | 0.1744 | -0.0706 |
| 542_pollution | 0.3704 | 0.3060 | -0.0644 |
| 611_fri_c3_100_5 | 0.3908 | 0.3333 | -0.0575 |
| 596_fri_c2_250_5 | 0.2865 | 0.2295 | -0.0570 |
| 1030_ERA | 0.3652 | 0.3102 | -0.0550 |
| 230_machine_cpu | 0.8771 | 0.8230 | -0.0541 |
| 485_analcatdata_vehicle | 0.6645 | 0.6115 | -0.0529 |
| 624_fri_c0_100_5 | 0.8805 | 0.8288 | -0.0517 |
| 647_fri_c1_250_10 | 0.3355 | 0.2949 | -0.0405 |
| 561_cpu | 0.9773 | 0.9376 | -0.0397 |
| 621_fri_c0_100_10 | 0.8210 | 0.7871 | -0.0339 |
| 651_fri_c0_100_25 | 0.6385 | 0.6068 | -0.0317 |
| 627_fri_c2_500_10 | 0.3493 | 0.3246 | -0.0247 |
| 597_fri_c2_500_5 | 0.3682 | 0.3437 | -0.0245 |
| 648_fri_c1_250_50 | 0.3660 | 0.3459 | -0.0201 |
| 620_fri_c1_1000_25 | 0.3066 | 0.2893 | -0.0173 |
| _deprecated_195_auto_price | 0.8219 | 0.8056 | -0.0164 |
| 519_vinnie | 0.7608 | 0.7449 | -0.0159 |
| 586_fri_c3_1000_25 | 0.4129 | 0.3990 | -0.0139 |
| 537_houses | 0.6827 | 0.6709 | -0.0119 |
| 644_fri_c4_250_25 | 0.2387 | 0.2278 | -0.0108 |
| 560_bodyfat | 0.9810 | 0.9713 | -0.0097 |
| 522_pm10 | 0.2776 | 0.2683 | -0.0093 |
| 605_fri_c2_250_25 | 0.2664 | 0.2598 | -0.0067 |
| 631_fri_c1_500_5 | 0.3557 | 0.3493 | -0.0064 |
| 641_fri_c1_500_10 | 0.2766 | 0.2831 | +0.0064 |
| 635_fri_c0_250_10 | 0.8462 | 0.8533 | +0.0071 |
| 617_fri_c3_500_5 | 0.4160 | 0.4232 | +0.0072 |
| 592_fri_c4_1000_25 | 0.4164 | 0.4237 | +0.0073 |
| solar_flare | 0.1317 | 0.1398 | +0.0081 |
| 604_fri_c4_500_10 | 0.3632 | 0.3718 | +0.0086 |
| 581_fri_c3_500_25 | 0.3359 | 0.3461 | +0.0102 |
| 618_fri_c3_1000_50 | 0.4524 | 0.4652 | +0.0128 |
| 589_fri_c2_1000_25 | 0.2777 | 0.2914 | +0.0137 |
| 588_fri_c4_1000_100 | 0.4748 | 0.4890 | +0.0142 |
| 634_fri_c2_100_10 | -0.0212 | -0.0057 | +0.0155 |
| 603_fri_c0_250_50 | 0.7122 | 0.7278 | +0.0156 |
| 706_sleuth_case1202 | 0.5517 | 0.5679 | +0.0162 |
| 602_fri_c3_250_10 | 0.2757 | 0.2932 | +0.0174 |
| 607_fri_c4_1000_50 | 0.3023 | 0.3260 | +0.0237 |
| 615_fri_c4_250_10 | 0.3903 | 0.4172 | +0.0268 |
| 584_fri_c4_500_25 | 0.3819 | 0.4095 | +0.0276 |
| 653_fri_c0_250_25 | 0.6938 | 0.7221 | +0.0284 |
| 645_fri_c3_500_50 | 0.2822 | 0.3114 | +0.0292 |
| 582_fri_c1_500_25 | 0.3180 | 0.3513 | +0.0333 |
| 657_fri_c2_250_10 | 0.1799 | 0.2177 | +0.0377 |
| 643_fri_c2_500_25 | 0.1446 | 0.1992 | +0.0546 |
| 658_fri_c3_250_25 | 0.1339 | 0.1962 | +0.0624 |
| 210_cloud | 0.6905 | 0.8004 | +0.1099 |
| 1096_FacultySalaries | 0.3190 | 0.4324 | +0.1134 |
| auto_insurance_price | 0.2783 | 0.6885 | +0.4102 |

## 2. Feynman and Strogatz laws (3 seeds; R² on the noise-free test target)

| noise | set | pairs | solved, default | solved, equation | only default | only equation | McNemar p | median R², default | median R², equation |
| --: | :-- | --: | --: | --: | --: | --: | --: | --: | --: |
| 0.0 | feynman | 357 | 129 | 129 | 0 | 0 | 1.000 | 0.9963 | 0.9963 |
| 0.0 | strogatz | 42 | 5 | 5 | 0 | 0 | 1.000 | 0.9554 | 0.9554 |
| 0.0 | all | 399 | 134 | 134 | 0 | 0 | 1.000 | 0.9953 | 0.9953 |
| 0.1 | feynman | 357 | 126 | 126 | 0 | 0 | 1.000 | 0.9956 | 0.9955 |
| 0.1 | strogatz | 42 | 5 | 5 | 0 | 0 | 1.000 | 0.9714 | 0.9714 |
| 0.1 | all | 399 | 131 | 131 | 0 | 0 | 1.000 | 0.9951 | 0.9950 |

Laws solved by one setting only (all seeds):

- noise 0.0: lost by the equation test: none; gained: none.
- noise 0.1: lost by the equation test: none; gained: none.

## Against criteria A and B

- A, black-box score holds: not met (median change +0.0000, 20 of 138 datasets worse by more than 0.02, limit 13).
- B, laws are still found: met.
