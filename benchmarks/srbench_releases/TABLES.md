# SRBench, 0.9.0 to 0.11.0

Written by `report.py`; `README.md` reads it. Bold marks the best release of a row.

## Ground truth: 130 laws, ten seeds, depth 3 with sine and cosine

| noise | exact, 0.10.0 | 0.11.0 | points (95%) | R² > 0.999, 0.10.0 | 0.11.0 | points (95%) |
| :-- | --: | --: | --: | --: | --: | --: |
| 0 | 43.3% | **60.5%** | +17.2 (11.2 to 23.7) | 53.8% | **74.9%** | +21.1 (14.8 to 27.8) |
| 0.001 | 42.6% | **57.8%** | +15.2 (9.6 to 21.3) | 53.8% | **74.6%** | +20.8 (14.5 to 27.5) |
| 0.01 | 40.6% | **54.8%** | +14.2 (9.0 to 19.9) | 53.8% | **73.5%** | +19.8 (13.8 to 26.2) |
| 0.1 | 20.3% | **49.9%** | +29.6 (23.2 to 36.1) | 52.9% | **64.2%** | +11.2 (6.9 to 16.2) |

Of 5,200 splits 0.11.0 gained the exact formula in 991 and lost it in 0. 0.9.0 has no sine or cosine.

## Ground truth: seed 860, default settings

| noise | measure | 0.9.0 | 0.10.0 | 0.11.0 |
| :-- | --: | --: | --: | --: |
| 0 | exact formulas | 26.9% | 26.9% | **60.0%** |
|  | R² > 0.999 | 33.1% | 33.1% | **70.8%** |
|  | median R² | 0.9945 | 0.9945 | **1.0000** |
|  | median size, nodes | 45.0 | 40.0 | **13.0** |
| 0.001 | exact formulas | 26.9% | 26.9% | **56.9%** |
|  | R² > 0.999 | 33.1% | 33.1% | **70.0%** |
|  | median R² | 0.9945 | 0.9945 | **1.0000** |
|  | median size, nodes | 45.0 | 40.0 | **13.0** |
| 0.01 | exact formulas | 25.4% | 25.4% | **53.8%** |
|  | R² > 0.999 | 33.1% | 33.1% | **70.8%** |
|  | median R² | 0.9949 | 0.9949 | **1.0000** |
|  | median size, nodes | 45.0 | 40.0 | **13.0** |
| 0.1 | exact formulas | 14.6% | 14.6% | **43.1%** |
|  | R² > 0.999 | 33.8% | 33.8% | **57.7%** |
|  | median R² | 0.9944 | 0.9944 | **0.9998** |
|  | median size, nodes | 41.0 | 37.5 | **23.0** |

## Ground truth: seed 860, `max_depth=3`

| noise | measure | 0.9.0 | 0.11.0 |
| :-- | --: | --: | --: |
| 0 | exact formulas | 40.0% | **60.8%** |
|  | R² > 0.999 | 50.0% | **72.3%** |
|  | median R² | 0.9990 | **1.0000** |
|  | median size, nodes | 25.0 | **13.0** |
| 0.001 | exact formulas | 39.2% | **58.5%** |
|  | R² > 0.999 | 50.0% | **72.3%** |
|  | median R² | 0.9990 | **1.0000** |
|  | median size, nodes | 27.5 | **13.0** |
| 0.01 | exact formulas | 36.9% | **56.9%** |
|  | R² > 0.999 | 50.0% | **73.1%** |
|  | median R² | 0.9990 | **1.0000** |
|  | median size, nodes | 29.5 | **13.0** |
| 0.1 | exact formulas | 20.8% | **50.8%** |
|  | R² > 0.999 | 49.2% | **66.9%** |
|  | median R² | 0.9989 | **1.0000** |
|  | median size, nodes | 27.5 | **13.5** |

## Ground truth: seed 860, depth 3 with sine and cosine

| noise | measure | 0.10.0 | 0.11.0 |
| :-- | --: | --: | --: |
| 0 | exact formulas | 44.6% | **61.5%** |
|  | R² > 0.999 | 54.6% | **73.1%** |
|  | median R² | 0.9997 | **1.0000** |
|  | median size, nodes | 16.0 | **13.0** |
| 0.1 | exact formulas | 23.1% | **51.5%** |
|  | R² > 0.999 | 54.6% | **67.7%** |
|  | median R² | 0.9993 | **1.0000** |
|  | median size, nodes | 19.0 | **13.0** |

## Accuracy at the default settings

Each dataset's median over its splits, then the median or mean over datasets.

### SRBench 2021 black box: 122 datasets, 10 splits

| measure | 0.9.0 | 0.10.0 | 0.11.0 |
| :-- | --: | --: | --: |
| median R² | 0.537 | 0.537 | **0.761** |
| mean R² | 0.557 | 0.557 | **0.678** |
| median size, nodes | 56.0 | 55.5 | **39.5** |
| datasets better / worse than 0.9.0 by 0.005 |  | 0 / 0 | 54 / 0 |

Changed by more than 0.005: 596_fri_c2_250_5 0.326 → 0.332; 690_visualizing_galaxy 0.953 → 0.962; 598_fri_c0_1000_25 0.874 → 0.884; 1201_BNG_breastTumor 0.084 → 0.095; 649_fri_c0_500_5 0.888 → 0.900; 590_fri_c0_1000_50 0.861 → 0.875; 588_fri_c4_1000_100 0.503 → 0.530; 658_fri_c3_250_25 0.157 → 0.202; 633_fri_c0_500_25 0.841 → 0.887; 605_fri_c2_250_25 0.325 → 0.371; 647_fri_c1_250_10 0.293 → 0.344; 644_fri_c4_250_25 0.143 → 0.199; 603_fri_c0_250_50 0.716 → 0.779; 653_fri_c0_250_25 0.718 → 0.783; 648_fri_c1_250_50 0.366 → 0.434; 623_fri_c4_1000_10 0.719 → 0.808; 650_fri_c0_500_50 0.804 → 0.898; 602_fri_c3_250_10 0.318 → 0.419; 615_fri_c4_250_10 0.348 → 0.460; 225_puma8NH 0.570 → 0.683; 657_fri_c2_250_10 0.192 → 0.308; 617_fri_c3_500_5 0.500 → 0.640; 613_fri_c3_250_5 0.478 → 0.670; 646_fri_c3_500_10 0.569 → 0.789; 616_fri_c4_500_50 0.289 → 0.525; 597_fri_c2_500_5 0.333 → 0.578; 608_fri_c3_1000_10 0.538 → 0.814; 628_fri_c3_1000_5 0.515 → 0.815; 645_fri_c3_500_50 0.320 → 0.640; 584_fri_c4_500_25 0.397 → 0.719; 631_fri_c1_500_5 0.417 → 0.749; 592_fri_c4_1000_25 0.447 → 0.822; 586_fri_c3_1000_25 0.479 → 0.859; 601_fri_c1_250_5 0.448 → 0.841; 582_fri_c1_500_25 0.327 → 0.732; 627_fri_c2_500_10 0.313 → 0.731; 604_fri_c4_500_10 0.413 → 0.836; 581_fri_c3_500_25 0.349 → 0.783; 557_analcatdata_apnea1 0.055 → 0.495; 618_fri_c3_1000_50 0.390 → 0.836; 606_fri_c2_1000_10 0.321 → 0.778; 599_fri_c2_1000_5 0.351 → 0.815; 607_fri_c4_1000_50 0.362 → 0.835; 626_fri_c2_500_50 0.228 → 0.703; 556_analcatdata_apnea2 0.026 → 0.503; 612_fri_c1_1000_5 0.399 → 0.885; 589_fri_c2_1000_25 0.284 → 0.788; 622_fri_c2_1000_50 0.271 → 0.777; 593_fri_c1_1000_10 0.322 → 0.843; 641_fri_c1_500_10 0.312 → 0.853; 637_fri_c1_500_50 0.207 → 0.777; 620_fri_c1_1000_25 0.284 → 0.868; 583_fri_c1_1000_50 0.288 → 0.886; 643_fri_c2_500_25 0.131 → 0.755.

### of them, outside the `fri_c` simulations: 60 datasets, 10 splits

| measure | 0.9.0 | 0.10.0 | 0.11.0 |
| :-- | --: | --: | --: |
| median R² | 0.690 | 0.690 | 0.690 |
| mean R² | 0.660 | 0.660 | **0.677** |
| median size, nodes | 56.0 | 55.2 | **55.0** |
| datasets better / worse than 0.9.0 by 0.005 |  | 0 / 0 | 5 / 0 |

Changed by more than 0.005: 690_visualizing_galaxy 0.953 → 0.962; 1201_BNG_breastTumor 0.084 → 0.095; 225_puma8NH 0.570 → 0.683; 557_analcatdata_apnea1 0.055 → 0.495; 556_analcatdata_apnea2 0.026 → 0.503.

### of them, the `fri_c` (Friedman) simulations: 62 datasets, 10 splits

| measure | 0.9.0 | 0.10.0 | 0.11.0 |
| :-- | --: | --: | --: |
| median R² | 0.378 | 0.378 | **0.781** |
| mean R² | 0.457 | 0.457 | **0.678** |
| median size, nodes | 56.2 | 55.8 | **36.0** |
| datasets better / worse than 0.9.0 by 0.005 |  | 0 / 0 | 49 / 0 |

Changed by more than 0.005: 596_fri_c2_250_5 0.326 → 0.332; 598_fri_c0_1000_25 0.874 → 0.884; 649_fri_c0_500_5 0.888 → 0.900; 590_fri_c0_1000_50 0.861 → 0.875; 588_fri_c4_1000_100 0.503 → 0.530; 658_fri_c3_250_25 0.157 → 0.202; 633_fri_c0_500_25 0.841 → 0.887; 605_fri_c2_250_25 0.325 → 0.371; 647_fri_c1_250_10 0.293 → 0.344; 644_fri_c4_250_25 0.143 → 0.199; 603_fri_c0_250_50 0.716 → 0.779; 653_fri_c0_250_25 0.718 → 0.783; 648_fri_c1_250_50 0.366 → 0.434; 623_fri_c4_1000_10 0.719 → 0.808; 650_fri_c0_500_50 0.804 → 0.898; 602_fri_c3_250_10 0.318 → 0.419; 615_fri_c4_250_10 0.348 → 0.460; 657_fri_c2_250_10 0.192 → 0.308; 617_fri_c3_500_5 0.500 → 0.640; 613_fri_c3_250_5 0.478 → 0.670; 646_fri_c3_500_10 0.569 → 0.789; 616_fri_c4_500_50 0.289 → 0.525; 597_fri_c2_500_5 0.333 → 0.578; 608_fri_c3_1000_10 0.538 → 0.814; 628_fri_c3_1000_5 0.515 → 0.815; 645_fri_c3_500_50 0.320 → 0.640; 584_fri_c4_500_25 0.397 → 0.719; 631_fri_c1_500_5 0.417 → 0.749; 592_fri_c4_1000_25 0.447 → 0.822; 586_fri_c3_1000_25 0.479 → 0.859; 601_fri_c1_250_5 0.448 → 0.841; 582_fri_c1_500_25 0.327 → 0.732; 627_fri_c2_500_10 0.313 → 0.731; 604_fri_c4_500_10 0.413 → 0.836; 581_fri_c3_500_25 0.349 → 0.783; 618_fri_c3_1000_50 0.390 → 0.836; 606_fri_c2_1000_10 0.321 → 0.778; 599_fri_c2_1000_5 0.351 → 0.815; 607_fri_c4_1000_50 0.362 → 0.835; 626_fri_c2_500_50 0.228 → 0.703; 612_fri_c1_1000_5 0.399 → 0.885; 589_fri_c2_1000_25 0.284 → 0.788; 622_fri_c2_1000_50 0.271 → 0.777; 593_fri_c1_1000_10 0.322 → 0.843; 641_fri_c1_500_10 0.312 → 0.853; 637_fri_c1_500_50 0.207 → 0.777; 620_fri_c1_1000_25 0.284 → 0.868; 583_fri_c1_1000_50 0.288 → 0.886; 643_fri_c2_500_25 0.131 → 0.755.

### SRBench 2025 black box: 12 datasets, 5 splits

| measure | 0.9.0 | 0.10.0 | 0.11.0 |
| :-- | --: | --: | --: |
| median R² | 0.499 | 0.499 | **0.567** |
| mean R² | 0.513 | 0.513 | **0.563** |
| median size, nodes | 57.5 | **57.0** | **57.0** |
| datasets better / worse than 0.9.0 by 0.005 |  | 0 / 0 | 3 / 0 |

Changed by more than 0.005: 650_fri_c0_500_50 0.851 → 0.904; 557_analcatdata_apnea1 -0.002 → 0.110; 606_fri_c2_1000_10 0.324 → 0.768.

### SRBench 2025 first principles: 13 datasets, 5 splits

| measure | 0.9.0 | 0.10.0 | 0.11.0 |
| :-- | --: | --: | --: |
| median R² | **0.975** | **0.975** | 0.974 |
| mean R² | **0.831** | **0.831** | 0.827 |
| median size, nodes | **15.0** | **15.0** | 16.0 |
| datasets better / worse than 0.9.0 by 0.005 |  | 0 / 0 | 0 / 1 |

Changed by more than 0.005: first_principles_newton 0.993 → 0.953.

## Accuracy when tuned as SRBench tunes

SRBench 2025, five splits: six settings by cross-validation on three folds (two on Kepler's four rows), then one refit. 0.10.0 ran as 0.9.1.dev0, its development version.

### SRBench 2025 black box: 12 datasets

| measure | 0.9.0 | 0.10.0 | 0.11.0 |
| :-- | --: | --: | --: |
| median R² | 0.671 | 0.671 | **0.679** |
| mean R² | 0.619 | 0.619 | **0.628** |
| median size, nodes | 184.5 | 184.5 | 184.5 |
| datasets better / worse than 0.9.0 by 0.005 |  | 0 / 0 | 3 / 0 |

### SRBench 2025 first principles: 13 datasets

| measure | 0.9.0 | 0.10.0 | 0.11.0 |
| :-- | --: | --: | --: |
| median R² | 0.975 | 0.975 | 0.975 |
| mean R² | 0.839 | 0.839 | 0.839 |
| median size, nodes | **16.0** | **16.0** | 18.0 |
| datasets better / worse than 0.9.0 by 0.005 |  | 0 / 0 | 0 / 0 |

## Fit time

Median CPU seconds of one fit, the releases taking turns on the same cores, and the geometric mean of the ratios to 0.9.0.

| fits | 0.9.0 | 0.10.0 | 0.11.0 | 0.10.0 / 0.9.0 | 0.11.0 / 0.9.0 |
| :-- | --: | --: | --: | --: | --: |
| 33 laws, default settings | **1.85** | 1.94 | 2.56 | 1.00 | 1.38 |
| the same at noise 0.1 | **1.82** | 1.89 | 2.52 | 1.01 | 1.33 |
| 33 laws, `max_depth=3` | **4.98** | 5.07 | 5.27 | 0.98 | 1.08 |
| the same at noise 0.1 | **4.91** | 5.14 | 5.60 | 1.02 | 1.08 |
| 122 black-box datasets, default settings | **0.38** | 0.39 | 0.44 | 1.01 | 1.20 |
