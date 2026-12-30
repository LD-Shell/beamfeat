# The equation input test on classification

Why `input_test="equation"` is for regression only. `equation` here is the same test with a frozen logistic model, as beamfeat prints it, and log-loss on the selection rows as the statistic (`prototype.py`); beamfeat does not offer it. The three settings are fitted on the same rows, splits and seeds, the search shared. Accuracy and log-loss on 2,000 held-out rows (designs) or 30% test rows (real). Mean ± SE.

## Global null (labels independent of X; 5 cells x 30 seeds)

Fits printing any term: **default** 0/150; **input_test** 0/150; **equation** 0/150

## Planted designs (a = 1 weak, a = 4 strong; k = 5 and 20 junk pooled; 30 seeds)

FDR marginal counts the terms built only from columns outside the law; the three terms behind its two nonzero entries read the proxy, which is associated with the label. The labels' cut-off is a quantile of the training and test signal together.

| design | setting | terms | FDR marginal | FDR conditional (riders) | true term | accuracy | log-loss |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| planted_a1 n300 | default | 25.250 ± 1.086 | 0.000 ± 0.000 | 0.820 ± 0.015 | 0.217 ± 0.054 | 0.659 ± 0.002 | 0.626 ± 0.002 |
| planted_a1 n300 | input_test | 9.917 ± 1.268 | 0.000 ± 0.000 | 0.345 ± 0.054 | 0.200 ± 0.052 | 0.661 ± 0.003 | 0.615 ± 0.003 |
| planted_a1 n300 | equation | 11.217 ± 1.370 | 0.000 ± 0.000 | 0.354 ± 0.055 | 0.167 ± 0.049 | 0.659 ± 0.003 | 0.618 ± 0.003 |
| planted_a1 n1000 | default | 14.533 ± 0.703 | 0.000 ± 0.000 | 0.729 ± 0.017 | 0.350 ± 0.062 | 0.677 ± 0.001 | 0.596 ± 0.001 |
| planted_a1 n1000 | input_test | 4.533 ± 0.306 | 0.000 ± 0.000 | 0.051 ± 0.015 | 0.383 ± 0.063 | 0.680 ± 0.001 | 0.590 ± 0.001 |
| planted_a1 n1000 | equation | 4.483 ± 0.292 | 0.000 ± 0.000 | 0.025 ± 0.011 | 0.383 ± 0.063 | 0.680 ± 0.001 | 0.590 ± 0.001 |
| planted_a4 n300 | default | 24.367 ± 0.744 | 0.000 ± 0.000 | 0.754 ± 0.012 | 0.333 ± 0.061 | 0.861 ± 0.001 | 0.317 ± 0.003 |
| planted_a4 n300 | input_test | 6.817 ± 0.442 | 0.000 ± 0.000 | 0.092 ± 0.018 | 0.350 ± 0.062 | 0.869 ± 0.001 | 0.300 ± 0.002 |
| planted_a4 n300 | equation | 7.033 ± 0.472 | 0.000 ± 0.000 | 0.031 ± 0.013 | 0.350 ± 0.062 | 0.870 ± 0.001 | 0.298 ± 0.002 |
| planted_a4 n1000 | default | 13.000 ± 0.598 | 0.000 ± 0.000 | 0.622 ± 0.022 | 0.317 ± 0.061 | 0.870 ± 0.001 | 0.295 ± 0.002 |
| planted_a4 n1000 | input_test | 5.050 ± 0.345 | 0.000 ± 0.000 | 0.055 ± 0.016 | 0.267 ± 0.058 | 0.871 ± 0.001 | 0.295 ± 0.002 |
| planted_a4 n1000 | equation | 4.983 ± 0.360 | 0.000 ± 0.000 | 0.022 ± 0.012 | 0.283 ± 0.059 | 0.872 ± 0.001 | 0.294 ± 0.002 |
| proxy_a1 n300 | default | 26.183 ± 1.033 | 0.000 ± 0.000 | 0.847 ± 0.014 | 0.250 ± 0.056 | 0.662 ± 0.002 | 0.622 ± 0.002 |
| proxy_a1 n300 | input_test | 10.133 ± 1.238 | 0.000 ± 0.000 | 0.506 ± 0.044 | 0.233 ± 0.055 | 0.665 ± 0.002 | 0.610 ± 0.003 |
| proxy_a1 n300 | equation | 15.783 ± 1.537 | 0.000 ± 0.000 | 0.600 ± 0.052 | 0.200 ± 0.052 | 0.663 ± 0.002 | 0.616 ± 0.002 |
| proxy_a1 n1000 | default | 14.083 ± 0.717 | 0.000 ± 0.000 | 0.766 ± 0.015 | 0.300 ± 0.060 | 0.677 ± 0.001 | 0.594 ± 0.001 |
| proxy_a1 n1000 | input_test | 5.000 ± 0.358 | 0.000 ± 0.000 | 0.340 ± 0.029 | 0.317 ± 0.061 | 0.680 ± 0.001 | 0.589 ± 0.001 |
| proxy_a1 n1000 | equation | 4.183 ± 0.377 | 0.000 ± 0.000 | 0.148 ± 0.037 | 0.317 ± 0.061 | 0.681 ± 0.001 | 0.589 ± 0.001 |
| proxy_a4 n300 | default | 24.450 ± 0.699 | 0.002 ± 0.002 | 0.791 ± 0.012 | 0.300 ± 0.060 | 0.864 ± 0.001 | 0.311 ± 0.002 |
| proxy_a4 n300 | input_test | 8.700 ± 0.479 | 0.000 ± 0.000 | 0.386 ± 0.023 | 0.250 ± 0.056 | 0.870 ± 0.001 | 0.299 ± 0.002 |
| proxy_a4 n300 | equation | 6.450 ± 0.419 | 0.000 ± 0.000 | 0.099 ± 0.025 | 0.283 ± 0.059 | 0.870 ± 0.001 | 0.298 ± 0.002 |
| proxy_a4 n1000 | default | 15.033 ± 0.718 | 0.001 ± 0.001 | 0.732 ± 0.016 | 0.167 ± 0.049 | 0.871 ± 0.001 | 0.296 ± 0.002 |
| proxy_a4 n1000 | input_test | 7.233 ± 0.515 | 0.000 ± 0.000 | 0.479 ± 0.026 | 0.167 ± 0.049 | 0.871 ± 0.001 | 0.295 ± 0.002 |
| proxy_a4 n1000 | equation | 4.983 ± 0.397 | 0.000 ± 0.000 | 0.211 ± 0.035 | 0.200 ± 0.052 | 0.871 ± 0.001 | 0.295 ± 0.002 |
| three_a1 n300 | default | 29.133 ± 1.431 | 0.000 ± 0.000 | 0.746 ± 0.016 | 0.467 ± 0.093 | 0.482 ± 0.003 | 1.032 ± 0.005 |
| three_a1 n300 | input_test | 6.467 ± 0.913 | 0.000 ± 0.000 | 0.075 ± 0.034 | 0.367 ± 0.089 | 0.498 ± 0.003 | 0.988 ± 0.004 |
| three_a1 n300 | equation | 10.200 ± 1.535 | 0.000 ± 0.000 | 0.168 ± 0.058 | 0.433 ± 0.092 | 0.489 ± 0.004 | 1.001 ± 0.006 |
| three_a1 n1000 | default | 13.500 ± 0.963 | 0.000 ± 0.000 | 0.633 ± 0.027 | 0.367 ± 0.089 | 0.507 ± 0.002 | 0.972 ± 0.002 |
| three_a1 n1000 | input_test | 5.167 ± 0.465 | 0.000 ± 0.000 | 0.049 ± 0.023 | 0.467 ± 0.093 | 0.512 ± 0.002 | 0.965 ± 0.002 |
| three_a1 n1000 | equation | 5.300 ± 0.465 | 0.000 ± 0.000 | 0.048 ± 0.027 | 0.433 ± 0.092 | 0.511 ± 0.002 | 0.965 ± 0.002 |
| three_a4 n300 | default | 19.267 ± 1.145 | 0.000 ± 0.000 | 0.666 ± 0.024 | 0.267 ± 0.082 | 0.752 ± 0.003 | 0.557 ± 0.005 |
| three_a4 n300 | input_test | 6.967 ± 0.543 | 0.000 ± 0.000 | 0.055 ± 0.020 | 0.333 ± 0.088 | 0.762 ± 0.002 | 0.535 ± 0.004 |
| three_a4 n300 | equation | 7.033 ± 0.709 | 0.000 ± 0.000 | 0.055 ± 0.028 | 0.367 ± 0.089 | 0.762 ± 0.002 | 0.537 ± 0.004 |
| three_a4 n1000 | default | 11.000 ± 0.983 | 0.000 ± 0.000 | 0.559 ± 0.041 | 0.133 ± 0.063 | 0.763 ± 0.002 | 0.532 ± 0.003 |
| three_a4 n1000 | input_test | 4.667 ± 0.494 | 0.000 ± 0.000 | 0.122 ± 0.037 | 0.133 ± 0.063 | 0.765 ± 0.002 | 0.529 ± 0.003 |
| three_a4 n1000 | equation | 4.500 ± 0.552 | 0.000 ± 0.000 | 0.031 ± 0.017 | 0.133 ± 0.063 | 0.765 ± 0.002 | 0.529 ± 0.003 |

## Paired effects against the default, all planted cells

| setting | Δ riders | Δ accuracy | Δ log-loss | Δ true term |
| :-- | --: | --: | --: | --: |
| input_test | -0.496 ± 0.011 | 0.004 ± 0.000 | -0.010 ± 0.001 | -0.003 ± 0.012 |
| equation | -0.572 ± 0.012 | 0.003 ± 0.000 | -0.009 ± 0.001 | 0.002 ± 0.013 |

## Real classification data (5 splits): accuracy / log-loss (terms)

| dataset | default | input_test | equation |
| :-- | --: | --: | --: |
| breast_cancer | 0.971 / 0.077 (25.8) | 0.963 / 0.083 (19.4) | 0.951 / 0.121 (3.8) |
| diamonds_cut | 0.672 / 0.874 (21.8) | 0.637 / 0.993 (9.0) | 0.631 / 0.978 (9.0) |
| digits | 0.857 / 0.487 (17.0) | 0.873 / 0.439 (18.6) | 0.816 / 0.581 (14.2) |
| iris | 0.973 / 0.113 (7.6) | 0.964 / 0.135 (6.0) | 0.964 / 0.140 (5.8) |
| mpg_origin | 0.768 / 0.497 (32.4) | 0.753 / 0.502 (12.4) | 0.766 / 0.506 (27.6) |
| penguins_species | 0.977 / 0.086 (7.8) | 0.986 / 0.064 (7.0) | 0.975 / 0.095 (4.8) |
| wine | 0.956 / 0.114 (16.6) | 0.952 / 0.122 (9.4) | 0.930 / 0.169 (6.8) |

Accuracy against the default, better / same / worse (5-split mean moved by more than 0.005):

| setting | better / same / worse | worst |
| :-- | --: | --: |
| input_test | 2 / 1 / 4 | diamonds_cut -0.035 |
| equation | 0 / 2 / 5 | digits -0.041 |

Total fit seconds (shared search, busy machine): default 995, input_test 14896, equation 3633
