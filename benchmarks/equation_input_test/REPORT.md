# input_test="equation" against the default and input_test=True

The studies of `benchmarks/release_comparison/` (its data, rows, splits, seeds and measures), each item fitted with the three settings on one shared search, at beamfeat 0.8.2 plus the option. `equation` is for regression only, so it is not fitted on breast_cancer. Values are mean ± SE over items. `python report.py` writes this file from `results/`; `PROVENANCE.md` says how they were made.

## 1. Planted-law designs (20 cells x 50 seeds)

FDR marginal = terms built only from columns outside a*b/c (the guarantee's sense); conditional = terms using any column outside it (riders), the proxy included, which is associated with y. Power = a term whose correlation with a*b/c is at least 0.999 printed. R² on 2,000 held-out rows.

| design | setting | terms | FDR marginal | FDR conditional | power | held-out R² |
| :-- | --: | --: | --: | --: | --: | --: |
| planted_snr1 n300 | default | 26.410 ± 0.741 | 0.000 ± 0.000 | 0.724 ± 0.010 | 0.780 ± 0.042 | 0.476 ± 0.002 |
| planted_snr1 n300 | input_test | 7.150 ± 0.343 | 0.000 ± 0.000 | 0.041 ± 0.009 | 0.810 ± 0.039 | 0.485 ± 0.002 |
| planted_snr1 n300 | equation | 7.140 ± 0.451 | 0.000 ± 0.000 | 0.040 ± 0.015 | 0.770 ± 0.042 | 0.478 ± 0.004 |
| planted_snr1 n1000 | default | 9.910 ± 0.357 | 0.000 ± 0.000 | 0.693 ± 0.015 | 1.000 ± 0.000 | 0.487 ± 0.002 |
| planted_snr1 n1000 | input_test | 3.790 ± 0.200 | 0.000 ± 0.000 | 0.081 ± 0.014 | 1.000 ± 0.000 | 0.492 ± 0.002 |
| planted_snr1 n1000 | equation | 3.510 ± 0.202 | 0.000 ± 0.000 | 0.027 ± 0.012 | 1.000 ± 0.000 | 0.493 ± 0.002 |
| planted_snr3 n300 | default | 6.110 ± 0.322 | 0.000 ± 0.000 | 0.601 ± 0.022 | 1.000 ± 0.000 | 0.895 ± 0.001 |
| planted_snr3 n300 | input_test | 2.760 ± 0.130 | 0.000 ± 0.000 | 0.069 ± 0.014 | 1.000 ± 0.000 | 0.898 ± 0.001 |
| planted_snr3 n300 | equation | 2.510 ± 0.108 | 0.000 ± 0.000 | 0.011 ± 0.006 | 1.000 ± 0.000 | 0.898 ± 0.001 |
| planted_snr3 n1000 | default | 1.740 ± 0.086 | 0.000 ± 0.000 | 0.243 ± 0.028 | 1.000 ± 0.000 | 0.898 ± 0.001 |
| planted_snr3 n1000 | input_test | 1.280 ± 0.047 | 0.000 ± 0.000 | 0.038 ± 0.013 | 1.000 ± 0.000 | 0.899 ± 0.001 |
| planted_snr3 n1000 | equation | 1.230 ± 0.045 | 0.000 ± 0.000 | 0.005 ± 0.005 | 1.000 ± 0.000 | 0.899 ± 0.001 |
| proxy_snr1 n300 | default | 27.960 ± 0.785 | 0.000 ± 0.000 | 0.777 ± 0.008 | 0.790 ± 0.041 | 0.475 ± 0.002 |
| proxy_snr1 n300 | input_test | 8.360 ± 0.363 | 0.000 ± 0.000 | 0.306 ± 0.018 | 0.780 ± 0.042 | 0.483 ± 0.002 |
| proxy_snr1 n300 | equation | 8.500 ± 0.629 | 0.000 ± 0.000 | 0.236 ± 0.026 | 0.730 ± 0.045 | 0.477 ± 0.004 |
| proxy_snr1 n1000 | default | 9.720 ± 0.420 | 0.000 ± 0.000 | 0.692 ± 0.015 | 0.990 ± 0.010 | 0.487 ± 0.002 |
| proxy_snr1 n1000 | input_test | 4.220 ± 0.205 | 0.000 ± 0.000 | 0.266 ± 0.021 | 0.990 ± 0.010 | 0.492 ± 0.002 |
| proxy_snr1 n1000 | equation | 3.500 ± 0.173 | 0.000 ± 0.000 | 0.102 ± 0.019 | 0.990 ± 0.010 | 0.492 ± 0.002 |
| proxy_snr3 n300 | default | 6.190 ± 0.323 | 0.000 ± 0.000 | 0.614 ± 0.019 | 1.000 ± 0.000 | 0.896 ± 0.001 |
| proxy_snr3 n300 | input_test | 3.260 ± 0.159 | 0.000 ± 0.000 | 0.240 ± 0.024 | 1.000 ± 0.000 | 0.898 ± 0.001 |
| proxy_snr3 n300 | equation | 2.750 ± 0.125 | 0.000 ± 0.000 | 0.093 ± 0.018 | 1.000 ± 0.000 | 0.898 ± 0.001 |
| proxy_snr3 n1000 | default | 1.730 ± 0.080 | 0.000 ± 0.000 | 0.254 ± 0.028 | 1.000 ± 0.000 | 0.898 ± 0.001 |
| proxy_snr3 n1000 | input_test | 1.340 ± 0.054 | 0.000 ± 0.000 | 0.075 ± 0.018 | 1.000 ± 0.000 | 0.899 ± 0.001 |
| proxy_snr3 n1000 | equation | 1.200 ± 0.043 | 0.000 ± 0.000 | 0.005 ± 0.005 | 1.000 ± 0.000 | 0.899 ± 0.001 |

Global null, fits printing any term: **default** 2/200; **input_test** 2/200; **equation** 2/200

## 2. Search stress (3 laws x 3 input kinds x p in {20, 100}, 10 seeds)

| law | setting | exact | distractor terms | terms | R² vs law |
| :-- | --: | --: | --: | --: | --: |
| pair p=20 | default | 1.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| pair p=20 | input_test | 1.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| pair p=20 | equation | 1.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| pair p=100 | default | 1.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| pair p=100 | input_test | 1.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| pair p=100 | equation | 1.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| pair_plus p=20 | default | 1.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| pair_plus p=20 | input_test | 1.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| pair_plus p=20 | equation | 1.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| pair_plus p=100 | default | 1.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| pair_plus p=100 | input_test | 1.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| pair_plus p=100 | equation | 1.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| triple p=20 | default | 1.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| triple p=20 | input_test | 1.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| triple p=20 | equation | 1.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| triple p=100 | default | 1.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| triple p=100 | input_test | 1.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| triple p=100 | equation | 1.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |

## 3. Feynman panel (12 laws x 5 draws)

| setting | solved | exact | terms | R² |
| :-- | --: | --: | --: | --: |
| default | 0.833 ± 0.049 | 0.889 ± 0.047 | 1.717 ± 0.237 | 0.997 ± 0.001 |
| input_test | 0.833 ± 0.049 | 0.889 ± 0.047 | 1.683 ± 0.212 | 0.997 ± 0.001 |
| equation | 0.833 ± 0.049 | 0.889 ± 0.047 | 1.717 ± 0.237 | 0.997 ± 0.001 |

## 4. Suite (25 datasets x 5 splits): held-out score (terms)

| dataset | kind | default | input_test | equation | false-feature rate default / input_test / equation |
| :-- | --: | --: | --: | --: | --: |
| distractors_noise05 | synthetic | 0.998 (1.0) | 0.998 (1.0) | 0.998 (1.0) | 0.00 / 0.00 / 0.00 |
| distractors_noise25 | synthetic | 0.946 (1.8) | 0.947 (1.4) | 0.947 (1.4) | 0.00 / 0.00 / 0.00 |
| distractors_noise50 | synthetic | 0.808 (11.0) | 0.813 (4.8) | 0.816 (3.8) | 0.00 / 0.00 / 0.00 |
| friedman1 | synthetic | 0.796 (11.8) | 0.800 (11.4) | 0.800 (11.4) | nan / nan / nan |
| heavy_tail_t2 | synthetic | 0.965 (1.2) | 0.965 (1.0) | 0.965 (1.0) | 0.00 / 0.00 / 0.00 |
| inverse_square | synthetic | 1.000 (1.0) | 1.000 (1.0) | 1.000 (1.0) | 0.00 / 0.00 / 0.00 |
| log_linear | synthetic | 0.999 (3.2) | 0.999 (3.2) | 0.999 (3.2) | 0.00 / 0.00 / 0.00 |
| physics_kinetic | synthetic | 1.000 (1.0) | 1.000 (1.0) | 1.000 (1.0) | 0.00 / 0.00 / 0.00 |
| product | synthetic | 1.000 (1.0) | 1.000 (1.0) | 1.000 (1.0) | 0.00 / 0.00 / 0.00 |
| purely_linear | synthetic | 1.000 (3.0) | 1.000 (3.0) | 1.000 (3.0) | nan / nan / nan |
| quadratic | synthetic | 1.000 (1.0) | 1.000 (1.0) | 1.000 (1.0) | 0.00 / 0.00 / 0.00 |
| ratio | synthetic | 1.000 (1.0) | 1.000 (1.0) | 1.000 (1.0) | 0.00 / 0.00 / 0.00 |
| small_n120 | synthetic | 0.990 (1.6) | 0.991 (2.0) | 0.991 (2.0) | 0.00 / 0.00 / 0.00 |
| small_n240 | synthetic | 0.989 (1.2) | 0.989 (1.0) | 0.989 (1.0) | 0.00 / 0.00 / 0.00 |
| sparse_10col | synthetic | 1.000 (1.0) | 1.000 (1.0) | 1.000 (1.0) | 0.00 / 0.00 / 0.00 |
| sqrt_ratio | synthetic | 0.997 (2.4) | 0.997 (2.4) | 0.997 (2.4) | 0.00 / 0.00 / 0.00 |
| three_way | synthetic | 1.000 (1.0) | 1.000 (1.0) | 1.000 (1.0) | 0.00 / 0.00 / 0.00 |
| threshold_step | synthetic | 0.841 (12.0) | 0.814 (2.4) | 0.814 (2.4) | nan / nan / nan |
| breast_cancer | real | 0.971 (25.8) | 0.963 (19.4) | — |  |
| california_housing | real | 0.690 (21.2) | 0.688 (16.2) | 0.689 (21.0) |  |
| diabetes | real | 0.433 (6.6) | 0.425 (6.6) | 0.422 (4.8) |  |
| diamonds | real | 0.852 (3.4) | 0.825 (1.8) | 0.854 (3.0) |  |
| mpg | real | 0.868 (9.4) | 0.866 (6.4) | 0.863 (8.2) |  |
| penguins | real | 0.803 (7.8) | 0.787 (5.0) | 0.803 (7.8) |  |
| tips | real | 0.472 (8.6) | 0.411 (4.2) | 0.480 (7.0) |  |

## 5. High-dimensional real data (5 splits): held-out score (terms)

| dataset | default | input_test | equation |
| :-- | --: | --: | --: |
| communities | 0.647 (11.6) | 0.647 (11.6) | 0.639 (5.6) |
| superconduct | 0.747 (18.8) | 0.747 (18.8) | 0.743 (16.0) |
| tecator | 0.992 (3.0) | 0.991 (3.0) | 0.991 (2.4) |
| eyedata | 0.321 (30.6) | 0.284 (23.8) | 0.321 (30.6) |
| riboflavin | 0.516 (18.6) | 0.472 (9.0) | 0.516 (18.6) |

## 6. Junk columns (y = x0*x1 + noise, 10 junk columns, 20 seeds)

| junk | setting | junk equation | junk terms | terms | R² |
| :-- | --: | --: | --: | --: | --: |
| independent | default | 0.650 ± 0.109 | 0.950 ± 0.256 | 1.950 ± 0.223 | 0.942 ± 0.001 |
| independent | input_test | 0.100 ± 0.069 | 0.100 ± 0.069 | 1.650 ± 0.264 | 0.942 ± 0.001 |
| independent | equation | 0.050 ± 0.050 | 0.050 ± 0.050 | 1.600 ± 0.266 | 0.942 ± 0.001 |
| correlated | default | 0.700 ± 0.105 | 1.050 ± 0.211 | 1.950 ± 0.198 | 0.942 ± 0.001 |
| correlated | input_test | 0.200 ± 0.092 | 0.450 ± 0.235 | 1.850 ± 0.327 | 0.941 ± 0.001 |
| correlated | equation | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.700 ± 0.272 | 0.942 ± 0.001 |

## 7. Paired effects against the default (same items; mean difference ± SE)

| setting | Δ cond. FDR (snr 1) | Δ cond. FDR (snr 3) | Δ R² (snr 1) | Δ power (snr 1) | stress Δ exact | feynman Δ exact | suite Δ score (synthetic) | suite Δ score (real) | highdim Δ score | junk Δ junk eqs |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| input_test | -0.548 ± 0.010 | -0.322 ± 0.015 | 0.006 ± 0.000 | 0.005 ± 0.007 | 0.000 ± 0.000 | 0.000 ± 0.000 | -0.001 ± 0.001 | -0.018 ± 0.008 | -0.016 ± 0.009 | -0.525 ± 0.080 |
| equation | -0.621 ± 0.011 | -0.399 ± 0.015 | 0.004 ± 0.001 | -0.018 ± 0.010 | 0.000 ± 0.000 | 0.000 ± 0.000 | -0.001 ± 0.001 | -0.001 ± 0.002 | -0.002 ± 0.001 | -0.650 ± 0.076 |

## 8. Summary

Real datasets: the 7 real suite sets and the 5 high-dimensional sets; better / same / worse = 5-split mean held-out score moved by more than 0.005. Time and memory: geometric means over the 8 perf items, 3 repetitions, each fit in a fresh process.

| option | real datasets: better / same / worse | worst real change | mean terms on real data | riders at snr 1 (Δ cond. FDR) | time (× default) | memory (× default) |
| :-- | --: | --: | --: | --: | --: | --: |
| input_test | 0 / 5 / 7 (of 12) | tips -0.062 | 13.8 → 10.5 | -0.548 | 4.28 | 1.62 |
| equation | 1 / 7 / 3 (of 11) | diabetes -0.011 | 12.7 → 11.4 | -0.621 | 2.14 | 1.30 |
