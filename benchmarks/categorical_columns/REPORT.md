# categorical_columns against the default

Default: category codes enter as numbers. `categorical_columns` names the columns PMLB's metadata types as categorical (at most 100 values on the training rows). As built, each also enters as one indicator `[x = c]` per value, beside the column (`categorical_keep`); a first version put the indicators in place of the column (`categorical`, commit 113f979, not shipped). Same splits, same seeds; beamfeat otherwise at its defaults. Better / worse: the median held-out score over the splits moves by more than 0.005.

The two apnea tables repeat 25 pairs of codes over 19 subjects, and the random splits put rows of every subject on both sides: their scores are for new rows of known subjects.

## Summary

| task | setting | datasets | better / same / worse | median Δ | worst Δ | best Δ | time, median ratio |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| regression | first version: indicators in place of the column | 20 | 4 / 6 / 10 | -0.005 | -0.097 | +0.892 | 1.46× |
| regression | as built: indicators beside the column | 20 | 7 / 9 / 4 | -0.000 | -0.062 | +0.892 | 1.84× |
| classification | first version: indicators in place of the column | 51 | 11 / 29 / 11 | +0.000 | -0.083 | +0.169 | 1.13× |
| classification | as built: indicators beside the column | 51 | 13 / 26 / 12 | +0.000 | -0.033 | +0.169 | 1.25× |

## regression (20 datasets, r2, median over the splits)

| dataset | categorical columns | default | first version: indicators in place of the column | as built: indicators beside the column | terms (default / categorical / categorical_keep) |
| :-- | --: | --: | --: | --: | --: |
| 229_pwLinear | 9 | 0.831 | 0.784 (-0.048) | 0.770 (-0.062) | 10 / 16 / 12 |
| 485_analcatdata_vehicle | 1 | 0.611 | 0.570 (-0.041) | 0.564 (-0.047) | 8 / 11 / 11 |
| 215_2dplanes | 9 | 0.931 | 0.880 (-0.050) | 0.885 (-0.046) | 9 / 13 / 16 |
| 706_sleuth_case1202 | 1 | 0.534 | 0.481 (-0.053) | 0.494 (-0.040) | 25 / 16 / 18 |
| solar_flare | 5 | 0.131 | 0.129 (-0.001) | 0.126 (-0.005) | 24 / 16 / 17 |
| first_principles_rydberg | 2 | 0.998 | 0.959 (-0.039) | 0.994 (-0.004) | 3 / 6 / 3 |
| 1027_ESL | 4 | 0.855 | 0.783 (-0.072) | 0.853 (-0.001) | 5 / 11 / 6 |
| 344_mv | 1 | 0.992 | 0.991 (-0.000) | 0.991 (-0.001) | 6 / 6 / 5 |
| 663_rabe_266 | 1 | 0.996 | 0.899 (-0.097) | 0.996 (-0.001) | 4 / 8 / 4 |
| 523_analcatdata_neavote | 2 | 0.937 | 0.928 (-0.009) | 0.937 (-0.000) | 2 / 2 / 2 |
| 519_vinnie | 1 | 0.764 | 0.768 (+0.004) | 0.764 (-0.000) | 2 / 3 / 4 |
| 201_pol | 22 | 0.680 | 0.680 (+0.000) | 0.680 (+0.000) | 16 / 16 / 16 |
| 1193_BNG_lowbwt | 3 | 0.578 | 0.579 (+0.001) | 0.582 (+0.004) | 8 / 7 / 7 |
| 1028_SWD | 9 | 0.407 | 0.407 (+0.000) | 0.419 (+0.012) | 14 / 10 / 13 |
| 1029_LEV | 4 | 0.542 | 0.520 (-0.023) | 0.557 (+0.014) | 7 / 10 / 9 |
| auto_insurance_losses | 6 | 0.418 | 0.480 (+0.063) | 0.435 (+0.018) | 26 / 16 / 18 |
| auto_insurance_price | 5 | 0.735 | 0.835 (+0.099) | 0.846 (+0.111) | 21 / 16 / 18 |
| 210_cloud | 1 | 0.624 | 0.588 (-0.037) | 0.744 (+0.120) | 9 / 10 / 10 |
| 557_analcatdata_apnea1 | 2 | -0.007 | 0.857 (+0.865) | 0.859 (+0.866) | 0 / 6 / 6 |
| 556_analcatdata_apnea2 | 2 | -0.010 | 0.883 (+0.892) | 0.883 (+0.892) | 0 / 6 / 6 |

## classification (51 datasets, accuracy, median over the splits)

| dataset | categorical columns | default | first version: indicators in place of the column | as built: indicators beside the column | terms (default / categorical / categorical_keep) |
| :-- | --: | --: | --: | --: | --: |
| backache | 4 | 0.867 | 0.856 (-0.011) | 0.833 (-0.033) | 5 / 4 / 2 |
| breast_cancer | 6 | 0.764 | 0.729 (-0.035) | 0.736 (-0.028) | 28 / 13 / 22 |
| hepatitis | 10 | 0.821 | 0.795 (-0.026) | 0.795 (-0.026) | 19 / 18 / 13 |
| lymphography | 9 | 0.824 | 0.811 (-0.014) | 0.811 (-0.014) | 27 / 21 / 24 |
| profb | 2 | 0.693 | 0.682 (-0.012) | 0.682 (-0.012) | 12 / 15 / 14 |
| balance_scale | 4 | 0.955 | 0.873 (-0.083) | 0.946 (-0.010) | 16 / 10 / 19 |
| congressional_voting_records | 16 | 0.954 | 0.959 (+0.005) | 0.945 (-0.009) | 11 / 16 / 12 |
| credit_approval_australia | 5 | 0.866 | 0.854 (-0.012) | 0.857 (-0.009) | 13 / 13 / 14 |
| churn | 2 | 0.918 | 0.910 (-0.008) | 0.909 (-0.008) | 23 / 23 / 21 |
| tic_tac_toe | 9 | 0.727 | 0.725 (-0.002) | 0.719 (-0.008) | 22 / 11 / 10 |
| contraceptive_method | 1 | 0.561 | 0.554 (-0.007) | 0.553 (-0.008) | 19 / 20 / 22 |
| chess | 1 | 0.951 | 0.949 (-0.002) | 0.946 (-0.005) | 16 / 14 / 14 |
| GAMETES_Heterogeneity_20atts_1600_Het_0.4_0.2_75_EDM_2_001 | 19 | 0.741 | 0.739 (-0.002) | 0.738 (-0.004) | 17 / 12 / 8 |
| allbp | 4 | 0.968 | 0.967 (-0.001) | 0.966 (-0.002) | 14 / 14 / 16 |
| allhyper | 4 | 0.977 | 0.976 (-0.001) | 0.976 (-0.002) | 22 / 20 / 22 |
| hypothyroid | 1 | 0.954 | 0.957 (+0.003) | 0.953 (-0.001) | 10 / 12 / 8 |
| breast_cancer_wisconsin_original | 0 | 0.971 | 0.971 (+0.000) | 0.971 (+0.000) | 10 / 10 / 10 |
| dis | 4 | 0.984 | 0.984 (+0.000) | 0.984 (+0.000) | 3 / 2 / 2 |
| car_evaluation | 0 | 0.921 | 0.921 (+0.000) | 0.921 (+0.000) | 14 / 14 / 14 |
| biomed | 1 | 0.906 | 0.906 (+0.000) | 0.906 (+0.000) | 34 / 34 / 36 |
| monk2 | 4 | 0.656 | 0.656 (+0.000) | 0.656 (+0.000) | 0 / 2 / 3 |
| irish | 0 | 1.000 | 1.000 (+0.000) | 1.000 (+0.000) | 8 / 8 / 8 |
| ionosphere | 0 | 0.909 | 0.909 (+0.000) | 0.909 (+0.000) | 20 / 20 / 20 |
| monk3 | 4 | 0.968 | 0.971 (+0.004) | 0.968 (+0.000) | 11 / 6 / 6 |
| heart_disease_zurich | 2 | 0.933 | 0.933 (+0.000) | 0.933 (+0.000) | 0 / 0 / 0 |
| horse_colic_outcome | 0 | 0.694 | 0.694 (+0.000) | 0.694 (+0.000) | 13 / 13 / 13 |
| horse_colic_lesion_type | 0 | 0.424 | 0.424 (+0.000) | 0.424 (+0.000) | 2 / 2 / 2 |
| analcatdata_dmft | 3 | 0.195 | 0.195 (+0.000) | 0.195 (+0.000) | 0 / 0 / 0 |
| analcatdata_germangss | 2 | 0.440 | 0.400 (-0.040) | 0.440 (+0.000) | 29 / 12 / 18 |
| analcatdata_boxing1 | 1 | 0.633 | 0.633 (+0.000) | 0.633 (+0.000) | 0 / 0 / 0 |
| analcatdata_creditscore | 1 | 1.000 | 1.000 (+0.000) | 1.000 (+0.000) | 6 / 4 / 5 |
| GAMETES_Epistasis_3_Way_20atts_0.2H_EDM_1_1 | 20 | 0.500 | 0.500 (+0.000) | 0.500 (+0.000) | 0 / 0 / 0 |
| horse_colic_surgery | 0 | 0.620 | 0.620 (+0.000) | 0.620 (+0.000) | 2 / 2 / 2 |
| titanic | 3 | 0.794 | 0.791 (-0.003) | 0.794 (+0.000) | 14 / 11 / 10 |
| heart_disease_va_long_beach | 2 | 0.735 | 0.735 (+0.000) | 0.735 (+0.000) | 4 / 0 / 0 |
| allhypo | 4 | 0.945 | 0.946 (+0.001) | 0.945 (+0.001) | 21 / 23 / 24 |
| kr_vs_kp | 1 | 0.952 | 0.948 (-0.004) | 0.952 (+0.001) | 16 / 16 / 16 |
| allrep | 4 | 0.972 | 0.974 (+0.002) | 0.973 (+0.001) | 17 / 16 / 18 |
| penguins | 1 | 0.988 | 1.000 (+0.012) | 0.994 (+0.006) | 11 / 14 / 12 |
| heart_disease_hungarian | 2 | 0.773 | 0.780 (+0.008) | 0.780 (+0.008) | 32 / 16 / 22 |
| GAMETES_Epistasis_2_Way_20atts_0.4H_EDM_1_1 | 18 | 0.775 | 0.785 (+0.010) | 0.785 (+0.010) | 12 / 10 / 10 |
| heart_disease_cleveland | 4 | 0.820 | 0.833 (+0.013) | 0.833 (+0.013) | 18 / 14 / 14 |
| credit_approval_germany | 9 | 0.746 | 0.734 (-0.012) | 0.762 (+0.016) | 16 / 18 / 20 |
| cars | 1 | 0.786 | 0.796 (+0.010) | 0.806 (+0.020) | 34 / 27 / 27 |
| dermatology | 32 | 0.815 | 0.815 (+0.000) | 0.837 (+0.022) | 8 / 10 / 14 |
| GAMETES_Epistasis_2_Way_20atts_0.1H_EDM_1_1 | 20 | 0.629 | 0.667 (+0.039) | 0.666 (+0.038) | 10 / 14 / 12 |
| calendarDOW | 18 | 0.485 | 0.535 (+0.050) | 0.525 (+0.040) | 28 / 17 / 15 |
| auto_insurance_symboling | 5 | 0.592 | 0.602 (+0.010) | 0.633 (+0.041) | 32 / 21 / 22 |
| GAMETES_Heterogeneity_20atts_1600_Het_0.4_0.2_50_EDM_2_001 | 19 | 0.689 | 0.734 (+0.045) | 0.740 (+0.051) | 16 / 11 / 9 |
| hayes_roth | 4 | 0.712 | 0.825 (+0.113) | 0.800 (+0.088) | 26 / 12 / 12 |
| monk1 | 4 | 0.831 | 1.000 (+0.169) | 1.000 (+0.169) | 14 / 6 / 5 |

## Simulated

Inputs g1 (5 levels), g2 (3), g3 (8), x1, x2, x3 ~ N(0, 1). `null_*`: the target is noise, so any printed term is a false discovery (at target_fdr = 0.1, a fit prints one with probability at most about 0.1). `law_snr*`: y = 3·[g1 = 2]·x1 + 2·[g1 = 4] + noise, n = 1,000; a false input is a printed term using g2, g3, x2 or x3; R² on 1,000 new rows against the noisy target.

| design | setting | fits | fits printing a term | false-input rate | g1 and x1 found | median R² | median terms |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| law_snr1 | default | 50 | 50 | 1.00 | 1.00 | 0.248 | 17 |
| law_snr1 | categorical | 50 | 50 | 1.00 | 1.00 | 0.485 | 9 |
| law_snr1 | categorical_keep | 50 | 50 | 1.00 | 1.00 | 0.488 | 10 |
| law_snr1 | categorical_keep_input_test | 50 | 50 | 0.38 | 1.00 | 0.491 | 4 |
| law_snr3 | default | 50 | 50 | 0.98 | 1.00 | 0.372 | 17 |
| law_snr3 | categorical | 50 | 50 | 1.00 | 1.00 | 0.749 | 6 |
| law_snr3 | categorical_keep | 50 | 50 | 0.98 | 1.00 | 0.749 | 6 |
| law_snr3 | categorical_keep_input_test | 50 | 50 | 0.28 | 1.00 | 0.750 | 3 |
| null_clf | default | 100 | 1 | — | — | — | 0 |
| null_clf | categorical | 100 | 0 | — | — | — | 0 |
| null_clf | categorical_keep | 100 | 0 | — | — | — | 0 |
| null_n2000 | default | 100 | 2 | — | — | — | 0 |
| null_n2000 | categorical | 100 | 1 | — | — | — | 0 |
| null_n2000 | categorical_keep | 100 | 0 | — | — | — | 0 |
| null_n500 | default | 100 | 2 | — | — | — | 0 |
| null_n500 | categorical | 100 | 3 | — | — | — | 0 |
| null_n500 | categorical_keep | 100 | 2 | — | — | — | 0 |
