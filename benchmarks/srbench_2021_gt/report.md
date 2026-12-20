# SRBench 2021 Ground-Truth (130 datasets: 116 Feynman + 14 Strogatz, seeds=[860])

## 2021 Ground-Truth — target_noise = 0.0

| Beamfeat setting | Rank (R²>.999) | R² > 0.999 | Feynman / Strogatz | Rank (Sym) | Sym sol | Median R² | Simp nodes | Fit s | CV+fit s |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| **beamfeat 0.10.0 default** | 11/15 | 33.1% | 35.3% / 14.3% | 3/15 | 26.9% | 0.99446 | 39.5 | 3.47s | 3.5s |
| **beamfeat 0.10.0 shared3** | 6/15 | 50.0% | 52.6% / 28.6% | 2/15 | 40.0% | 0.99901 | 23.5 | 11.93s | 101.9s |
| **beamfeat 0.10.0 trig5** | 6/15 | 54.6% | 57.8% / 28.6% | 2/15 | 45.4% | 0.99971 | 16.0 | 9.70s | 139.7s |
| **beamfeat 0.10.0 trig5_small** | 6/15 | 53.1% | 56.9% / 21.4% | 2/15 | 44.6% | 0.99923 | 13.0 | 7.37s | 138.6s |

Top 8 published SRBench 2021 methods at noise=0.0 (same seed=[860]):

| Method | R² > 0.999 | Sym sol | Median R² | Simp nodes | Med time |
| :-- | --: | --: | --: | --: | --: |
| MRGP | 87.7% | 0.0% | 0.99995 | 110.5 | 12419s |
| Operon | 85.4% | 17.7% | 1.00000 | 25.0 | 1826s |
| AIFeynman | 75.8% | 55.6% | 1.00000 | 11.0 | 29119s |
| SBP-GP | 75.4% | 15.4% | 0.99998 | 118.0 | 28919s |
| GP-GOMEA | 70.8% | 25.4% | 1.00000 | 19.0 | 1743s |
| AFP_FE | 50.0% | 29.2% | 0.99901 | 26.0 | 28819s |
| EPLEX | 44.6% | 10.0% | 0.99825 | 60.5 | 11114s |
| FEAT | 41.2% | 0.0% | 0.99757 | 78.5 | 1179s |

## 2021 Ground-Truth — target_noise = 0.001

| Beamfeat setting | Rank (R²>.999) | R² > 0.999 | Feynman / Strogatz | Rank (Sym) | Sym sol | Median R² | Simp nodes | Fit s | CV+fit s |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| **beamfeat 0.10.0 default** | 10/15 | 33.1% | 35.3% / 14.3% | 2/15 | 26.9% | 0.99446 | 39.5 | 3.23s | 3.2s |
| **beamfeat 0.10.0 shared3** | 7/15 | 50.8% | 53.4% / 28.6% | 1/15 | 39.2% | 0.99908 | 26.0 | 10.66s | 96.1s |
| **beamfeat 0.10.0 trig5** | 6/15 | 55.4% | 58.6% / 28.6% | 1/15 | 44.6% | 0.99972 | 18.5 | 10.04s | 131.4s |
| **beamfeat 0.10.0 trig5_small** | 6/15 | 53.1% | 56.9% / 21.4% | 1/15 | 43.8% | 0.99923 | 13.5 | 8.56s | 129.7s |

Top 8 published SRBench 2021 methods at noise=0.001 (same seed=[860]):

| Method | R² > 0.999 | Sym sol | Median R² | Simp nodes | Med time |
| :-- | --: | --: | --: | --: | --: |
| MRGP | 86.9% | 0.0% | 0.99995 | 91.0 | 13379s |
| Operon | 86.9% | 11.5% | 1.00000 | 45.0 | 1908s |
| SBP-GP | 75.4% | 0.8% | 0.99994 | 131.5 | 28948s |
| AIFeynman | 74.0% | 36.6% | 1.00000 | 14.0 | 29789s |
| GP-GOMEA | 73.1% | 9.2% | 1.00000 | 38.0 | 1981s |
| AFP_FE | 53.1% | 21.5% | 0.99953 | 39.0 | 28829s |
| EPLEX | 46.2% | 7.7% | 0.99854 | 60.0 | 11450s |
| FEAT | 45.4% | 0.0% | 0.99780 | 73.5 | 987s |

## 2021 Ground-Truth — target_noise = 0.01

| Beamfeat setting | Rank (R²>.999) | R² > 0.999 | Feynman / Strogatz | Rank (Sym) | Sym sol | Median R² | Simp nodes | Fit s | CV+fit s |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| **beamfeat 0.10.0 default** | 10/15 | 33.1% | 35.3% / 14.3% | 1/15 | 25.4% | 0.99490 | 39.5 | 4.08s | 4.1s |
| **beamfeat 0.10.0 shared3** | 7/15 | 49.2% | 51.7% / 28.6% | 1/15 | 36.9% | 0.99888 | 26.5 | 14.21s | 115.5s |
| **beamfeat 0.10.0 trig5** | 6/15 | 54.6% | 57.8% / 28.6% | 1/15 | 42.3% | 0.99974 | 20.5 | 10.68s | 170.4s |
| **beamfeat 0.10.0 trig5_small** | 7/15 | 51.5% | 55.2% / 21.4% | 1/15 | 41.5% | 0.99913 | 14.0 | 8.10s | 166.8s |

Top 8 published SRBench 2021 methods at noise=0.01 (same seed=[860]):

| Method | R² > 0.999 | Sym sol | Median R² | Simp nodes | Med time |
| :-- | --: | --: | --: | --: | --: |
| Operon | 86.2% | 0.8% | 0.99999 | 74.0 | 2755s |
| MRGP | 81.5% | 0.0% | 0.99993 | 144.0 | 16123s |
| SBP-GP | 74.6% | 0.0% | 0.99990 | 173.0 | 28986s |
| GP-GOMEA | 71.5% | 4.6% | 0.99999 | 42.0 | 1988s |
| AIFeynman | 67.9% | 12.5% | 0.99999 | 14.0 | 29729s |
| AFP_FE | 52.3% | 21.5% | 0.99949 | 35.0 | 28835s |
| EPLEX | 47.7% | 8.5% | 0.99844 | 63.0 | 10323s |
| AFP | 40.8% | 11.5% | 0.99692 | 31.0 | 3529s |

## 2021 Ground-Truth — target_noise = 0.1

| Beamfeat setting | Rank (R²>.999) | R² > 0.999 | Feynman / Strogatz | Rank (Sym) | Sym sol | Median R² | Simp nodes | Fit s | CV+fit s |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| **beamfeat 0.10.0 default** | 7/15 | 33.8% | 37.1% / 7.1% | 2/15 | 14.6% | 0.99442 | 37.0 | 4.95s | 5.0s |
| **beamfeat 0.10.0 shared3** | 3/15 | 50.0% | 52.6% / 28.6% | 1/15 | 21.5% | 0.99899 | 27.0 | 18.05s | 152.5s |
| **beamfeat 0.10.0 trig5** | 3/15 | 56.2% | 59.5% / 28.6% | 1/15 | 23.8% | 0.99948 | 21.0 | 16.84s | 216.3s |
| **beamfeat 0.10.0 trig5_small** | 3/15 | 53.8% | 58.6% / 14.3% | 1/15 | 23.8% | 0.99927 | 16.0 | 13.17s | 211.0s |

Top 8 published SRBench 2021 methods at noise=0.1 (same seed=[860]):

| Method | R² > 0.999 | Sym sol | Median R² | Simp nodes | Med time |
| :-- | --: | --: | --: | --: | --: |
| GP-GOMEA | 64.6% | 0.0% | 0.99987 | 51.0 | 2133s |
| Operon | 62.3% | 0.0% | 0.99966 | 80.0 | 2841s |
| SBP-GP | 49.2% | 0.0% | 0.99894 | 211.0 | 28968s |
| AFP_FE | 45.4% | 11.5% | 0.99815 | 43.0 | 28839s |
| EPLEX | 42.3% | 10.8% | 0.99728 | 43.0 | 9696s |
| AFP | 38.5% | 12.3% | 0.99421 | 32.0 | 3675s |
| gplearn | 28.3% | 15.0% | 0.98807 | 17.0 | 1176s |
| ITEA | 26.2% | 2.3% | 0.97409 | 15.0 | 1412s |
