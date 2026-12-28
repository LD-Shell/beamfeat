## The 19 laws, five draws each

Solved (probe R² > 0.999) and exact form, of 5 fits; `—` where no exact form is expected.

| law | the law | columns named | 0.8.0 | 0.8.2 | 0.8.2 `sin`, `cos` in `unary_ops` | 0.8.2 `angle_columns` | 0.11.0 | 0.11.0 `angle_columns` |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| I.12.11 | q (Ef + B v sin θ) | x4 | solved 0, exact 0 | solved 0, exact 0 | solved 2, exact 0 | solved 2, exact 0 | solved 0, exact 0 | solved 2, exact 0 |
| I.18.12 | r F sin θ | x2 | solved 0, exact 0 | solved 0, exact 0 | solved 5, exact 5 | solved 5, exact 5 | solved 5, exact 5 | solved 5, exact 5 |
| I.18.14 | m r v sin θ | x3 | solved 0, exact 0 | solved 0, exact 0 | solved 5, exact 5 | solved 5, exact 5 | solved 5, exact 5 | solved 5, exact 5 |
| I.26.2 | arcsin(n sin θ2) | x1 | solved 0, exact — | solved 0, exact — | solved 0, exact — | solved 0, exact — | solved 0, exact — | solved 0, exact — |
| I.29.16 | sqrt(x1² + x2² − 2 x1 x2 cos(θ1 − θ2)) | x2, x3 | solved 0, exact — | solved 0, exact — | solved 0, exact — | solved 0, exact — | solved 0, exact — | solved 0, exact — |
| I.30.3 | I0 sin²(n θ/2) / sin²(θ/2) | x1 | solved 0, exact — | solved 0, exact — | solved 0, exact — | solved 0, exact — | solved 0, exact — | solved 0, exact — |
| I.30.5 | arcsin(λ / (n d)) | none | solved 5, exact — | solved 5, exact — | solved 5, exact — | solved 5, exact — | solved 5, exact — | solved 5, exact — |
| I.37.4 | I1 + I2 + 2 sqrt(I1 I2) cos δ | x2 | solved 0, exact 0 | solved 0, exact 0 | solved 1, exact 0 | solved 0, exact 0 | solved 4, exact 0 | solved 4, exact 0 |
| I.50.26 | x1 (cos ωt + α cos² ωt) | none | solved 0, exact 0 | solved 0, exact 0 | solved 0, exact 0 | solved 0, exact 0 | solved 0, exact 0 | solved 0, exact 0 |
| II.6.11 | p cos θ / (4π ε r²) | x2 | solved 0, exact 0 | solved 0, exact 0 | solved 2, exact 2 | solved 2, exact 2 | solved 4, exact 4 | solved 4, exact 4 |
| II.6.15b | 3 p cos θ sin θ / (4π ε r³) | x2 | solved 0, exact 0 | solved 0, exact 0 | solved 0, exact 0 | solved 0, exact 0 | solved 1, exact 0 | solved 1, exact 0 |
| II.11.17 | n0 (1 + p E cos θ / (k T)) | x3 | solved 0, exact 0 | solved 0, exact 0 | solved 0, exact 0 | solved 0, exact 0 | solved 0, exact 0 | solved 0, exact 0 |
| II.15.4 | −μ B cos θ | x2 | solved 0, exact 0 | solved 0, exact 0 | solved 5, exact 5 | solved 5, exact 5 | solved 5, exact 5 | solved 5, exact 5 |
| II.15.5 | −p E cos θ | x2 | solved 0, exact 0 | solved 0, exact 0 | solved 5, exact 5 | solved 5, exact 5 | solved 5, exact 5 | solved 5, exact 5 |
| II.35.21 | n μ tanh(μ B / (k T)) | none | solved 0, exact — | solved 0, exact — | solved 0, exact — | solved 0, exact — | solved 0, exact — | solved 0, exact — |
| III.8.54 | sin²(E t / ħ) | none | solved 0, exact — | solved 0, exact — | solved 0, exact — | solved 0, exact — | solved 0, exact — | solved 0, exact — |
| III.9.52 | transition probability, sin²(u)/u² | none | solved 0, exact — | solved 0, exact — | solved 0, exact — | solved 0, exact — | solved 0, exact — | solved 0, exact — |
| III.15.12 | 2U (1 − cos k d) | none | solved 0, exact 0 | solved 0, exact 0 | solved 0, exact 0 | solved 0, exact 0 | solved 0, exact 0 | solved 0, exact 0 |
| III.17.37 | β (1 + α cos θ) | x2 | solved 0, exact 0 | solved 0, exact 0 | solved 5, exact 5 | solved 5, exact 5 | solved 5, exact 5 | solved 5, exact 5 |

## Totals

| | 0.8.0 | 0.8.2 | 0.8.2 `sin`, `cos` in `unary_ops` | 0.8.2 `angle_columns` | 0.11.0 | 0.11.0 `angle_columns` |
| :-- | --: | --: | --: | --: | --: | --: |
| 12 laws with an exact sin/cos form: exact | 0 of 60 | 0 of 60 | 27 of 60 | 27 of 60 | 29 of 60 | 29 of 60 |
| 12 laws with an exact sin/cos form: solved | 0 of 60 | 0 of 60 | 30 of 60 | 29 of 60 | 34 of 60 | 36 of 60 |
| 7 boundary laws: solved | 5 of 35 | 5 of 35 | 5 of 35 | 5 of 35 | 5 of 35 | 5 of 35 |
| fits printing sin or cos | 0 of 95 | 0 of 95 | 79 of 95 | 56 of 95 | 35 of 95 | 55 of 95 |
| sin or cos of anything but a named column (occurrences) | 0 | 0 | 280 | 0 | 3 | 3 |

0.8.2's default against 0.8.0's: 100 of 100 records identical (formulas and score).

## California housing, latitude and longitude in radians

Held-out R² by split; formulas compared with the 0.8.2 default's.

| split | 0.8.0 | 0.8.2 | 0.8.2 `angle_columns=[6, 7]` | 0.11.0 | 0.11.0 `angle_columns=[6, 7]` | same formulas with and without them, 0.8.2 |
| :-- | --: | --: | --: | --: | --: | :-- |
| 0 | 0.6962 | 0.6962 | 0.6962 | 0.6955 | 0.6955 | yes |
| 1 | 0.6847 | 0.6847 | 0.6847 | 0.6847 | 0.6847 | yes |
| 2 | 0.6973 | 0.6973 | 0.6973 | 0.6863 | 0.6863 | yes |
| 3 | 0.6821 | 0.6821 | 0.6821 | 0.6976 | 0.6976 | yes |
| 4 | 0.6828 | 0.6828 | 0.6828 | 0.6618 | 0.6618 | yes |

Every record, with its printed formulas, is in `results/records_<version>.jsonl`.
