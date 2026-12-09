# The arms against the releases

The `default` arm is the guard of 0.7.0 to 0.8.2, the `fix` arm the rule 0.8.3 made the default. Each arm's fits here, run on beamfeat 0.8.2 with the rule switched by guard.py, against the records of the release that ships the rule.

## Release comparison

| arm | release | study | items here | items in the release's records | same equation | same score |
| :-- | :-- | :-- | --: | --: | --: | --: |
| default | 0.8.2 | designs | 1000 | 1000 | 1000 | 1000 |
| default | 0.8.2 | stress | 180 | 180 | 180 | 180 |
| default | 0.8.2 | feynman | 60 | 60 | 60 | 60 |
| default | 0.8.2 | suite | 125 | 125 | 125 | 125 |
| default | 0.8.2 | highdim | 25 | 25 | 25 | 25 |
| default | 0.8.2 | junk | 40 | 40 | 40 | 40 |
| fix | 0.8.3 | designs | 1000 | 1000 | 1000 | 1000 |
| fix | 0.8.3 | stress | 180 | 180 | 180 | 180 |
| fix | 0.8.3 | feynman | 60 | 60 | 60 | 60 |
| fix | 0.8.3 | suite | 125 | 125 | 125 | 125 |
| fix | 0.8.3 | highdim | 25 | 25 | 25 | 25 |
| fix | 0.8.3 | junk | 40 | 40 | 40 | 40 |

- `default` against 0.8.2: 1430 of 1430 items give the release's equation, 1430 its held-out score.
- `fix` against 0.8.3: 1430 of 1430 items give the release's equation, 1430 its held-out score.

## tecator

beamfeat at its defaults on raw and second-derivative spectra. Same score: every error of the record (T, E1 and E2 on the documented split; R² and RMSE on the random splits).

| arm | records | fits compared | same equation | same score |
| :-- | :-- | --: | --: | --: |
| default | `tecator_chemometrics/results_0.8.2.jsonl` (beamfeat 0.8.2) | 10 | 10 | 10 |
| fix | `tecator_chemometrics/results.jsonl` (beamfeat 0.8.3.dev0) | 20 | 20 | 20 |

