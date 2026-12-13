# Provenance

`run.py` fits beamfeat with `categorical_columns` and at its default on the PMLB datasets that have a
feature PMLB's metadata types as categorical, and on simulated data; `report.py` writes `REPORT.md`
from `results/results.jsonl`; `identity.py` checks that the fit with `categorical_columns=None` is
0.8.3's, item by item (`IDENTITY.txt`).

- **Data**: each dataset's `<name>.tsv.gz` and `metadata.yaml` from the PMLB repository
  (`github.com/EpistasisLab/pmlb`, `datasets/<name>/`), and `pmlb/all_summary_stats.tsv` for the list,
  downloaded on 2026-12-13 into `pmlb_cache/` and `pmlb_meta/` (not kept here; `run.py` downloads them
  again). The columns named are exactly those the metadata types `categorical`, unlabelled by hand:
  PMLB types `Subject` in `557_analcatdata_apnea1` as continuous, so it is not named there, and some
  columns it types categorical are ratings or numeric codes (`1027_ESL`, `balance_scale`).
- **Missing values**: beamfeat takes none, so a column missing in more than a tenth of the rows is
  dropped, then any row with a missing value (14 datasets).
- **Code**: the records were made on the `feature/categorical-columns` branch from 0.8.3. The
  `categorical` records are a first version that put the indicators in place of the column (commit
  113f979); `categorical_keep` and `categorical_keep_input_test` are the version built, indicators
  beside the column. `default` is 0.8.3's fit (`IDENTITY.txt`: same fit on 12 of 12 items).
- **Machine**: one thread per fit, 10 to 14 processes on a 22-core Linux machine; times are wall
  clock per fit under that load.
