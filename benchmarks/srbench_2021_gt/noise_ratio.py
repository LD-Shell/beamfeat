"""How much larger SRBench's noise is than noise scaled by the standard deviation.

SRBench 2021 adds noise of level x RMS(y_train) on these datasets, with scaling
off; level x std(y_train) is smaller whenever the target has a mean. For each
dataset this writes RMS/std of the seed-860 training targets, before noise, to
noise_ratio.csv, using run_srbench.py's own split.

Needs the data (fetch_data.py). Usage: python -I noise_ratio.py
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("run_srbench", HERE / "run_srbench.py")
rs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rs)


def main() -> None:
    true_models = json.loads((HERE / "gt2021_true_models.json").read_text())
    rows = []
    for name, info in true_models.items():
        X, y, _ = rs.load_dataset("2021_gt", name)
        _, y_train, _, _ = rs.make_split("2021_gt", X, y, 860, 0.0)
        rms = float(np.sqrt(np.mean(np.square(y_train))))
        rows.append({"dataset": name, "group": info["data_group"], "ratio": rms / float(np.std(y_train))})
    table = pd.DataFrame(rows)
    table.to_csv(HERE / "noise_ratio.csv", index=False)
    print(f"median ratio {table['ratio'].median():.2f}; above 2 on {(table['ratio'] > 2).sum()} of {len(table)}")


if __name__ == "__main__":
    main()
