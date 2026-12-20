"""Write the published SRBench 2021 ground-truth results that the scorers compare against.

SRBench publishes every method's results in results/ground-truth_results.feather
(cavalab/srbench, tag v2.0, stored with Git LFS; GPL-3.0). This script downloads
that file, or reads a copy given with --feather, checks its SHA-256, and writes
pub_2021_gt.csv: ten of its columns, in its own row order. It also checks that
the file's true models and data groups match gt2021_true_models.json.

The CSV is not kept in this repository; run this once before scoring.
Needs pandas and pyarrow. Usage: python -I fetch_published.py [--feather PATH]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import urllib.request
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
URL = "https://media.githubusercontent.com/media/cavalab/srbench/v2.0/results/ground-truth_results.feather"
SHA256 = "ec4d843c511d957d3f97f2497045d94b71da4095da486eab4d1cfad4ef0a73ad"
COLUMNS = [
    "dataset", "algorithm", "random_state", "target_noise", "r2_test", "model_size",
    "simplified_complexity", "symbolic_solution", "training time (s)", "data_group",
]


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feather", type=Path, help="a local copy of ground-truth_results.feather")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        path = args.feather
        if path is None:
            path = Path(tmp) / "ground-truth_results.feather"
            print(f"downloading {URL}")
            urllib.request.urlretrieve(URL, path)
        if digest(path) != SHA256:
            raise SystemExit(f"{path}: SHA-256 differs from SRBench v2.0's results file")
        results = pd.read_feather(path)
    true_models = json.loads((HERE / "gt2021_true_models.json").read_text())
    first = results.groupby("dataset")[["data_group", "true_model"]].first()
    if sorted(first.index) != sorted(true_models) or any(
        first.loc[d, "true_model"] != v["true_model"] or first.loc[d, "data_group"] != v["data_group"]
        for d, v in true_models.items()
    ):
        raise SystemExit("the true models differ from gt2021_true_models.json")
    results[COLUMNS].to_csv(HERE / "pub_2021_gt.csv", index=False)
    print(f"wrote pub_2021_gt.csv: {len(results)} rows, {results['algorithm'].nunique()} methods")


if __name__ == "__main__":
    main()
