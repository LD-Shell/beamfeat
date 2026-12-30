"""Download SRBench 2021's 122 black-box datasets from PMLB and check the 2025 panel.

Each black-box file is PMLB's own <name>.tsv.gz, saved unchanged in data_bb/ (or
the folder named by SRBENCH_BB_DATA), and must match the SHA-256 in
srbench_bb_sha256.json, the files this study was run on. Files already present
are checked, not downloaded again. The 25 files of the 2025 panel come from
SRBench (../srbench_versions/REPRODUCE.md) and are only checked, in data_2025/
(or SRBENCH_2025_DATA), against the digests ../srbench_versions/ recorded.
The ground-truth datasets are ../srbench_2021_gt/fetch_data.py's.

Usage: python -I srbench_fetch.py [--check]   # --check downloads nothing
"""

import argparse
import ast
import gzip
import hashlib
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_BB = Path(os.environ.get("SRBENCH_BB_DATA", HERE / "data_bb"))
DATA_2025 = Path(os.environ.get("SRBENCH_2025_DATA", HERE / "data_2025"))
# The PMLB revision whose files match srbench_bb_sha256.json; later ones moved or changed some.
URL = ("https://github.com/EpistasisLab/pmlb/raw/c0fdb42d6965282dcc2b5ecd999464360731ca70"
       "/datasets/{0}/{0}.tsv.gz")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(name, expected, download):
    path = DATA_BB / f"{name}.tsv.gz"
    if not path.exists():
        if not download:
            return f"{name}: missing"
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(URL.format(name), partial)
        partial.replace(path)
    if sha256(path) != expected:
        return f"{name}: SHA-256 differs from srbench_bb_sha256.json"
    return None


def check_2025():
    with gzip.open(HERE.parent / "srbench_versions" / "results.json.gz", "rt") as handle:
        hashes = json.load(handle)["versions"]["091"]["hashes"]
    hashes = ast.literal_eval(hashes) if isinstance(hashes, str) else hashes
    problems = []
    for name, expected in sorted(hashes.items()):
        path = DATA_2025 / name / f"{name}.tsv.gz"
        if not path.exists():
            problems.append(f"{name}: missing")
        elif sha256(path) != expected:
            problems.append(f"{name}: SHA-256 differs from ../srbench_versions/")
    return len(hashes), problems


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="check the files present; download nothing")
    args = parser.parse_args()
    expected = json.loads((HERE / "srbench_bb_sha256.json").read_text())
    DATA_BB.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(6) as pool:
        problems = [p for p in pool.map(lambda kv: fetch(*kv, not args.check), expected.items()) if p]
    print(f"black box: {len(expected) - len(problems)} of {len(expected)} datasets present and matching in {DATA_BB}")
    count, problems_2025 = check_2025()
    print(f"2025 panel: {count - len(problems_2025)} of {count} datasets present and matching in {DATA_2025}")
    for problem in problems + problems_2025:
        print(problem)
    if problems or problems_2025:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
