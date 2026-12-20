"""Download the 130 SRBench 2021 ground-truth datasets from PMLB and check them.

Each file is PMLB's own <name>.tsv.gz, saved unchanged in data/ (or the folder
named by SRBENCH_GT_DATA), and must match the SHA-256 in data_sha256.json, the
files this study was run on. About 500 MB. Files already present are checked,
not downloaded again.

Usage: python -I fetch_data.py [--check]   # --check downloads nothing
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("SRBENCH_GT_DATA", HERE / "data"))
URL = "https://github.com/EpistasisLab/pmlb/raw/master/datasets/{0}/{0}.tsv.gz"


def fetch(name: str, expected: str, download: bool) -> str | None:
    path = DATA / f"{name}.tsv.gz"
    if not path.exists():
        if not download:
            return f"{name}: missing"
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(URL.format(name), partial)
        partial.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        return f"{name}: SHA-256 differs from data_sha256.json"
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="check the files present; download nothing")
    args = parser.parse_args()
    expected = json.loads((HERE / "data_sha256.json").read_text())
    DATA.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(6) as pool:
        problems = [p for p in pool.map(lambda kv: fetch(*kv, not args.check), expected.items()) if p]
    for problem in problems:
        print(problem)
    print(f"{len(expected) - len(problems)} of {len(expected)} datasets present and matching in {DATA}")
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
