"""Project the existing archives onto folds and input digests."""

import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
PAPER = BENCH / "paper_versions"
SR = BENCH / "srbench_versions"
sys.path[:0] = [str(PAPER), str(SR)]
STUDIES = ("wide", "suite", "independent", "feynman", "srbench")


def folds(study):
    path = SR / "results.json.gz" if study == "srbench" else PAPER / "archives" / f"{study}.json.gz"
    raw = json.loads(gzip.decompress(path.read_bytes()))
    meta = raw["versions"]["091"]
    training = [(r["part"], r["cv"]) for r in raw["records"] if r["version"] == "091"]
    return meta, training
