"""The release comparison's studies, fitted with the default scorer and the partial one.

Adds a "partial" setting, the estimator at its defaults with
scorer=PartialCorrelationScorer(), to the 0.10.0 settings of
../release_comparison/harness.py, and runs a study's items at "default" and
"partial". The partial setting skips classification items, where it would
score as the default.

Usage: python -I release.py <study> [--part 1/1] [--out results/release]
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "release_comparison")]

import harness  # noqa: E402
from partial_scorer import PartialCorrelationScorer  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("study", choices=["designs", "stress", "feynman", "suite", "highdim", "junk"])
    parser.add_argument("--part", default="1/1", help="this job's share of the items, as i/n")
    parser.add_argument("--out", type=Path, default=HERE / "results" / "release")
    args = parser.parse_args()
    harness.CONFIGS["0.10.0"]["partial"] = {"scorer": PartialCorrelationScorer()}
    harness.REGRESSION_ONLY.add("partial")
    args.out.mkdir(parents=True, exist_ok=True)
    harness.run_study("0.10.0", args.study, args.part, args.out, only={"default", "partial"})


if __name__ == "__main__":
    main()
