"""Run the six estimator panels on identical splits, with two optional settings."""

import argparse
import sys
from pathlib import Path

from beamfeat.search import DEFAULT_FITTED

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "release_comparison"))
import harness  # noqa: E402

VERSION = "0.9.1.dev0"
FREQUENCIES = DEFAULT_FITTED + ("sin_scaled", "cos_scaled")
STUDIES = ("designs", "stress", "suite", "highdim", "feynman", "junk")


OPTIONS = {
    "default": {},
    "alpha": {"parsimony_alpha": 0.05},
    "frequency": {"fitted_ops": FREQUENCIES},
    "frequency_alpha": {"fitted_ops": FREQUENCIES, "parsimony_alpha": 0.05},
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=STUDIES)
    parser.add_argument("--part", default="1/1")
    parser.add_argument("--out", type=Path, default=HERE / "comparison")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    harness.CONFIGS[VERSION] = OPTIONS
    harness.run_study(VERSION, args.study, args.part, args.out)


if __name__ == "__main__":
    main()
