"""Check the installed release's ExtrapolationWarning against rule (b), fit by fit.

Refits each of the study's fits, checks that it prints the recorded formulas,
and compares the number of held-out rows its warning reports with the number
rule (b) flags in the record, rows with an undefined term included, as the
warning counts them.

    ../release_comparison/venvs/0.8.4/bin/python -I -B check_warning.py results/fits_0.8.3.jsonl.gz
"""

import argparse
import gzip
import json
import os
import re
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "release_comparison"))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
COUNT = re.compile(r"beamfeat: on (\d+) of (\d+) rows")


def rule_b(record):
    if record.get("empty"):
        return 0
    beyond = np.array([-np.inf if v is None else v for v in record["beyond"]])
    beyond_div = np.array([-np.inf if v is None else v for v in record["beyond_div"]])
    return int(np.count_nonzero((beyond_div > 0.5) | (beyond > 1.0)))


def check(record):
    import harness as h
    import study

    import beamfeat
    from beamfeat import BeamFeatRegressor, ExtrapolationWarning

    X, y, Xt, yt, _, base, _ = h.load_item(record["study"], record["item"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = BeamFeatRegressor(**base, **study.SETTINGS[record["setting"]]).fit(X, y)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.predict(Xt)
    messages = [str(w.message) for w in caught if issubclass(w.category, ExtrapolationWarning)]
    return {"version": beamfeat.__version__, "item": record["item"], "setting": record["setting"],
            "same_fit": list(model.feature_formulas_) == record["formulas"],
            "warned": int(COUNT.match(messages[0]).group(1)) if messages else 0, "rule_b": rule_b(record)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("records", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    opener = gzip.open if args.records.suffix == ".gz" else open
    records = [json.loads(line) for line in opener(args.records, "rt")]
    records = [r for r in records if "error_message" not in r]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(check, records))
    same = sum(r["same_fit"] for r in results)
    agree = sum(r["warned"] == r["rule_b"] for r in results)
    print(f"beamfeat {results[0]['version']}: {len(results)} fits; recorded formulas {same}/{len(results)}; "
          f"warning count equal to rule (b)'s {agree}/{len(results)}; rows warned "
          f"{sum(r['warned'] for r in results)}, rows rule (b) flags {sum(r['rule_b'] for r in results)}")
    for r in results:
        if not r["same_fit"] or r["warned"] != r["rule_b"]:
            print("  differs:", r)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
