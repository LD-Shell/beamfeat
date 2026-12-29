"""The scoring of run.py against the verdicts archived with ../srbench_2021_gt/, on every equation judged exact there
and 400 of the others. SRBENCH_GT_DATA as in run.py; about two minutes.

    python check.py --workers 8
"""
import argparse
import gzip
import json
import logging
import warnings
from multiprocessing import get_context

import numpy as np
import run

ARCHIVE = run.HERE.parent / "srbench_2021_gt" / "records.jsonl.gz"


def verdict(item):
    logging.disable(logging.CRITICAL)
    warnings.simplefilter("ignore")
    law, model, archived = item
    X, y, columns = run.sr.load_dataset("2021_gt", law)
    rows = X[np.random.default_rng(0).choice(len(y), min(400, len(y)), replace=False)]
    return archived, run.exact(law, model, columns, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    with gzip.open(ARCHIVE, "rt") as lines:
        archive = next(json.loads(line) for line in lines if '"gt2021_sym_cache.json"' in line[:60])
    # Keys are "law|1 if the test R² is above 0.5|equation".
    items = [(*key.split("|", 2), value[0]) for key, value in json.loads(archive["text"]).items()]
    judged = {kind: [(law, model, exact) for law, fits, model, exact in items if fits == "1" and exact == kind]
              for kind in (True, False)}
    picked = np.random.default_rng(0).choice(len(judged[False]), 400, replace=False)
    judged[False] = [judged[False][i] for i in picked]
    with get_context("fork").Pool(args.workers) as pool:
        for kind, chosen in judged.items():
            same = sum(a == b for a, b in pool.imap_unordered(verdict, chosen, chunksize=8))
            print(f"archived {'exact' if kind else 'not exact'}: {same} of {len(chosen)} agree")
            assert same == len(chosen)
