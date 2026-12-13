"""How often the conditional re-test returns the screened set on real data, by release.

Refits the release comparison's real regression datasets (the six of its suite and
its five high-dimensional ones, 5 splits each) at its two settings with
certify_test="conditional", and records for each fit the terms the re-test
certified (certification_result_.n_selected, 0 when it rejected no null and the
screened set was returned), the terms printed and the held-out score, which
should equal the release comparison's record.

    ../release_comparison/venvs/0.8.3/bin/python -I -B real_fallback.py --version 0.8.3 \\
        --out results/real_fallback_0.8.3.jsonl
"""

import argparse
import json
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "release_comparison"))
sys.path.insert(0, str(HERE.parent))
REAL = ("diabetes", "mpg", "diamonds", "penguins", "tips", "california_housing")
SETTINGS = ("whole_conditional", "alpha_conditional")


def items():
    import harness as h

    suite = [("suite", name) for _, name in h.suite_items() if name.split(":")[0] in REAL]
    return suite + [("highdim", name) for _, name in h.highdim_items()]


def fit_item(task):
    import harness as h

    import beamfeat

    version, study, name = task
    X, y, Xt, yt, problem, base, measure = h.load_item(study, name)
    rows = []
    with warnings.catch_warnings(), h.SearchMemo():
        warnings.simplefilter("ignore")
        for config in SETTINGS:
            model = h.estimator(problem)(**base, **h.CONFIGS[version][config]).fit(X, y)
            result = getattr(model, "certification_result_", None)
            rows.append({"version": version, "beamfeat": beamfeat.__version__, "study": study, "item": name,
                         "config": config, "certified": None if result is None else int(result.n_selected),
                         "printed": len(model.features_), "score": measure(model).get("score"),
                         "formulas": list(model.feature_formulas_)})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    tasks = [(args.version, study, name) for study, name in items()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool, args.out.open("w") as handle:
        for rows in pool.map(fit_item, tasks):
            for row in rows:
                handle.write(json.dumps(row) + "\n")
            print(rows[0]["item"], "done", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
