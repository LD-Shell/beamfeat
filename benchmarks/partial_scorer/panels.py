"""The paper's comparison and wide panels, beamfeat's arm, with the default scorer and the partial one.

The datasets come from the studies' own scripts: ../independent/bench.py
("all": the nine comparison datasets) and ../additional_experiments/bench.py
("highdim": the nine wide datasets, with their row caps; the four larger ones
need `fetch_data.py --all` there). Each fit is the scripts' run_beamfeat on a
75/25 split with random_state = split (0 to 4) and estimator seed 0, as
../paper_versions/PROTOCOL.md describes. The partial arm swaps the search's
scorer for PartialCorrelationScorer; nothing else changes.

Usage: python -I panels.py [--panels comparison,wide] [--datasets NAME,...] [--workers 8]
                           [--out results/panels.jsonl]
"""

import argparse
import importlib.util
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
sys.path.insert(0, str(HERE))

from partial_scorer import PartialCorrelationScorer  # noqa: E402
from sklearn.metrics import r2_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

import beamfeat.search as search  # noqa: E402
from beamfeat.scoring import make_scorer  # noqa: E402

SCRIPTS = {"comparison": (BENCH / "independent" / "bench.py", "all"),
           "wide": (BENCH / "additional_experiments" / "bench.py", "highdim")}
# Slowest first, so that the long fits start early.
ORDER = ["ujiindoorloc_p520", "ct_slices_p384", "blogfeedback_p280", "riboflavin_p4088", "superconduct_p81",
         "communities_p100", "tecator_p100", "eyedata_p200", "geomusic_p117"]
MODULES, DATA = {}, {}


def partial_make_scorer(scorer, problem_type="regression", random_state=0, **kwargs):
    if isinstance(scorer, str) and scorer == "correlation" and problem_type == "regression":
        return PartialCorrelationScorer(problem_type=problem_type, random_state=random_state)
    return make_scorer(scorer, problem_type=problem_type, random_state=random_state, **kwargs)


def load(panels, datasets):
    for panel in panels:
        path, which = SCRIPTS[panel]
        spec = importlib.util.spec_from_file_location(f"bench_{panel}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        MODULES[panel] = module
        for name, value in module.get_datasets(which).items():
            if datasets is None or name in datasets:
                DATA[(panel, name)] = value


def fit(task):
    panel, name, split, arm = task
    X, y, tokens = DATA[(panel, name)]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=split)
    search.make_scorer = partial_make_scorer if arm == "partial" else make_scorer
    module = MODULES[panel]
    record = {"panel": panel, "dataset": name, "split": split, "arm": arm}
    started, cpu = time.perf_counter(), time.process_time()
    try:
        prediction, info = module.run_beamfeat(X_train, y_train, X_test)
        formulas = info.get("formulas", [])
        record.update(r2=float(r2_score(y_test, prediction)), n_new=info.get("n_new"), fdr=info.get("fdr"),
                      formulas=formulas,
                      recovered=module.recovered(formulas, tokens) if tokens is not None else None)
    except Exception as exc:  # noqa: BLE001
        record["error"] = f"{type(exc).__name__}: {exc}"[:300]
    record.update(seconds=time.perf_counter() - started, cpu=time.process_time() - cpu)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--panels", default="comparison,wide")
    parser.add_argument("--datasets", help="only these datasets, comma-separated")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, default=HERE / "results" / "panels.jsonl")
    args = parser.parse_args()
    load(args.panels.split(","), None if args.datasets is None else set(args.datasets.split(",")))

    done = set()
    if args.out.exists():
        done = {(r["panel"], r["dataset"], r["split"], r["arm"]) for r in map(json.loads, args.out.open())}
    rank = {name: i for i, name in enumerate(ORDER)}
    tasks = [(panel, name, split, arm)
             for panel, name in sorted(DATA, key=lambda key: rank.get(key[1], len(ORDER)))
             for split in range(5) for arm in ("default", "partial")]
    tasks = [task for task in tasks if task not in done]
    print(f"{len(tasks)} fits to run, {len(done)} recorded already", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with mp.get_context("fork").Pool(args.workers) as pool, args.out.open("a") as handle:
        for record in pool.imap_unordered(fit, tasks):
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            r2 = record.get("r2")
            print(f"{record['panel']:10s} {record['dataset']:18s} s{record['split']} {record['arm']:7s} "
                  f"R2={'-' if r2 is None else f'{r2:.4f}'} {record['seconds']:.1f}s {record.get('error', '')}",
                  flush=True)


if __name__ == "__main__":
    main()
