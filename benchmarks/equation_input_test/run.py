"""The release comparison's studies for input_test="equation" against the default and
input_test=True, on the same rows, splits and seeds (release_comparison/harness.py's data and
measures). The search is shared within an item. Classification items record the option as
skipped, since it is for regression only.

    python run.py --study designs --part 1/5
"""
import argparse
import json
import sys
import time
import traceback
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "release_comparison"))
import harness  # noqa: E402

warnings.filterwarnings("ignore")

CONFIGS = {"default": {}, "input_test": {"input_test": True}, "equation": {"input_test": "equation"}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", required=True)
    ap.add_argument("--part", default="1/1")
    args = ap.parse_args()
    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"{args.study}_{args.part.replace('/', 'of')}.jsonl"
    done = {(r["item"], r["config"]) for r in map(json.loads, out.open())} if out.exists() else set()
    i, k = map(int, args.part.split("/"))
    todo = harness.items_of(args.study)[i - 1::k]
    with out.open("a") as fh:
        for study, name in todo:
            if all((name, c) in done for c in CONFIGS):
                continue
            X, y, Xt, yt, problem, base, measure = harness.load_item(study, name)
            with harness.SearchMemo():
                for config, extra in CONFIGS.items():
                    if (name, config) in done:
                        continue
                    record = {"study": study, "item": name, "config": config}
                    if config == "equation" and problem == "classification":
                        record["skipped"] = "regression only"
                        fh.write(json.dumps(record) + "\n")
                        continue
                    cls = harness.estimator(problem)
                    started = time.perf_counter()
                    try:
                        model = cls(**base, **extra).fit(X, y)
                        record.update(measure(model))
                        record["formulas"] = list(model.feature_formulas_)
                        if config == "equation" and model.input_report_ is not None:
                            record["equation_test_dropped_inputs"] = sorted(
                                row["column"] for row in model.input_report_ if not row["null_rejected"])
                    except Exception:
                        record["error"] = traceback.format_exc(limit=3)
                    record["seconds"] = time.perf_counter() - started
                    fh.write(json.dumps(record) + "\n")
                    fh.flush()


if __name__ == "__main__":
    main()
