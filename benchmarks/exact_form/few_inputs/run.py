"""exact_form with and without its extra search on the leading two to four of 5 to 12 inputs. See PLAN.md.

    python run.py srbench_junk new_laws_junk srbench new_laws tables null
    python run.py --report > TABLES.md

Both fits of a split share one beam search. "without" replaces leading_inputs by one that names none.
SRBench's laws and PMLB's tables are read as in ../run.py ($SRBENCH_GT_DATA, $PMLB_CACHE); only data with
5 to 12 columns are fitted, since nothing else can change.

The step studied here was replaced after commit b56ef3c (../relevant_inputs/): fit with the package at commit 12796e5.
"""
import argparse
import importlib.util
import logging
import sys
import time
import warnings
import zlib
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


sys.path.insert(0, str(HERE.parent / "new_laws"))
study = load("exact_form_run", HERE.parent / "run.py")
_search = study._search
published = load("new_laws_run", HERE.parent / "new_laws" / "run.py")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import r2_score  # noqa: E402

import beamfeat._base as base  # noqa: E402
import beamfeat._whole_equation as step  # noqa: E402
from beamfeat import BeamFeatRegressor  # noqa: E402

_leading, _shared = getattr(step, "leading_inputs", None), {}
NULLS = {  # the law of x0 and its true terms
    "none": (lambda x, g, n: g.standard_normal(n), set()),
    "linear": (lambda x, g, n: x + g.standard_normal(n), {"x0"}),
    "skewed": (lambda x, g, n: x + (0.3 + x) * (g.exponential(1, n) - 1), {"x0"}),
    "curved": (lambda x, g, n: 3 * x - x * x + 0.7 * g.standard_normal(n), {"x0", "(x0)^2"}),
    "cubic": (lambda x, g, n: 2 * x**3 - 9 * x * x + 12 * x + 0.5 * g.standard_normal(n),
              {"x0", "(x0)^2", "((x0)^2 * x0)"}),
    "wave": (lambda x, g, n: 3 * x * np.sin(x) + 0.5 * g.standard_normal(n), {"(x0 * sin(x0))"}),
}


def _run_once(self, data, target, **kwargs):
    if "result" not in _shared:
        start = time.process_time()
        _shared["result"] = _search(self, data, target, **kwargs)
        _shared["seconds"] = time.process_time() - start
    return _shared["result"]


def fits(X, y, seed, **settings):
    """The model and its CPU seconds without and with the extra search, the beam search counted in both."""
    base.BeamSearch.run = _run_once
    base.whole_equation, study.estimators.round_constants = study._whole, study._round
    _shared.clear()
    for setting, leading in (("without", lambda *args: []), ("with", _leading)):
        step.leading_inputs = leading
        start = time.process_time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = BeamFeatRegressor(random_state=seed, **settings).fit(X, y)
        yield setting, model, time.process_time() - start + (_shared["seconds"] if setting == "with" else 0.0)


def records(key, X, y, X_test, y_test, seed, real, exact):
    """One row per setting; ``real`` is the number of columns that are not junk."""
    for setting, model, cpu in fits(X, y, seed):
        used = study.inputs_of(model)
        clean = bool(used) and max(used) < real
        yield {**key, "seed": seed, "columns": X.shape[1], "setting": setting, "cpu": cpu,
               "r2": r2_score(y_test, study.predict(model, X_test, y.mean())),
               "junk": max(used, default=0) >= real, "used": model.whole_equation_used_,
               "exact": clean and exact(model) if exact else None}


def srbench(name, seed, noise, junk):
    X, y, columns = study.sr.load_dataset("2021_gt", name)
    rng, real = np.random.default_rng([3, seed]), len(columns)
    order = rng.permutation(len(y))[:4000]
    X, y = X[order], y[order]
    X = study.add_junk(X, seed) if junk else X
    if not 5 <= X.shape[1] <= 12:
        return
    n = min(1000, round(0.75 * len(y)))
    b = y[:n] + noise * np.sqrt(np.mean(y[:n] ** 2)) * rng.standard_normal(n)
    names = columns + [f"x{i}" for i in range(real, X.shape[1])]

    def exact(model):
        if r2_score(y[n:], study.predict(model, X[n:], b.mean())) <= 0.5:
            return False
        formula = study.sr.rename_symbols(model.sympy_equation(simplify=False), names)
        return bool(study.exact(name, formula, columns, X[n:, :real]))

    yield from records({"name": name, "noise": noise}, X[:n], b, X[n:], y[n:], seed, real, exact)


def new_laws(name, seed, noise, junk):
    law, code = published.LAWS[name], zlib.crc32(name.encode())
    X, y = published.sample(law["text"], law["ranges"], 2000, [code, seed])
    real = X.shape[1]
    b = y[:1000] + noise * np.sqrt(np.mean(y[:1000] ** 2)) * np.random.default_rng([code, seed, 1]).standard_normal(1000)
    if junk:
        X = np.column_stack([X, np.random.default_rng([5, seed]).uniform(-1, 1, (2000, 3))])
    if not 5 <= X.shape[1] <= 12 or not np.isfinite(b).all():
        return

    def exact(model):
        return bool(published.exact(law["text"], model.sympy_equation(simplify=False), X[1000:1400, :real]))

    yield from records({"name": name, "noise": noise}, X[:1000], b, X[1000:], y[1000:], seed, real, exact)


def tables(name, seed, *_):
    data = pd.read_csv(Path(study.os.environ["PMLB_CACHE"]) / f"{name}.tsv.gz", sep="\t").dropna()
    y = data.pop("target").to_numpy(float)
    X = data.to_numpy(float)
    order = np.random.default_rng(1000 + seed).permutation(len(y))[:10000]
    cut = round(0.75 * len(order))
    a, q = order[:cut], order[cut:]
    yield from records({"name": name, "noise": 0.0}, X[a], y[a], X[q], y[q], seed, X.shape[1], None)


def null(name, seed, *_):
    design, width = name.split(":")
    rng = np.random.default_rng([7, seed, int(width), list(NULLS).index(design)])
    X = rng.uniform(0, 3, (600, int(width)))
    law, truth = NULLS[design]
    y = law(X[:, 0], rng, 600)
    for setting, model, cpu in fits(X, y, seed, max_depth=1, exact_form=True):
        report, searched = model.selection_report_ or [], len(model.search_result_.nodes)
        # A searched term is false when it does not read x0, and on pure noise always. A whole-equation
        # term is false when its equation holds every true term and it is not one of them.
        complete = truth <= {row["formula"] for row in report[searched:]}
        false = sum(row["screened"] and (not truth or "x0" not in row["formula"]) for row in report[:searched])
        false += sum(row["screened"] and complete and row["formula"] not in truth for row in report[searched:])
        yield {"name": name, "noise": 0.0, "seed": seed, "columns": X.shape[1], "setting": setting, "cpu": cpu,
               "fdp": false / max(1, sum(row["screened"] for row in report)), "used": model.whole_equation_used_,
               "junk": max(study.inputs_of(model), default=0) > 0}


def table_names():
    names = []
    for path in sorted(Path(study.os.environ["PMLB_CACHE"]).glob("*.tsv.gz")):
        if not path.name.startswith(("feynman", "strogatz")):
            data = pd.read_csv(path, sep="\t", nrows=5000)
            if "target" in data and 6 <= data.shape[1] <= 13 and data["target"].nunique() > 10 and len(data) >= 40:
                names.append(path.name[:-7])
    return names


STUDIES = {  # name: function, names, seeds, noise levels, junk columns
    "srbench_junk": (srbench, lambda: sorted(study.LAWS), 3, (0.0, 0.1), True),
    "srbench": (srbench, lambda: sorted(study.LAWS), 3, (0.0, 0.1), False),
    "new_laws_junk": (new_laws, lambda: list(published.LAWS), 3, (0.0, 0.1), True),
    "new_laws": (new_laws, lambda: list(published.LAWS), 3, (0.0, 0.1), False),
    "tables": (tables, table_names, 5, (0.0,), False),
    "null": (null, lambda: [f"{d}:{p}" for d in NULLS for p in (5, 8)], 300, (0.0,), False),
}


def job(task):
    logging.disable(logging.CRITICAL)
    warnings.simplefilter("ignore")
    return list(STUDIES[task[0]][0](*task[1:]))


def interval(gap):
    """Mean difference in points, laws weighted equally, and its 95% interval over laws."""
    law = 100 * gap.groupby("name").mean().to_numpy(float)
    draws = law[np.random.default_rng(0).integers(0, len(law), (10_000, len(law)))].mean(axis=1)
    return f"{law.mean():+.1f} ({np.percentile(draws, 2.5):.1f} to {np.percentile(draws, 97.5):.1f})"


def report():
    print("# The extra search on a few of the inputs: tables\n\nWritten by `run.py --report`; `README.md` reads them.\n")
    print("| laws | splits | exact, without / with | gained / lost | points (95% interval over laws) | reads a junk column "
          "| laws up / down by 0.005 of R² | largest fall | time |\n| :-- |" + " --: |" * 8)
    for name in STUDIES:
        data = pd.read_csv(HERE / "results" / f"{name}.csv.gz")

        def wide(column):
            return data.pivot_table(index=["name", "seed", "noise"], columns="setting", values=column).astype(float)

        time_ratio = (wide("cpu")["with"] / wide("cpu")["without"]).median()
        if name == "null":
            rates = 100 * data.groupby(["name", "setting"])["fdp"].mean().unstack()
            used = 100 * data[data["setting"] == "with"].groupby("name")["used"].mean()
            print("\n| 300 replicates, 600 rows | false discovery rate, without | with | whole equation used, with |"
                  "\n| :-- | --: | --: | --: |")
            for design, row in rates.iterrows():
                print(f"| {design.replace(':', ', ')} inputs | {row['without']:.1f}% | {row['with']:.1f}% | {used[design]:.0f}% |")
            continue
        r2 = wide("r2")
        change = (r2["with"] - r2["without"]).groupby(["noise", "name"]).mean()
        tail = (f"{(change > 0.005).sum()} / {(change < -0.005).sum()} | {change.min():.3f} ({change.idxmin()[1]}) "
                f"| {time_ratio:.2f} |")
        if name == "tables":
            real = ~change.index.get_level_values("name").str.contains("_fri_")
            print(f"\n| PMLB tables, 5 to 12 inputs | tables up / down by 0.005 of R² | largest fall | time |\n| :-- |"
                  f" --: | --: | --: |\n| {len(change)}, of which {(~real).sum()} named `fri` | {tail}")
            print(f"\nThe {(change > 0.005).sum()} that rose: "
                  f"{', '.join(change[change > 0.005].index.get_level_values('name'))}.")
            continue
        exact, junk = wide("exact"), 100 * wide("junk").mean()
        gap = exact["with"] - exact["without"]
        print(f"| {name} | {len(r2)} | {100 * exact['without'].mean():.1f} / {100 * exact['with'].mean():.1f}% "
              f"| {(gap > 0).sum()} / {(gap < 0).sum()} | {interval(gap)} | {junk['without']:.1f} / {junk['with']:.1f}% | {tail}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("studies", nargs="*", choices=[*STUDIES, []])
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.report:
        report()
    for name in args.studies:
        _, names, seeds, noises, junk = STUDIES[name]
        tasks = [(name, n, s, z, junk) for s in range(seeds) for z in noises for n in names()]
        with get_context("fork").Pool(args.workers, maxtasksperchild=30) as pool:
            rows = [row for part in pool.imap_unordered(job, tasks) for row in part]
        table = pd.DataFrame(rows).sort_values(["name", "noise", "seed", "setting"])
        table.to_csv(HERE / "results" / f"{name}.csv.gz", index=False)
        print(name, len(rows) // 2, "splits")
