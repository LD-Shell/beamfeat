"""The default fit before and after the relevant inputs were tried first. See PLAN.md.

    python run.py second_3 second_20 second_0 srbench_3 srbench_0 tables null formulas_3
    python run.py --report > TABLES.md

Both fits of a split share one beam search. "before" runs the step as it was at commit BEFORE, read from git.
SRBench's laws and PMLB's tables are read as in ../run.py ($SRBENCH_GT_DATA, $PMLB_CACHE).
"""
import argparse
import importlib.util
import logging
import re
import subprocess
import sys
import time
import warnings
import zlib
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parent
BEFORE = "b56ef3c"
sys.path.insert(0, str(HERE))
from formulas import FORMULAS, SECOND  # noqa: E402

_spec = importlib.util.spec_from_file_location("few_inputs_run", HERE.parent / "few_inputs" / "run.py")
few = importlib.util.module_from_spec(_spec)
sys.modules["few_inputs_run"] = few
_spec.loader.exec_module(few)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import beamfeat._base as base  # noqa: E402
import beamfeat._whole_equation as step  # noqa: E402
from beamfeat import BeamFeatRegressor  # noqa: E402

LAWS = {name: (text, ranges) for name, text, ranges in FORMULAS + SECOND}
_source = subprocess.run(["git", "show", f"{BEFORE}:src/beamfeat/_whole_equation.py"], cwd=HERE, capture_output=True,
                         text=True, check=True).stdout
_module = importlib.util.module_from_spec(importlib.util.spec_from_loader("beamfeat._step_before", loader=None))
sys.modules["beamfeat._step_before"] = _module
exec(compile(_source, "step_before", "exec"), _module.__dict__)


def _before(leaves, evaluate, inputs, target, seed, angles=()):
    return _module.whole_equation(leaves, evaluate, inputs, target, seed)


def fits(X, y, seed, **settings):
    """The model and its CPU seconds before and after, the beam search counted in both."""
    base.BeamSearch.run = few._run_once
    few._shared.clear()
    for setting, function in (("before", _before), ("after", step.whole_equation)):
        base.whole_equation = function
        start = time.process_time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = BeamFeatRegressor(random_state=seed, **settings).fit(X, y)
        yield setting, model, time.process_time() - start + (few._shared["seconds"] if setting == "after" else 0.0)


few.fits = fits


def formulas(name, seed, noise, junk):
    text, ranges = LAWS[name]
    code, rng = zlib.crc32(name.encode()), np.random.default_rng([zlib.crc32(name.encode()), seed])
    n, real = 1500, len(ranges)
    X = np.column_stack([low + (high - low) * rng.uniform(size=n) for low, high in ranges.values()])
    law = re.sub(r"[A-Za-z_]\w*", lambda m: f"x{list(ranges).index(m[0])}" if m[0] in ranges else m[0], text)
    y = few.published.values(few.published.parse(law), X).astype(float)
    assert np.isfinite(y).all(), name
    if junk:
        near = X[:, rng.integers(real)]
        follows = 0.7 * (near - near.mean()) / near.std() + 0.714 * rng.standard_normal(n)
        X = np.column_stack([X, 20 + 3 * follows, rng.uniform(1, 10, (n, junk - 2)), rng.normal(5, 1, n)])
    b = y[:500] + noise * y[:500].std() * np.random.default_rng([code, seed, 1]).standard_normal(500)
    for setting, model, cpu in fits(X[:500], b, seed):
        guess = few.study.predict(model, X[500:], b.mean())
        yield {"name": name, "noise": noise, "seed": seed, "columns": X.shape[1], "setting": setting, "cpu": cpu,
               "r2": few.r2_score(y[500:], guess), "used": model.whole_equation_used_,
               "junk": max(few.study.inputs_of(model), default=0) >= real,
               "exact": few.published.right_terms(model, X[500:], y[500:]),
               "model": str(model.sympy_equation(simplify=False))[:200]}


def srbench(name, seed, noise, junk):
    X, y, columns = few.study.sr.load_dataset("2021_gt", name)
    rng, real = np.random.default_rng([3, seed]), len(columns)
    order = rng.permutation(len(y))[:4000]
    X, y = X[order], y[order]
    X = few.study.add_junk(X, seed) if junk else X
    n = min(1000, round(0.75 * len(y)))
    b = y[:n] + noise * np.sqrt(np.mean(y[:n] ** 2)) * rng.standard_normal(n)
    names = columns + [f"x{i}" for i in range(real, X.shape[1])]

    def exact(model):
        if few.r2_score(y[n:], few.study.predict(model, X[n:], b.mean())) <= 0.5:
            return False
        formula = few.study.sr.rename_symbols(model.sympy_equation(simplify=False), names)
        return bool(few.study.exact(name, formula, columns, X[n:, :real]))

    yield from few.records({"name": name, "noise": noise}, X[:n], b, X[n:], y[n:], seed, real, exact)


def table_names():
    names = []
    for path in sorted(Path(few.study.os.environ["PMLB_CACHE"]).glob("*.tsv.gz")):
        if not path.name.startswith(("feynman", "strogatz")):
            data = pd.read_csv(path, sep="\t", nrows=5000)
            if "target" in data and 3 <= data.shape[1] <= 101 and data["target"].nunique() > 10 and len(data) >= 100:
                names.append(path.name[:-7])
    return names


def named(formulas):
    return lambda: [name for name, *_ in formulas]


STUDIES = {  # name: function, names, seeds, noise levels, added columns
    "second_3": (formulas, named(SECOND), range(3), (0.0, 0.1), 3),
    "second_20": (formulas, named(SECOND), range(3), (0.0, 0.1), 20),
    "second_0": (formulas, named(SECOND), range(3), (0.0, 0.1), 0),
    "formulas_3": (formulas, named(FORMULAS), range(3), (0.0, 0.1), 3),
    "srbench_3": (srbench, lambda: sorted(few.study.LAWS), range(3), (0.0, 0.1), 3),
    "srbench_0": (srbench, lambda: sorted(few.study.LAWS), range(3), (0.0, 0.1), 0),
    "tables": (few.tables, table_names, range(3, 6), (0.0,), 0),
    "null": (few.null, lambda: [f"{d}:{p}" for d in few.NULLS for p in (3, 8, 20)], range(200), (0.0,), 0),
}


def job(task):
    logging.disable(logging.CRITICAL)
    warnings.simplefilter("ignore")
    np.seterr(all="ignore")
    return list(STUDIES[task[0]][0](*task[1:]))


def together():
    """Conditions (a) and (f) over all their fits: the noise levels together, and every study's times."""
    data = pd.read_csv(HERE / "results/second_3.csv.gz")
    right = data.pivot_table(index=["name", "seed", "noise"], columns="setting", values="exact").astype(float)
    gap = right["after"] - right["before"]
    print(f"\n`second_3`, both noise levels: {(gap > 0).sum()} gained and {(gap < 0).sum()} lost of {len(gap)}, "
          f"{few.interval(gap)} points.")
    times = [pd.read_csv(HERE / "results" / f"{name}.csv.gz").pivot_table(
        index=["name", "seed", "noise"], columns="setting", values="cpu") for name in STUDIES
        if name != "null" and (HERE / "results" / f"{name}.csv.gz").exists()]
    times = pd.concat(times)
    print(f"Fit time, all {len(times):,} pairs of fits: a median of {(times['after'] / times['before']).median():.2f} times that of before.")


def report():
    print("# The relevant inputs tried first: tables\n\nWritten by `run.py --report`; `README.md` reads them.\n")
    print("| data | fits | right, before / after | gained / lost | points (95% interval) | reads an added column "
          "| up / down by 0.005 of R² | largest fall | time |\n| :-- |" + " --: |" * 8)
    for name in STUDIES:
        path = HERE / "results" / f"{name}.csv.gz"
        if not path.exists():
            continue
        data = pd.read_csv(path)
        assert not data["cpu"].isna().any()

        def wide(column, rows=data):
            return rows.pivot_table(index=["name", "seed", "noise"], columns="setting", values=column).astype(float)

        ratio = (wide("cpu")["after"] / wide("cpu")["before"]).median()
        if name == "null":
            rates = 100 * data.groupby(["name", "setting"])["fdp"].mean().unstack()
            print("\n| 200 replicates, 600 rows | false discovery rate, before | after |\n| :-- | --: | --: |")
            for design, row in rates.iterrows():
                print(f"| {design.replace(':', ', ')} inputs | {row['before']:.1f}% | {row['after']:.1f}% |")
            continue
        r2 = wide("r2")
        change = (r2["after"] - r2["before"]).groupby(["noise", "name"]).mean()
        tail = (f"{(change > 0.005).sum()} / {(change < -0.005).sum()} | {change.min():.3f} ({change.idxmin()[1]}) "
                f"| {ratio:.2f} |")
        if name == "tables":
            print(f"\n| PMLB tables, 2 to 100 inputs | up / down by 0.005 of R² | largest fall | time |\n| :-- |"
                  f" --: | --: | --: |\n| {len(change)} | {tail}")
            moved = change[change.abs() > 0.005].droplevel("noise").sort_values()
            print("\n" + ", ".join(f"{k} {v:+.3f}" for k, v in moved.items()))
            continue
        for noise in sorted(data["noise"].unique()):
            rows = data[data["noise"] == noise]
            right, junk = wide("exact", rows), 100 * wide("junk", rows).mean()
            gap = right["after"] - right["before"]
            moved = change[noise]
            print(f"| {name}, noise {noise:g} | {len(right)} | {100 * right['before'].mean():.1f}% / {100 * right['after'].mean():.1f}% "
                  f"| {(gap > 0).sum()} / {(gap < 0).sum()} | {few.interval(gap)} | {junk['before']:.1f}% / {junk['after']:.1f}% "
                  f"| {(moved > 0.005).sum()} / {(moved < -0.005).sum()} | {moved.min():.3f} ({moved.idxmin()}) "
                  f"| {(wide('cpu', rows)['after'] / wide('cpu', rows)['before']).median():.2f} |")
    together()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("studies", nargs="*", choices=[*STUDIES, []])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--report", action="store_true")
    options = parser.parse_args()
    if options.report:
        return report()
    for name in options.studies:
        _, names, seeds, levels, junk = STUDIES[name]
        tasks = [(name, n, s, z, junk) for s in seeds for n in names() for z in levels]
        start, rows = time.time(), []
        with get_context("fork").Pool(options.workers, maxtasksperchild=40) as pool:
            for i, got in enumerate(pool.imap_unordered(job, tasks), 1):
                rows += got
                if i % 100 == 0 or i == len(tasks):
                    print(name, i, "/", len(tasks), round(time.time() - start), "s", flush=True)
        data = pd.DataFrame(rows).sort_values(["name", "seed", "noise", "setting"])
        data.to_csv(HERE / "results" / f"{name}.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})


if __name__ == "__main__":
    main()
