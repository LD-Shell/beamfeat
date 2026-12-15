"""False discoveries with and without ``categorical_columns``, on null and planted targets.

``categorical_columns`` adds one indicator ``[x = c]`` per value of each named
column to the search. The indicators are built on the search rows, before the
screen sees anything, so the screen's guarantee should be unchanged. This
script measures it as ``null.py`` measures the other search options: the same
replicates are fitted with and without the option, and the screened set
(``parsimony=None``, the candidates whose nulls the screen rejected) is
recorded.

Designs (300 rows, 8 columns; x0 and x1 hold category codes, the other
columns are numbers):

    null_codes          y ~ N(0, 1) independent of X; x0 has 6 codes, x1 has 3,
                        x2..x7 ~ U(0.5, 3)
    null_codes_centred  the same with x2..x7 ~ U(-1, 1)
    null_many_codes     x0 has 60 codes (about 2 rows per code on the search
                        rows), x1 has 3, x2..x7 ~ U(-1, 1)
    planted_codes       y = x2*x3 + 1.5*[x0 = 4] + noise of half the law's sd;
                        X as in null_codes
    clf_null_codes      a classifier on labels drawn independently of X;
                        X as in null_codes

On a null design every screened feature is false. On the planted one a
screened feature is false when it uses none of x0, x2 and x3: such a feature
is independent of the target, so it is a null of the permutation test. An
indicator counts as its column.

Run from the repository root, with this checkout's ``src`` importable:

    python benchmarks/search_stress/categorical_null.py --out <dir>             # resumable
    python benchmarks/search_stress/categorical_null.py --out <dir> --tabulate
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from stress import _mean_se, provenance  # noqa: E402

DESIGNS = ("null_codes", "null_codes_centred", "null_many_codes", "planted_codes", "clf_null_codes")
SETTINGS = {"default": {}, "categorical_columns=[0,1]": {"categorical_columns": [0, 1]}}
FIELDS = ["design", "setting", "seed", "screened", "false", "seconds", "formulas"]


def make_data(design: str, seed: int):
    rng = np.random.default_rng([100 + DESIGNS.index(design), seed])
    n = 300
    low, high = (-1.0, 1.0) if design in ("null_codes_centred", "null_many_codes") else (0.5, 3.0)
    X = rng.uniform(low, high, (n, 8))
    X[:, 0] = rng.integers(0, 60 if design == "null_many_codes" else 6, n)
    X[:, 1] = rng.integers(0, 3, n)
    if design == "planted_codes":
        law = X[:, 2] * X[:, 3] + 1.5 * (X[:, 0] == 4)
        return X, law + 0.5 * law.std() * rng.standard_normal(n)
    if design == "clf_null_codes":
        return X, rng.integers(0, 2, n)
    return X, rng.standard_normal(n)


def run(out: Path, seeds: int, settings: dict, designs: list[str]) -> None:
    """Fit each design's replicates under every setting, one record file per design."""
    from beamfeat import BeamFeatClassifier, BeamFeatRegressor

    warnings.filterwarnings("ignore")
    for design in designs:
        path = out / f"{design}.csv"
        done = set()
        if path.exists():
            with path.open(newline="") as handle:
                done = {(r["setting"], int(r["seed"])) for r in csv.DictReader(handle)}
        else:
            with path.open("w", newline="") as handle:
                csv.DictWriter(handle, fieldnames=FIELDS).writeheader()
        truth = {"x0", "x2", "x3"} if design.startswith("planted") else set()
        estimator = BeamFeatClassifier if design.startswith("clf") else BeamFeatRegressor
        started = time.perf_counter()
        for seed in range(seeds):
            X, y = make_data(design, seed)
            for setting, kwargs in settings.items():
                if (setting, seed) in done:
                    continue
                clock = time.perf_counter()
                model = estimator(random_state=seed, parsimony=None, **kwargs).fit(X, y)
                seconds = time.perf_counter() - clock
                used = [set(node.columns()) for node in model.features_]
                row = {
                    "design": design, "setting": setting, "seed": seed,
                    "screened": len(used), "false": sum(1 for cols in used if not cols & truth),
                    "seconds": f"{seconds:.3f}", "formulas": " | ".join(model.feature_formulas_[:3]),
                }
                with path.open("a", newline="") as handle:
                    csv.DictWriter(handle, fieldnames=FIELDS).writerow(row)
        print(f"{design}: {time.perf_counter() - started:.0f} s", flush=True)


def tabulate(out: Path) -> str:
    rows = []
    for design in DESIGNS:
        if (out / f"{design}.csv").exists():
            with (out / f"{design}.csv").open(newline="") as handle:
                rows.extend(csv.DictReader(handle))
    groups: dict[tuple, dict[int, dict]] = {}
    for row in rows:
        groups.setdefault((row["design"], row["setting"]), {})[int(row["seed"])] = row
    settings = sorted({setting for _, setting in groups}, key=lambda s: (s != "default", s))
    lines = [
        "| design | setting | fits | any false, share of fits | FDR (mean FDP) | screened | fit s (median) "
        "| only this setting false / only default false |",
        "| :-- | :-- | --: | --: | --: | --: | --: | --: |",
    ]
    summary = {}

    def fmt(value):
        mean, se = value
        return f"{mean:.3f} ± {se:.3f}" if math.isfinite(se) else f"{mean:.3f}"

    for design in DESIGNS:
        base = groups.get((design, "default"), {})
        for setting in settings:
            members = groups.get((design, setting))
            if not members:
                continue
            any_false = [int(int(r["false"]) > 0) for r in members.values()]
            fdp = [int(r["false"]) / max(int(r["screened"]), 1) for r in members.values()]
            entry = {
                "fits": len(members),
                "any_false": _mean_se(any_false),
                "fdr": _mean_se(fdp),
                "screened": float(np.mean([int(r["screened"]) for r in members.values()])),
                "seconds_median": float(np.median([float(r["seconds"]) for r in members.values()])),
            }
            discordant = ""
            if setting != "default" and base:
                common = sorted(set(members) & set(base))
                only_here = sum(int(members[s]["false"]) > 0 and int(base[s]["false"]) == 0 for s in common)
                only_base = sum(int(base[s]["false"]) > 0 and int(members[s]["false"]) == 0 for s in common)
                entry["discordant"] = [only_here, only_base]
                discordant = f"{only_here} / {only_base}"
            summary[f"{design}|{setting}"] = entry
            lines.append(
                f"| {design} | {setting} | {entry['fits']} | {fmt(entry['any_false'])} | {fmt(entry['fdr'])} | "
                f"{entry['screened']:.2f} | {entry['seconds_median']:.2f} | {discordant} |"
            )
    table = "\n".join(lines)
    (out / "null.md").write_text(table + "\n")
    (out / "null.json").write_text(json.dumps(summary, indent=1) + "\n")
    return table


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seeds", type=int, default=200, help="replicates per design (default 200)")
    parser.add_argument("--designs", default=",".join(DESIGNS), help="comma-separated designs to run")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tabulate", action="store_true", help="only rebuild the table from the records")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.tabulate:
        designs = [design for design in args.designs.split(",") if design]
        info = {**provenance(), "seeds": args.seeds, "settings": SETTINGS}
        (args.out / f"provenance_{'_'.join(designs)}.json").write_text(json.dumps(info, indent=1) + "\n")
        print(json.dumps(info), flush=True)
        run(args.out, args.seeds, SETTINGS, designs)
    print(tabulate(args.out))


if __name__ == "__main__":
    main()
