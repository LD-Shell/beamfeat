"""Check paired records against the release comparison and tabulate results."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "paired.jsonl.gz"
WIDE = (
    "communities_p100 superconduct_p81 tecator_p100 eyedata_p200 riboflavin_p4088 "
    "ct_slices_p384 blogfeedback_p280 ujiindoorloc_p520 geomusic_p117"
)
INDEPENDENT = "concrete wine_red boston diabetes three_way kinetic sparse10 linear_ctrl friedman1"
REAL = {
    "independent": {"concrete", "wine_red", "boston", "diabetes"},
    "suite": {"california_housing", "diabetes", "mpg", "penguins", "diamonds", "tips"},
}
METHODS = ("default", "backward")


def records(path):
    with gzip.open(path, "rt") as f:
        yield from map(json.loads, f)


def verify(rows):
    previous = {
        (r["study"], r["item"]): r
        for r in records(HERE.parent / "fitted_frequency/comparison.jsonl.gz")
        if r["config"] == "default" and not r["item"].startswith("breast_cancer:")
    }
    extra = {
        (study, f"{name}:{seed}")
        for study, names in (("wide", WIDE), ("independent", INDEPENDENT))
        for name in names.split()
        for seed in range(5)
    }
    keys = {(r["study"], r["item"]) for r in rows}
    assert len(keys) == len(rows) == 1515 and keys == previous.keys() | extra
    for r in rows:
        key = r["study"], r["item"]
        if key in previous:
            ref, new = previous[key], r["default"]
            assert ref["formulas"] == new["features"], key
            if ref["score"] is not None:
                assert math.isclose(ref["score"], new["r2"], abs_tol=1e-8), key
        assert 2 <= r["common"] <= r["test"] and r["variance"] > 0
        assert r["default"]["choice"] is None and not r["default"]["validation_rows"]
        for method in METHODS:
            m = r[method]
            assert 0 <= m["undefined"] <= r["test"] - r["common"]
            assert (m["r2"] is None) == (m["undefined"] > 0)
            assert math.isclose(m["r2_common"], 1 - m["mse_common"] / r["variance"], abs_tol=1e-10)
            assert math.isfinite(m["r2_fallback"])
            if r["common"] == r["test"]:
                assert m["r2_common"] == m["r2"] == m["r2_fallback"]
            assert m["fit_cpu"] > 0 and m["fit_seconds"] > 0
            assert m["formula"] and m["nodes"] > 0
            assert len(m["features"]) == m["terms"] <= m["screen"]
            if m["terms"] < m["screen"]:
                assert m["scope"] != "printed equation"
            if m["choice"] is not None:
                assert m["validation_rows"] >= 10 and len(m["choice"]["positions"]) == m["terms"]
    print(len(rows), "pairs checked against", len(previous), "release baselines")


def group(study, dataset):
    if study in REAL:
        return "real" if dataset in REAL[study] else "synthetic"
    if study == "designs":
        return dataset.split("_")[0]
    return "all"


def summarize_split_group(study, name, rows):
    out = dict(study=study, group=group(study, name), dataset=name, splits=len(rows), p=rows[0]["p"])
    for method in METHODS:
        fits = [r[method] for r in rows]
        out.update(
            {
                f"{method}_r2": mean(m["r2_common"] for m in fits),
                f"{method}_median_r2": median(m["r2_common"] for m in fits),
                f"{method}_fallback": mean(m["r2_fallback"] for m in fits),
                f"{method}_undefined": sum(m["undefined"] for m in fits),
                f"{method}_nodes": median(m["nodes"] for m in fits),
                f"{method}_terms": median(m["terms"] for m in fits),
            }
        )
    choices = [r["backward"]["choice"] for r in rows if r["backward"]["choice"] is not None]
    return dict(
        **out,
        delta_r2=out["backward_r2"] - out["default_r2"],
        cpu_ratio=median(r["backward"]["fit_cpu"] / r["default"]["fit_cpu"] for r in rows),
        smaller=sum(r["backward"]["nodes"] < r["default"]["nodes"] for r in rows),
        choices=len(choices),
        nonprefix=sum(c["positions"] != list(range(len(c["positions"]))) for c in choices),
    )


def summarize(rows):
    by_dataset = defaultdict(list)
    for r in rows:
        by_dataset[r["study"], r["item"].rsplit(":", 1)[0]].append(r)
    details = [summarize_split_group(*key, by_dataset[key]) for key in sorted(by_dataset)]
    write("datasets.csv", details)
    totals = []
    for study, kind in sorted({(d["study"], d["group"]) for d in details}):
        cells = [d for d in details if (d["study"], d["group"]) == (study, kind)]
        total = dict(study=study, group=kind, datasets=len(cells))
        for col in ("splits", "choices", "nonprefix", "smaller", "default_undefined", "backward_undefined"):
            total[col] = sum(d[col] for d in cells)
        for col in ("default_r2", "backward_r2", "delta_r2", "default_fallback", "backward_fallback"):
            total[col] = mean(d[col] for d in cells)
        for col in (
            "default_nodes",
            "backward_nodes",
            "cpu_ratio",
            "default_median_r2",
            "backward_median_r2",
        ):
            total[col] = median(d[col] for d in cells)
        total.update(
            median_delta=median(d["delta_r2"] for d in cells),
            gains=sum(d["delta_r2"] > 0.005 for d in cells),
            losses=sum(d["delta_r2"] < -0.005 for d in cells),
        )
        totals.append(total)
    write("summary.csv", totals)


def outcomes(rows):
    result = []
    for study, group_name, fields in (
        ("independent", "synthetic", ["columns_recovered"]),
        ("suite", "synthetic", ["recovered"]),
        ("stress", "all", ["exact"]),
        ("feynman", "all", ["exact", "solved"]),
        ("junk", "all", ["junk_equation"]),
        ("designs", "null", ["screen", "terms"]),
        ("designs", "planted", ["true_term", "conditional_false", "marginal_false"]),
        ("designs", "proxy", ["true_term", "conditional_false", "marginal_false"]),
    ):
        cells = [
            r for r in rows if r["study"] == study and group(study, r["item"].split(":")[0]) == group_name
        ]
        for field in fields:
            pairs = [(r["default"][field], r["backward"][field]) for r in cells]
            eligible = [(a, b) for a, b in pairs if a is not None and b is not None]
            result.append(
                dict(
                    study=study,
                    group=group_name,
                    outcome=field,
                    total=len(cells),
                    eligible=len(eligible),
                    default=sum(bool(a) for a, _ in eligible),
                    backward=sum(bool(b) for _, b in eligible),
                    default_only=sum(bool(a) and not b for a, b in eligible),
                    backward_only=sum(bool(b) and not a for a, b in eligible),
                )
            )
    write("outcomes.csv", result)


def write(filename, results):
    with (HERE / filename).open("w", newline="") as f:
        writer = csv.DictWriter(f, results[0].keys(), lineterminator="\n")
        writer.writeheader()
        for row in results:
            writer.writerow({k: round(v, 8) if isinstance(v, float) else v for k, v in row.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", action="store_true", help="rebuild the archive from raw fits")
    args = parser.parse_args()
    if args.pack:
        rows = [json.loads(f.read_text()) for f in sorted((HERE / "raw").glob("*.json"))]
    else:
        rows = list(records(ARCHIVE))
    verify(rows)
    if args.pack:
        raw = "".join(json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n" for r in rows)
        ARCHIVE.write_bytes(gzip.compress(raw.encode(), mtime=0))
    summarize(rows)
    outcomes(rows)
