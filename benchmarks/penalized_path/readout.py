"""Build the compact tables without rerunning the fits."""

from __future__ import annotations

import csv

from run_path import ARMS, HERE

from tables import signed, table  # isort: skip

METHODS = {
    "A": "Default",
    "B": "Reserve",
    "C": "Path",
    "D": "Backward",
    "J": "Costs",
    "Q": "Costs + reserve",
    "P": "Costs + path",
    "H": "Costs + backward",
}


def read(stem):
    with (HERE / f"{stem}.csv").open() as f:
        return list(csv.DictReader(f))


def line(*cells):
    return "| " + " | ".join(map(str, cells)) + " |"


def score(row):
    return f"{signed(row['mean_delta'])} [{signed(row['mean_low'])}, {signed(row['mean_high'])}]"


def number(row, field):
    return float(row[field])


def report():
    fits = read("groups")
    pairs = read("pairs")
    lines = [
        "# Eight new laws",
        "",
        "864 paired splits from 432 independent pools. Δ is test R² relative to A. "
        "Intervals resample whole pools within each law and training size. "
        "Sizes and term counts are medians. Recovery counts exact structural matches. "
        "CPU is the median paired fit ratio. Memory is the median process peak in MiB.",
        "",
        *table(
            [
                "Method",
                "Mean R²",
                "Mean Δ [95% interval]",
                "Median Δ",
                "NRMSE",
                "Nodes",
                "Terms",
                "Matches",
                "CPU ×",
                "MiB",
            ]
        ),
    ]
    for r in fits:
        if r["group"] != "overall":
            continue
        lines.append(
            line(
                r["arm"] + " · " + METHODS[r["arm"]],
                f"{number(r, 'r2'):.5f}",
                score(r),
                signed(r["median_delta"]),
                f"{number(r, 'nrmse'):.4f}",
                f"{number(r, 'median_nodes'):g}",
                f"{number(r, 'median_terms'):g}",
                round(number(r, "recovery") * int(r["splits"])),
                f"{number(r, 'cpu_ratio'):.2f}",
                f"{number(r, 'peak_mib'):.1f}",
            )
        )
    lines.extend(
        [
            "",
            "## Individual splits",
            "",
            "Subtract the second setting from the first. Losses and gains exceed 0.005. "
            "Lost twice counts pools with a loss on both splits. Identical counts matching "
            "prediction vectors. Size is the ratio of total full-precision nodes.",
            "",
            *table(
                [
                    "Pair",
                    "Mean Δ [95% interval]",
                    "Median Δ",
                    "Worst Δ",
                    "Losses",
                    "Gains",
                    "Lost twice",
                    "Identical",
                    "Size",
                    "Forms gained / lost",
                ]
            ),
        ]
    )
    for r in pairs:
        if r["group"] == "overall":
            lines.append(
                line(
                    r["contrast"].replace("-", " − "),
                    score(r),
                    signed(r["median_delta"]),
                    signed(r["worst"]),
                    r["loss005"],
                    r["gain005"],
                    r["lost_twice"],
                    r["same_prediction"],
                    f"{number(r, 'size_ratio'):.3f}",
                    r["gained"] + " / " + r["lost"],
                )
            )
    lines.extend(
        [
            "",
            "## Subgroups",
            "",
            "Paired mean changes and median node counts. Q − J includes reassignment. "
            "P − Q isolates prefix selection. P − H measures omitting deletion. "
            "Subgroups overlap and the widths include all relevant inputs.",
            "",
            *table(
                ["Group", "Splits", "A R²", "Q − J", "P − Q", "P − H", "P − C", "P − A", "J / P / H nodes"]
            ),
        ]
    )
    for group in (
        "family",
        "n",
        "p",
        "noise",
        "strength",
        "correlated",
        "disturbance",
        "true_size",
        "family_n",
    ):
        for value in dict.fromkeys(r["level"] for r in fits if r["group"] == group):
            outcomes = {r["arm"]: r for r in fits if r["group"] == group and r["level"] == value}
            assert set(outcomes) == set(ARMS)
            contrasts = {r["contrast"]: r for r in pairs if r["group"] == group and r["level"] == value}
            lines.append(
                line(
                    f"{group} · {value}".replace("_", " "),
                    outcomes["A"]["splits"],
                    f"{number(outcomes['A'], 'r2'):.4f}",
                    *(signed(contrasts[c]["mean_delta"]) for c in ("Q-J", "P-Q", "P-H", "P-C", "P-A")),
                    " / ".join(f"{number(outcomes[m], 'median_nodes'):g}" for m in "JPH"),
                )
            )
    lines.extend(
        [
            "",
            "[All estimates](groups.csv) · [Contrasts](pairs.csv) · [Interactions](interactions.csv) · "
            "[Validation scores](validation.csv) · [Calibration](control.csv) · [Seed variation](seeds.csv) · "
            "[Decision](decision.csv) · [Individual splits](splits.csv) · [Earlier data](previous.csv)",
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    (HERE / "RESULTS.md").write_text(report())
