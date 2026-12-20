"""Condense the CSV reports for reading alongside the full split browser."""

from __future__ import annotations

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = {
    "A": "Default",
    "B": "Reserve only",
    "C": "Prefix",
    "D": "Backward",
    "E": "Light node cost",
    "F": "Strong node cost",
    "G": "Beam cost",
    "H": "All three",
    "R": "Reassign",
    "S": "Less search data",
    "T": "Less screening data",
    "J": "Light + beam",
    "K": "Light + backward",
    "L": "Beam + backward",
    "AD": "Adaptive reserve",
    "SE": "One standard error",
    "PF": "Pareto",
    "NP": "Adaptive cost",
    "XF": "Cross-fitted cap",
}


def read(stem):
    with (HERE / f"{stem}.csv").open() as f:
        return list(csv.DictReader(f))


def signed(x):
    return f"{float(x):+.5f}".replace("-0.00000", "0.00000").replace("+0.00000", "0.00000").replace("-", "−")


def table(header):
    return ["| " + " | ".join(header) + " |", "| --- |" + " ---: |" * (len(header) - 1)]


def accounting():
    stages = ("development", "validation", "final")
    entries = [
        {r["contrast"]: r for r in read(stage + "_contrasts") if r["group"] == "overall"} for stage in stages
    ]
    lines = [
        "## Where the score changes",
        "",
        "Mean paired R² changes with 95% intervals. The four rows from R − A through D − C "
        "sum to the total D − A before rounding. The search, screen and interaction rows "
        "sum to B − R. Effects in the last four rows come from the factorial comparison.",
        "",
        *table(["Effect", *[stage.title() for stage in stages]]),
    ]
    effects = {
        "reserve": "B − A, reserve",
        "reassignment": "R − A, reassign",
        "reduced_both": "B − R, reduce both",
        "prefix": "C − B, prefix",
        "deletion": "D − C, deletion",
        "backward_total": "D − A, total",
        "search_only": "S − R, search",
        "screen_only": "T − R, screen",
        "sample_interaction": "B − S − T + R",
        "node_beam": "Node × beam",
        "node_backward": "Node × D",
        "beam_backward": "Beam × D",
        "three_way": "Node × beam × D",
    }
    for name, label in effects.items():
        fields = [label]
        for entry in entries:
            r = entry[name]
            fields.append(f"{signed(r['mean_delta'])} [{signed(r['mean_low'])}, {signed(r['mean_high'])}]")
        lines.append("| " + " | ".join(fields) + " |")
    lines += [
        "",
        "The next table counts identical prediction vectors, losses and gains above 0.005, "
        "and pools with a loss above 0.005 on both splits. Counts refer to splits unless labelled pools.",
        "",
        *table(["Stage", "Pair", "Splits", "Identical", "Losses", "Gains", "Pools", "Lost twice"]),
    ]
    for stage in stages:
        changes = read(stage + "_transitions")
        repeat = read(stage + "_repeat")
        for pair in ("B-A", "B-R", "C-B", "D-C", "D-A", "J-A", "J-E"):
            freq = next(
                r
                for r in repeat
                if r["family"] == "all" and r["threshold"] == "0.005" and r["contrast"] == pair
            )
            counts = [
                str(sum(int(r[k]) for r in changes if r["contrast"] == pair))
                for k in ("splits", "same_prediction", "losses", "gains")
            ]
            fields = [stage.title(), pair.replace("-", " − "), *counts, freq["pools"], freq["losses_both"]]
            lines.append("| " + " | ".join(fields) + " |")
    return lines + [""]


def signal(stage):
    all_rows = read(stage + "_groups")
    rows = [r for r in all_rows if r["group"] == "overall"]
    assert len(rows) == len(ARMS)
    lines = [
        f"## {stage.title()}",
        "",
        f"{rows[0]['splits']} paired splits from {rows[0]['pools']} independent pools. "
        f"Each method also has {rows[0]['timed']} uncached profile fits.",
        "",
        *table(
            [
                "Method",
                "R²",
                "Mean Δ [95% interval]",
                "Median Δ",
                "Worst Δ",
                "Losses",
                "NRMSE",
                "Nodes",
                "Terms",
                "Matches",
                "CPU ×",
                "MiB",
            ]
        ),
    ]
    for r in rows:
        name = r["arm"] + " · " + ARMS[r["arm"]]
        ci = f"{signed(r['mean_delta'])} [{signed(r['mean_low'])}, {signed(r['mean_high'])}]"
        fields = [
            name,
            f"{float(r['r2']):.4f}",
            ci,
            signed(r["median_delta"]),
            signed(r["worst"]),
            r["loss005"],
            f"{float(r['nrmse']):.4f}",
            f"{float(r['median_nodes']):g}",
            f"{float(r['median_terms']):g}",
            str(round(float(r["recovery"]) * int(r["splits"]))),
            f"{float(r['cpu_ratio']):.2f}",
            f"{float(r['peak_mib']):.1f}",
        ]
        lines.append("| " + " | ".join(fields) + " |")
    lines += [
        "",
        f"[All outcomes and subgroups]({stage}_groups.csv) · "
        f"[Paired contrasts]({stage}_contrasts.csv) · [Term changes]({stage}_transitions.csv) · "
        f"[Repeated losses]({stage}_repeat.csv) · [Losses above 0.10]({stage}_losses.csv) · "
        f"[Decision criteria]({stage}_gates.csv)",
        "",
    ]
    lines += table(["Group", "Splits", "A R²", "B − A", "C − B", "D − C", "D − A", "J − A", "J nodes / A"])
    for field in ("family", "n", "p", "noise", "strength", "correlated", "disturbance", "true_size"):
        for level in sorted({r["level"] for r in all_rows if r["group"] == field}):
            block = {r["arm"]: r for r in all_rows if r["group"] == field and r["level"] == level}

            def delta(m):
                return float(block[m]["mean_delta"])

            label = f"{field} · {level}".replace("_", " ")
            fields = [
                label,
                block["A"]["splits"],
                f"{float(block['A']['r2']):.4f}",
                signed(delta("B")),
                signed(delta("C") - delta("B")),
                signed(delta("D") - delta("C")),
                signed(delta("D")),
                signed(delta("J")),
                f"{float(block['J']['size_ratio']):.3f}",
            ]
            lines.append("| " + " | ".join(fields) + " |")
    return lines + [""]


def controls():
    rows = [r for r in read("control_groups") if r["group"] == "family"]
    lines = [
        "## Controls",
        "",
        "Each global-null pool contributes one indicator of any rejection. "
        "The interval uses the 120 independent pools. Near-constant results use 24 additional pools.",
        "",
        *table(["Method", "Any rejection", "95% interval", "Near-constant 1 − R²", "Near-constant RMSE"]),
    ]
    for code, name in ARMS.items():
        r = {x["level"]: x for x in rows if x["arm"] == code}
        null, tiny = r["null"], r["near_constant"]
        lines.append(
            f"| {code} · {name} | {round(120 * float(null['any_rejection']))}/120 | "
            f"[{float(null['null_low']):.3f}, {float(null['null_high']):.3f}] | "
            f"{1 - float(tiny['r2']):.3g} | {float(tiny['rmse']):.3g} |"
        )
    return lines + ["", "[All controls](control_groups.csv) · [Contrasts](control_contrasts.csv)"]


if __name__ == "__main__":
    text = [
        "# Paired results",
        "",
        *accounting(),
        "## Reading the stage tables",
        "",
        "The first table in each signal stage gives mean test R², paired changes against A, "
        "losses greater than 0.005, mean normalized RMSE, median full nodes and terms, "
        "exact structural matches, median paired CPU ratio and median peak process RSS. "
        "Intervals resample independent pools within each family and sample size.",
        "",
        "The second table uses paired means and the ratio of total nodes. "
        "Here n counts training rows and p counts input columns. True size counts nodes "
        "of the generating formula. The [methods](METHODS.md) define the measures and limitations.",
        "",
    ]
    for stage in ("final", "validation", "development"):
        text.extend(signal(stage))
    text.extend(controls())
    (HERE / "RESULTS.md").write_text("\n".join(text) + "\n")
