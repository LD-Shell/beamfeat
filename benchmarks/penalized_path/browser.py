"""Build an offline paired split browser using the original comparison template."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from run_path import ARMS, HERE, PREVIOUS, archive, key

FIELDS = ("r2", "nodes", "simplified", "terms", "undefined", "structure", "features")


def entry(row, proofs):
    label = f"n={row['n']} · p={row['p']} · noise {row['noise']} · pool {row['rep']} · split {row['split']}"
    notes = [row["strength"], row["disturbance"], f"seed {row['seed']}"]
    if row["correlated"]:
        notes.append("correlated inputs")
    if row["truth"] != "0":
        notes.append("target " + row["truth"])
    if row["P"]["inner"]:
        notes.append(f"{row['P']['reserved']} validation rows")
        for m in "PH":
            choice = row[m]["inner"]
            notes.append(f"{m} validation R² {choice['chosen']:.4f} across {choice['trials']} trials")
    values = {m: [row[m][k] for k in FIELDS] for m in ARMS}
    if row["stage"] == "fresh":
        for m in ARMS:
            values[m].append(proofs.get((key(row), m)))
    return row["family"], label, " · ".join(notes), row["n"], row["p"], values


def studies():
    with (HERE / "recovery_check.csv").open() as f:
        proofs = {(r["case"], r["arm"]): r["proven"] == "True" for r in csv.DictReader(f)}
    result = {stage: [entry(row, proofs) for row in archive(stage)] for stage in ("fresh", "control")}
    with (HERE / "earlier.csv").open() as f:
        for row in csv.DictReader(f):
            values = {m: (float(row[m]), int(row[m + "_nodes"])) for m in ARMS}
            note = " · ".join(f"{m} kept {row[m + '_terms']} terms" for m in "QPH")
            result.setdefault(row["study"], []).append(
                (row["dataset"], f"Split {row['split']}", note, None, None, values)
            )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = json.dumps(studies(), ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    html = (PREVIOUS / "template.html").read_text()
    args.output.write_text(html.replace("/*RECORDS*/null", raw.replace("<", r"\u003c")))
