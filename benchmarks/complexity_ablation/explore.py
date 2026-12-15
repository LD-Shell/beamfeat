"""Build a standalone, offline split browser from the checked records."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from methods import ARMS
from previous import load

HERE = Path(__file__).resolve().parent


def paired():
    studies = {}
    for stage in ("final", "validation", "development", "control"):
        entries = []
        with gzip.open(HERE / f"{stage}.jsonl.gz", "rt") as f:
            for row in map(json.loads, f):
                label = f"n={row['n']} · p={row['p']} · noise {row['noise']} · pool {row['rep']} · split {row['split']}"
                detail = f"{row['strength']} · {row['disturbance']} · seed {row['seed']}"
                if row["correlated"]:
                    detail += " · correlated inputs"
                entries.append(
                    [
                        row["family"],
                        label,
                        detail,
                        row["n"],
                        row["p"],
                        {
                            arm: [
                                row[arm][k]
                                for k in (
                                    "r2",
                                    "nodes",
                                    "simplified",
                                    "terms",
                                    "undefined",
                                    "structure",
                                    "features",
                                )
                            ]
                            for arm in ARMS
                        },
                    ]
                )
        studies[stage] = entries
    for stage, name, split, values in load():
        studies.setdefault(stage, []).append(
            [name, f"Split {split}", "Earlier comparison", None, None, values]
        )
    return studies


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    target = parser.parse_args().output
    raw = json.dumps(paired(), separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    template = (HERE / "template.html").read_text()
    target.write_text(template.replace("/*RECORDS*/null", raw.replace("<", r"\u003c")))
