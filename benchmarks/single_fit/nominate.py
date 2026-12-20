"""Nominate fixed alternatives without opening any benchmark or final outcomes."""

import argparse
import json
import os
from pathlib import Path
from statistics import mean

from panels_single import cases

CANDIDATES = {
    "balanced": ("A", "B", "C", "D", "E", "F", "wide2"),
    "compact": ("compact3", "compact2t", "D"),
    "minimal": ("minimal3", "minimal2t", "minimal3t"),
}


def rank(records, alternatives):
    rankings = {}
    for role, labels in alternatives.items():
        scores = []
        for label in labels:
            delta = {}
            for panel in ("synthetic", "real"):
                delta[panel] = mean(
                    r["models"][label]["r2"] - r["models"][role]["r2"] for r in records if r["panel"] == panel
                )
            scores.append(
                dict(
                    method=label,
                    **delta,
                    gain=mean(delta.values()),
                    nodes=sum(r["models"][label]["nodes"] for r in records),
                )
            )
        rankings[role] = sorted(scores, key=lambda r: (-r["gain"], r["nodes"], r["method"]))
    return rankings


def nominate(development, validation):
    first = rank(development, CANDIDATES)
    shortlist = {k: [r["method"] for r in rows[:2]] for k, rows in first.items()}
    second = rank(validation, shortlist)
    return dict(
        development=first, validation=second, choices={k: rows[0]["method"] for k, rows in second.items()}
    )


def stage_data(root, stage):
    if stage not in ("development", "validation"):
        raise ValueError("Only development and validation feed the ranking")
    records = []
    for key, j in cases(stage):
        data = json.loads((root / "091" / "fresh" / stage / f"{key}_{j}.json").read_bytes())
        assert (data["dataset"], data["seed"], data["stage"], data["version"]) == (key, j, stage, "091")
        records.append(data)
    return records


def write_once(path, data):
    if path.exists():
        if data != json.loads(path.read_bytes()):
            raise ValueError(f"Different nominations in {path}")
    else:
        path.write_text(json.dumps(data, sort_keys=True, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shortlist", action="store_true")
    args = p.parse_args()
    root = Path(os.environ["RUNS"])
    development = stage_data(root, "development")
    first = rank(development, CANDIDATES)
    write_once(root / "shortlist.json", first)
    if not args.shortlist:
        nomination = nominate(development, stage_data(root, "validation"))
        write_once(root / "nominations.json", nomination)
        print(nomination["choices"])
