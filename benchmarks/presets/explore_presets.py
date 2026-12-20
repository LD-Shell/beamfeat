"""Generate the local preset comparison from archived split records."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from evaluate import HERE, read
from panels import law

FIELDS = ("r2", "nodes", "simplified", "terms", "undefined", "structure", "features")
METHODS = ("default", "compact", "minimal")
LIMITS = ("default", "compact", "width_only", "cap_only")


def study(rows, *, limits=False, errors=None):
    methods = LIMITS if limits else METHODS
    panels = defaultdict(dict)
    for r in rows:
        if r["id"] in methods:
            panels[r["pool"], r["split"]][r["id"]] = r
    for records in panels.values():
        assert set(records) == set(methods)
        r = records["default"]
        label = f"n={r['n']} · p={r['p']} · split {r['split']}"
        notes = [f"model seed {r['seed']}"]
        if "study" in r:
            group = r["study"]
            values = {k: [records[k]["r2"], records[k]["nodes"]] for k in METHODS}
            notes.extend(
                f"{k} used {records[k]['terms']} terms ({records[k]['undefined']} undefined)" for k in METHODS
            )
            yield group, (r["family"], label, " · ".join(notes), r["n"], r["p"], values)
            continue
        group = r["panel"]
        values = {k: [records[k][f] for f in FIELDS] for k in methods}
        if limits:
            notes.append(
                "Post hoc check. width_only uses width 25 and cap 50. "
                "cap_only uses width 50 and cap 25. compact sets both to 25."
            )
        elif group == "real" and errors:
            flagged = [k for k in methods if errors[r["family"], r["split"], k]["warned"] == "True"]
            notes.append("Extrapolation warning for " + (", ".join(flagged) or "none of the three fits"))
        if group == "synthetic":
            label += f" · noise {r['noise']} · pool {r['rep']}"
            terms = law(r["stage"], r["family"], r["strength"])[0]
            notes.extend([r["disturbance"], f"target {sum(terms)}"])
            if r["p"] > 6 and r["proxies"]:
                notes.append("correlated inputs")
            if not limits:
                for k in methods:
                    values[k].append(records[k]["basis"])
        if limits:
            group = "limits_" + group
        yield group, (r["family"], label, " · ".join(notes), r["n"], r["p"], values)


def build(output):
    panels = defaultdict(list)
    with (HERE / "final_errors.csv").open() as f:
        errors = {(r["dataset"], int(r["split"]), r["preset"]): r for r in csv.DictReader(f)}
    for stage in ("final", "control", "panel", "release"):
        for key, row in study(read(stage), errors=errors):
            panels[key].append(row)
    for key, row in study(read("final") + read("limits"), limits=True):
        panels[key].append(row)
    titles = {k: k.replace("_", " ").capitalize() for k in panels}
    titles.update(
        synthetic="New laws",
        real="New real datasets",
        black_box="SRBench · black box",
        first_principles="SRBench · laws",
        wide="Wide · 75/25",
        highdim="Wide · 70/30",
        limits_synthetic="Width and cap · laws",
        limits_real="Width and cap · real",
    )
    display = dict(base="default", arm="compact", stage="synthetic", titles=titles)
    html = (HERE.parent / "complexity_ablation" / "template.html").read_text()
    html = html.replace("Which step changed the fit?", "How much does a shorter equation cost?")
    html = html.replace("inspect the stages of that fit", "compare its test scores and equation sizes")
    html = html.replace(
        "The simulated panels use full-precision unevaluated equations. Earlier studies count automatically evaluated expressions.",
        "Sizes count full-precision unevaluated equations.",
    )
    html = html.replace("/*DISPLAY*/{}", json.dumps(display))
    raw = json.dumps(panels, allow_nan=False, ensure_ascii=True, separators=(",", ":"))
    output.write_text(html.replace("/*RECORDS*/null", raw.replace("<", r"\u003c")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
