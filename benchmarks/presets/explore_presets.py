"""Generate the local preset comparison from archived split records."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from evaluate import HERE, read
from panels import law

FIELDS = ("r2", "nodes", "simplified", "terms", "undefined", "structure", "features")
METHODS = ("default", "compact", "minimal")


def study(rows):
    panels = defaultdict(dict)
    for r in rows:
        if r["id"] in METHODS:
            panels[r["pool"], r["split"]][r["id"]] = r
    for records in panels.values():
        assert set(records) == set(METHODS)
        r = records["default"]
        label = f"n={r['n']} · p={r['p']} · split {r['split']}"
        notes = [f"model seed {r['seed']}"]
        if "study" in r:
            group = r["study"]
            values = {k: [records[k]["r2"], records[k]["nodes"]] for k in METHODS}
            notes.extend(f"{k} used {records[k]['terms']} terms" for k in METHODS)
            yield group, (r["family"], label, " · ".join(notes), None, None, values)
            continue
        group = r["panel"]
        values = {k: [records[k][f] for f in FIELDS] for k in METHODS}
        if group == "synthetic":
            label += f" · noise {r['noise']} · pool {r['rep']}"
            terms = law(r["stage"], r["family"], r["strength"])[0]
            notes.extend([r["disturbance"], f"target {sum(terms)}"])
            if r["p"] > 6 and r["proxies"]:
                notes.append("correlated inputs")
            for k in METHODS:
                values[k].append(records[k]["basis"])
        yield group, (r["family"], label, " · ".join(notes), r["n"], r["p"], values)


def build(output):
    panels = defaultdict(list)
    for stage in ("final", "control", "panel", "release"):
        for key, row in study(read(stage)):
            panels[key].append(row)
    titles = {k: k.replace("_", " ").capitalize() for k in panels}
    titles.update(
        synthetic="New laws",
        real="New real datasets",
        black_box="SRBench · black box",
        first_principles="SRBench · laws",
        wide="Wide · 75/25",
        highdim="Wide · 70/30",
    )
    display = dict(base="default", arm="compact", stage="synthetic", titles=titles)
    html = (HERE.parent / "complexity_ablation" / "template.html").read_text()
    html = html.replace("Which step changed the fit?", "How much does a shorter equation cost?")
    html = html.replace("inspect the stages of that fit", "compare all three presets")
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
