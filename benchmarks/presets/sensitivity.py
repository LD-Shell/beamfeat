"""Descriptive sensitivity of the rankings. Never used to select settings."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from evaluate import options, read
from report_presets import save
from select_presets import TARGETS, WEIGHTS, paired, penalty, stats


def omissions(stage):
    cells = defaultdict(list)
    for r, b in paired(read(stage), "s00"):
        cells[r["id"], r["panel"]].append((r, b))
    configs = options(stage)
    full = {k: stats(pairs) for k, pairs in cells.items()}
    for panel in WEIGHTS:
        names = sorted({r["family"] for r, b in cells["s00", panel]})
        for omitted in names:
            scores = {}
            for name in configs:
                reduced = stats([(r, b) for r, b in cells[name, panel] if r["family"] != omitted])
                scores[name] = {}
                for objective in TARGETS:
                    scores[name][objective] = sum(
                        weight * penalty(reduced if key == panel else full[name, key], objective)
                        for key, weight in WEIGHTS.items()
                    )
            for objective in TARGETS:
                winner = min(scores, key=lambda k: (scores[k][objective], len(configs[k]), k))
                yield dict(
                    stage=stage,
                    panel=panel,
                    omitted=omitted,
                    objective=objective,
                    first=winner,
                    score=scores[winner][objective],
                )


def influence(stage):
    groups = defaultdict(list)
    for r, b in paired(read(stage), "s00"):
        groups[r["id"], r["panel"]].append((r, b))
    for (name, panel), pairs in sorted(groups.items()):
        delta = np.array([r["r2"] - b["r2"] for r, b in pairs])
        best, worst = delta.argmax(), delta.argmin()

        def case(i):
            r = pairs[i][0]
            return f"{r['pool']}_{r['split']}"

        yield dict(
            stage=stage,
            id=name,
            panel=panel,
            mean=delta.mean(),
            best=case(best),
            gain=delta[best],
            without_best=np.delete(delta, best).mean(),
            worst=case(worst),
            loss=delta[worst],
            without_worst=np.delete(delta, worst).mean(),
            identical=sum(r["prediction"] == b["prediction"] for r, b in pairs),
        )


if __name__ == "__main__":
    for name, table in [("omissions", omissions), ("influence", influence)]:
        save(name, [row for stage in ("development", "validation") for row in table(stage)])
