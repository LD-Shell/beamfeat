"""Training-only choices for fixed presets and five grids."""

from __future__ import annotations

from statistics import mean

PRESETS = {"default": 5, "compact": 6, "minimal": 8}
GRIDS = {
    "presets": tuple(PRESETS.values()),
    "shared": tuple(range(6)),
    "trig": (*range(6), 10, 11),
    "expanded": tuple(range(12)),
    "shallow": (0, 2, 5, 6, 8, 10),
}
TOLERANCE = 0.005


def summarize_folds(part, rows):
    """Resolve aliases inside each fold, retaining the nominal order for ranking."""
    lookup = {(r["fold"], r["index"]): r for r in rows}
    folds = part["folds"]
    assert all((r["dataset"], r["seed"]) == (part["dataset"], part["seed"]) for r in rows)
    expected = {(f, j) for f, fold in enumerate(folds) for j in fold["alias"]}
    assert len(lookup) == len(rows) and set(lookup) == expected
    scores, sizes = [], []
    for i in range(12):
        entries = [lookup[f, fold["alias"][i]] for f, fold in enumerate(folds)]
        scores.append(mean(r["r2"] for r in entries))
        sizes.append(mean(r["nodes"] for r in entries))
    eligible = {}
    for grid, ids in GRIDS.items():
        best = max(scores[i] for i in ids)
        eligible[grid] = [i for i in ids if scores[i] >= best - TOLERANCE]
    return dict(scores=scores, sizes=sizes, eligible=eligible)


def candidates(summary, aliases):
    nominal = set(PRESETS.values()).union(*summary["eligible"].values())
    return sorted({aliases[i] for i in nominal})


def select(summary, aliases, nodes):
    """Use only fold summaries and full-training node counts."""
    scores = summary["scores"]
    selected = dict(PRESETS)
    for grid, eligible in summary["eligible"].items():
        best = max(eligible, key=scores.__getitem__)
        fold = min(eligible, key=lambda i: (summary["sizes"][i], -scores[i]))
        refit = min(eligible, key=lambda i: (nodes[aliases[i]], -scores[i]))
        assert nodes[aliases[refit]] <= min(nodes[aliases[best]], nodes[aliases[fold]])
        selected[grid] = best
        selected[grid + "_fold"] = fold
        selected[grid + "_refit"] = refit
    return selected
