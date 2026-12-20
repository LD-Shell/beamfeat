"""Secondary cost comparison. Reuse two previously selected training fits."""

import gzip
import json

import pandas as pd
from report_size import ARCHIVE, HERE, audit, compare, panels, paper, shared
from size_rules import GRIDS


def choose(grid, decision):
    """Return a primary method and the distinct refits it would need."""
    fold = grid + "_fold"
    aliases = decision["aliases"]
    a, b = (aliases[decision["picks"][k]] for k in (grid, fold))
    sizes = decision["nodes"]
    method = grid if sizes[str(a)] <= sizes[str(b)] else fold
    return "091_" + method, {a, b}


def replay(frame, records):
    keys = shared.KEY
    primary = frame.set_index([*keys, "method"]).sort_index()
    data = []
    for r in records:
        study = r["study"]
        name = r["dataset"].removeprefix(study + "_")
        fits = {f["index"]: f for f in r["refits"]}
        track = paper.track(study, name)
        key = track, name, r["seed"]
        for grid in GRIDS:
            method, ids = choose(grid, r["decision"])
            cost = sum(fits[i]["fit"] + (fits[i]["export"] if len(ids) == 2 else 0) for i in sorted(ids))
            fold = primary.loc[(*key, "091_" + grid + "_fold")]
            full = primary.loc[(*key, "091_" + grid + "_refit")]
            chosen = primary.loc[(*key, method)]
            assert full.nodes <= chosen.nodes <= fold.nodes
            assert chosen["index"] == r["decision"]["picks"][method.removeprefix("091_")]
            data.append(
                dict(
                    track=track,
                    study=study,
                    dataset=name,
                    seed=r["seed"],
                    grid=grid,
                    winner=method,
                    index=chosen["index"],
                    r2=chosen.r2,
                    nodes=chosen.nodes,
                    prediction=chosen.prediction,
                    exact=chosen.exact,
                    refits=len(ids),
                    total=fold.fold_cpu + cost,
                    full_nodes=full.nodes,
                )
            )
    return pd.DataFrame(data).sort_values([*keys, "grid"]).reset_index(drop=True)


def summarize(frame, secondary):
    for (name, group, clustered), (other, decisions, _) in zip(panels(frame), panels(secondary), strict=True):
        assert name == other
        for grid in GRIDS:
            a = group[group.method == "091_" + grid + "_fold"].set_index(shared.KEY)
            b = decisions[decisions.grid == grid].set_index(shared.KEY)
            stats = compare(a, b, clustered=clustered)
            available = (a.nodes - b.full_nodes).sum()
            assert 0 <= stats["removed_nodes"] <= available
            yield dict(
                track=name,
                grid=grid,
                available=available,
                share=stats["removed_nodes"] / available if available else None,
                **stats,
            )


if __name__ == "__main__":
    records = json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    frame = audit(records)
    secondary = replay(frame, records)
    results = pd.DataFrame(summarize(frame, secondary))
    secondary.to_csv(HERE / "two_splits.csv", index=False, float_format="%.12g")
    results.to_csv(HERE / "finalists.csv", index=False, float_format="%.12g")
