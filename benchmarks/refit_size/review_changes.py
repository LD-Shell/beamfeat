"""Trace prediction changes to training fits after completing the comparison."""

import gzip
import json

import pandas as pd
from inputs import STUDIES, folds
from report_size import ARCHIVE, HERE, audit, paper, shared
from size_rules import GRIDS


def changes(frame):
    indexed = frame.set_index([*shared.KEY, "method"]).sort_index()
    for study in STUDIES:
        for part, cv in folds(study)[1]:
            name = part["dataset"].removeprefix(study + "_")
            track = paper.track(study, name)
            key = track, name, part["seed"]
            table = indexed.loc[key]
            lookup = {(r["fold"], r["index"]): r for r in cv}
            for grid, ids in GRIDS.items():
                score, fold, refit = (table.loc["091_" + grid + suffix] for suffix in ("", "_fold", "_refit"))
                if fold.prediction == refit.prediction:
                    continue
                valid = [[lookup[f, split["alias"][i]] for i in ids] for f, split in enumerate(part["folds"])]
                terms = [row[ids.index(refit["index"])]["terms"] for row in valid]
                yield dict(
                    track=track,
                    dataset=name,
                    seed=part["seed"],
                    grid=grid,
                    n=part["n"],
                    test_n=part["test_n"],
                    score_index=score["index"],
                    fold_index=fold["index"],
                    refit_index=refit["index"],
                    same_validation=all(len({r["prediction"] for r in row}) == 1 for row in valid),
                    all_constant=all(r["terms"] == 0 for row in valid for r in row),
                    fold_cv_r2=fold.cv_r2,
                    refit_cv_r2=refit.cv_r2,
                    refit_cv_min_terms=min(terms),
                    refit_cv_max_terms=max(terms),
                    fold_nodes=fold.nodes,
                    refit_nodes=refit.nodes,
                    fold_terms=fold.terms,
                    refit_terms=refit.terms,
                    fold_r2=fold.r2,
                    refit_r2=refit.r2,
                    delta=refit.r2 - fold.r2,
                    two_delta=(score.r2 if score.nodes <= fold.nodes else fold.r2) - fold.r2,
                )


if __name__ == "__main__":
    frame = audit(json.loads(gzip.decompress(ARCHIVE.read_bytes())))
    result = pd.DataFrame(changes(frame)).sort_values(["delta", "grid"])
    result.to_csv(HERE / "review.csv", index=False, float_format="%.12g")
