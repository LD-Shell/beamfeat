"""Do the arms reproduce the releases? The default arm against 0.8.2, the fix arm against 0.8.3.

Release comparison: the printed equations and held-out scores of results/<study>_0.8.2_*.jsonl,
arm by arm, against the records of ../release_comparison/results: the default arm against
0.8.2's, the fix arm against 0.8.3's. tecator: results/tecator.jsonl against the records of
../tecator_chemometrics: the default arm against results_0.8.2.jsonl (the documented split),
the fix arm against results.jsonl (0.8.3, both protocols; the file has since been
replaced by 0.9.0's fits, so take it from commit 7b42a91). Writes results/reproduction.md.
"""
from __future__ import annotations

import glob
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
RELEASE = HERE.parent / "release_comparison" / "results"
TECATOR = HERE.parent / "tecator_chemometrics"
STUDIES = ("designs", "stress", "feynman", "suite", "highdim", "junk")
ARM_RELEASE = {"default": "0.8.2", "fix": "0.8.3"}
SCORES = {"documented": ("rmse_T", "rmse_E1", "rmse_E2"), "random": ("r2", "rmse")}


def load(folder, study, version, config):
    rows = {}
    for path in sorted(glob.glob(str(folder / f"{study}_{version}_*.jsonl"))):
        for line in open(path):
            record = json.loads(line)
            if record.get("config") == config:
                rows[record["item"]] = record
    return rows


def same(a, b):
    if a is None or b is None:
        return a is b
    if math.isnan(a) and math.isnan(b):
        return True
    return abs(a - b) <= 1e-9 * max(1.0, abs(a))


def release_comparison():
    lines = ["## Release comparison", "",
             "| arm | release | study | items here | items in the release's records | same equation | same score |",
             "| :-- | :-- | :-- | --: | --: | --: | --: |"]
    summary = []
    for arm, version in ARM_RELEASE.items():
        total = equal_total = score_total = 0
        for study in STUDIES:
            mine, theirs = load(HERE / "results", study, "0.8.2", arm), load(RELEASE, study, version, "default")
            common = sorted(set(mine) & set(theirs))
            equal = sum(1 for i in common if mine[i].get("formulas") == theirs[i].get("formulas"))
            scores = sum(1 for i in common if same(mine[i].get("score"), theirs[i].get("score")))
            total, equal_total, score_total = total + len(common), equal_total + equal, score_total + scores
            lines.append(f"| {arm} | {version} | {study} | {len(mine)} | {len(theirs)} | {equal} | {scores} |")
            for i in [i for i in common if mine[i].get("formulas") != theirs[i].get("formulas")][:5]:
                lines.append(f"|  |  | differs: `{i}` |  |  |  |  |")
        summary.append(f"- `{arm}` against {version}: {equal_total} of {total} items give the release's equation, "
                       f"{score_total} its held-out score.")
    return lines + [""] + summary + [""]


def tecator():
    def records(path, suffix=""):
        rows = {}
        for line in open(path):
            r = json.loads(line)
            method = r["method"].replace(suffix, "") if suffix else r["method"]
            if method in ("beamfeat", "beamfeat, derivative"):
                rows[(r["protocol"], method, r.get("seed"), r.get("split"))] = r
        return rows

    mine = [json.loads(line) for line in open(HERE / "results" / "tecator.jsonl")]
    lines = ["## tecator", "", "beamfeat at its defaults on raw and second-derivative spectra. Same score: every "
             "error of the record (T, E1 and E2 on the documented split; R² and RMSE on the random splits).", "",
             "| arm | records | fits compared | same equation | same score |", "| :-- | :-- | --: | --: | --: |"]
    for arm, path, suffix in (("default", TECATOR / "results_0.8.2.jsonl", " 0.8.2"),
                              ("fix", TECATOR / "results.jsonl", "")):
        theirs = records(path, suffix)
        ours = {(r["protocol"], r["method"], r.get("seed"), r.get("split")): r for r in mine if r["arm"] == arm}
        common = sorted(set(theirs) & set(ours), key=str)
        equal = sum(1 for k in common if ours[k]["formulas"] == theirs[k]["formulas"])
        scores = sum(1 for k in common if all(same(ours[k][m], theirs[k][m]) for m in SCORES[k[0]]))
        version = next(iter(theirs.values()))["beamfeat"]
        lines.append(f"| {arm} | `{path.relative_to(HERE.parent)}` (beamfeat {version}) | {len(common)} | {equal} | "
                     f"{scores} |")
    return lines + [""]


lines = ["# The arms against the releases", "",
         "The `default` arm is the guard of 0.7.0 to 0.8.2, the `fix` arm the rule 0.8.3 made the default. Each "
         "arm's fits here, run on beamfeat 0.8.2 with the rule switched by guard.py, against the records of the "
         "release that ships the rule.", ""]
lines += release_comparison() + tecator()
(HERE / "results" / "reproduction.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
