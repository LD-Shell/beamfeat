"""Assemble the fixed and independent runs using the original identities."""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path

from nominate import nominate
from panels_single import cases
from settings import HERE, OLD_IDS, SETTINGS

from inputs import STUDIES, folds  # isort: skip

PREVIOUS = HERE.parent / "refit_size"
VERSIONS = ("090", "091")


def read_gz(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def save_gz(path, rows):
    raw = json.dumps(rows, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    path.write_bytes(gzip.compress(raw, mtime=0))


def prior_meta():
    for study in STUDIES:
        for part, _ in folds(study)[1]:
            yield study, part


def collect_history(root):
    directory = root / "091" / "single_fit"
    rows = []
    for study, part in prior_meta():
        key, rep = part["dataset"], part["seed"]
        for method in SETTINGS:
            r = json.loads((directory / study / f"{key}_{rep}_{method}.json").read_bytes())
            assert (r["study"], r["dataset"], r["seed"], r["method"]) == (study, key, rep, method)
            assert r["state"] == part.get("state", rep)
            rows.append(r)
    assert len(rows) == 395 * len(SETTINGS)
    return rows


def verify_history(rows):
    data = {(r["study"], r["dataset"], r["seed"], r["method"]): r for r in rows}
    assert len(data) == len(rows) == 395 * len(SETTINGS)
    fits = scored = 0
    for record in read_gz(PREVIOUS / "results.json.gz"):
        base = (record["study"], record["dataset"], record["seed"])
        for old in record["refits"]:
            i = old["index"]
            if i not in OLD_IDS:
                continue
            current = data[(*base, OLD_IDS[i])]
            assert all(old[k] == current[k] for k in ("formula", "nodes", "terms")), (base, i)
            fits += 1
            if str(i) in record["results"]:
                result = record["results"][str(i)]
                assert all(
                    result.get(k) == current.get(k)
                    for k in ("prediction", "undefined", "r2", "exact", "selected", "scope", "controlled")
                ), (base, i)
                scored += 1
    return fits, scored


def collect_stage(root, version, stage):
    folder = root / version / "fresh" / stage
    for name, rep in cases(stage):
        prefix = folder / f"{name}_{rep}"
        r = json.loads(prefix.with_suffix(".json").read_bytes())
        assert (r["stage"], r["dataset"], r["seed"], r["version"]) == (stage, name, rep, version)
        locked = json.loads(prefix.with_suffix(".choices.json").read_bytes())
        decision = r["decision"]
        assert all(locked[k] == decision[k] for k in ("labels", "nodes", "aliases"))
        assert locked["indices"] == {k: p["index"] for k, p in decision.get("picks", {}).items()}
        yield r


def collect_fresh(root):
    training = {k: list(collect_stage(root, "091", k)) for k in ("development", "validation")}
    nomination = nominate(training["development"], training["validation"])
    assert nomination == json.loads((root / "nominations.json").read_bytes())
    final = [r for version in VERSIONS for r in collect_stage(root, version, "final")]
    controls = list(collect_stage(root, "091", "controls"))
    return dict(**training, nomination=nomination, final=final, controls=controls)


def root_dir():
    return Path(os.environ["RUNS"])
