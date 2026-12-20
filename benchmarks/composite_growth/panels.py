"""Design and exact split replay. Prior failures are a separate, selected sample."""

import csv
import gzip
import json
import sys

import samples
from samples import HERE, LAWS, MECHANISMS, REAL, SETTINGS

PREVIOUS = HERE.parent / "single_fit"
sys.path.insert(0, str(PREVIOUS))
from panels_single import real_data as previous_real  # noqa: E402
from panels_single import split as previous_split  # noqa: E402
from settings import params  # noqa: E402, F401

PANELS = ("mechanism", "prior", "wide", "synthetic", "real", "null")
DATA = {}


def tasks(panel):
    if panel in ("wide", "prior"):
        path = PREVIOUS / ("wide_errors.csv" if panel == "wide" else "final_errors.csv")
        with path.open() as f:
            return [(panel, r["dataset"], int(r["seed"]), r["method"]) for r in csv.DictReader(f)]
    names, reps, models = {
        "mechanism": (MECHANISMS, 12, ("fixed",)),
        "synthetic": (LAWS, 12, SETTINGS),
        "real": (REAL, 6, SETTINGS),
        "null": (("noise",), 80, ("balanced",)),
    }[panel]
    return [(panel, key, i, m) for key in names for i in range(reps) for m in models]


def prepare(panel):
    if panel == "real":
        DATA[panel] = samples.load_real()
    if panel == "prior":
        DATA[panel] = previous_real("final")
        archive = json.loads(gzip.decompress((PREVIOUS / "independent.json.gz").read_bytes()))
        DATA["refs"] = {(r["dataset"], r["seed"]): r for r in archive["final"] if r["version"] == "091"}
    if panel == "wide":
        import historical

        historical.sweep.ROOT.mkdir(parents=True, exist_ok=True)
        historical.harness.prepare("wide")
        DATA["wide"] = historical.sweep
        records = json.loads(gzip.decompress((PREVIOUS / "historical.json.gz").read_bytes()))
        DATA["old"] = {(r["dataset"], r["seed"], r["method"]): r for r in records if r["study"] == "wide"}


def inputs(task):
    panel, name, rep, setting = task
    reference = None
    state = 41381 + rep
    if panel == "mechanism":
        train, views, condition = samples.mechanism(name, rep)
    elif panel == "synthetic":
        train, views, condition = samples.generate(name, rep)
    elif panel == "real":
        train, views, condition = samples.real_split(DATA[panel], name, rep)
    elif panel == "null":
        train, views, condition = samples.null(rep)
    elif panel == "prior":
        X, y, Xt, yt, _, info = previous_split("final", name, rep, DATA[panel])
        state = info["state"]
        reference = DATA["refs"][name, rep]["models"][setting]
        train, views, condition = (X, y), {"previous": (Xt, yt)}, info["condition"]
    else:
        key = "wide_" + name
        ref = DATA["old"][key, rep, setting]
        X, y, _ = DATA["wide"].DATA[key]
        tr, te = DATA["wide"].PARTS[key, rep][-1]
        train, views = (X[tr], y[tr]), {"previous": (X[te], y[te])}
        state, condition, reference = ref["state"], "wide", ref
    return train, views, state, condition, reference
