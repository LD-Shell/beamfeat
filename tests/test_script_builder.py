"""The docs' Build your script page: its options are beamfeat's, and its scripts run.

The page's wording is ``docs/hooks/script_builder.json`` and its script writer
``docs/javascripts/script-builder.js``; these tests skip where the docs are
not in the tree, as in the sdist, and the writer's tests skip without Node.
The written scripts compile in every run. With
``BEAMFEAT_SCRIPT_BUILDER_RUN=1`` a set of them covering every pair of
answers is also run on synthetic data, as CI's ``scripts`` job does on every
push and the weekly upcoming-dependencies run does on pre-releases.
"""

from __future__ import annotations

import importlib.util
import json
import os
import random
import re
import shutil
import subprocess
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from beamfeat import BeamFeatClassifier, BeamFeatRegressor, screen_equation
from beamfeat.expression import OPERATORS, parametric_operators
from beamfeat.scoring import _SCORERS
from beamfeat.selection import _SELECTORS

ROOT = Path(__file__).resolve().parents[1]
HOOK = ROOT / "docs" / "hooks" / "script_builder.py"
WRITER = ROOT / "docs" / "javascripts" / "script-builder.js"
NODE = shutil.which("node")

pytestmark = pytest.mark.skipif(not HOOK.exists() or not WRITER.exists(), reason="the docs are not in this tree")
needs_node = pytest.mark.skipif(NODE is None, reason="needs Node")

TASKS = ("regression", "classification", "features", "screen")
CALLS = {
    "regression": "BeamFeatRegressor",
    "classification": "BeamFeatClassifier",
    "features": "BeamFeatTransformer",
    "screen": "screen_equation",
}
# Values other than the default for each option of the Advanced level.
ALTERNATIVES = {
    "max_depth": [1],
    "beam_width": [10],
    "unary_ops": [["log", "sqrt", "sin", "cos"], ["log", "sqrt", "reciprocal", "square", "abs", "cube", "exp", "sign"]],
    "binary_ops": [["mul", "div"]],
    "fitted_ops": [[], ["exp_scaled", "pow", "inv_shift", "log_shift", "sign_shift"]],
    "max_inputs": [2],
    "include_originals": [False],
    "redundancy_threshold": [0.9],
    "max_features": [20],
    "magnitude_slots": [0, 5],
    "residual_slots": [5],
    "max_search_rows": [100],
    "scorer": ["spearman", "mutual_information", "gradient_boosting"],
    "target_fdr": [0.2],
    "selector": ["knockoff"],
    "selection_correction": ["bh"],
    "selection_holdout": [0.4],
    "on_no_discoveries": ["fallback", "raise"],
    "preset": ["compact", "minimal"],
    "parsimony": [None],
    "parsimony_tol": [0.01],
    "parsimony_alpha": [0.1],
    "alpha": [1.0],
    "C": [0.5],
    "n_jobs": [2],
    "random_state": [1],
    "verbose": [1, 2],
    "q": [0.2],
    "correction": ["bh"],
}


@pytest.fixture(scope="module")
def data():
    return _data()


@lru_cache(maxsize=1)
def _data():
    spec = importlib.util.spec_from_file_location("script_builder_hook", HOOK)
    hook = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hook)
    return hook.builder_data()


def _write(states):
    """The writer's result for each state: the state as normalised, the options set, the script."""
    program = """
const writer = require(process.argv[1]);
let input = "";
process.stdin.on("data", (chunk) => { input += chunk; });
process.stdin.on("end", () => {
  const { data, states } = JSON.parse(input);
  process.stdout.write(JSON.stringify(states.map((state) => {
    const result = writer.generate(state, data);
    return {
      state: result.state,
      script: result.script,
      install: result.install,
      shape: result.shape,
      settings: writer.settings(result.state, data),
      has: writer.hasOptions(result.state),
      outputs: writer.OUTPUTS[result.state.task],
      reread: writer.generate(writer.readQuery("?" + writer.writeQuery(result.state, data), data), data),
    };
  })));
});
"""
    # Node writes UTF-8 on every platform; text=True would decode it in the
    # locale's code page, which is cp1252 on Windows.
    done = subprocess.run(
        [NODE, "-e", program, str(WRITER)],
        input=json.dumps({"data": _data(), "states": states}),
        capture_output=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(done.stdout)


def _constructor(script, name):
    """The arguments of the first call to ``name`` in a script, on one line."""
    start = script.index(name + "(") + len(name) + 1
    depth, end = 1, start
    while depth:
        depth += {"(": 1, ")": -1}.get(script[end], 0)
        end += 1
    return " ".join(script[start : end - 1].split())


def _entry(name, default):
    """A wording entry to start from for a parameter the page does not know yet."""
    if isinstance(default, bool):
        control = {"type": "bool"}
    elif isinstance(default, int):
        control = {"type": "int", "min": 0, "max": max(10, 2 * default)}
    elif isinstance(default, float):
        control = {"type": "float", "min": 0, "max": max(1.0, 2 * default), "step": 0.01}
    elif isinstance(default, list):
        control = {"type": "set", "choices": default}
    elif isinstance(default, str):
        control = {"type": "choice", "choices": [default]}
    else:
        control = {"type": "int", "min": 0, "max": 10, "optional": True}
    entry = {"group": "search", "label": "...", "help": "...", "link": "settings/", "control": control}
    return f'"{name}": {json.dumps(entry)},'


def test_every_parameter_is_offered_set_by_a_question_or_left_out(data):
    offered = set(data["parameters"])
    by_question = set(data["set_by_questions"])
    left_out = set(data["left_out"])
    assert not (offered & by_question or offered & left_out or by_question & left_out)
    every = set()
    for task, defaults in data["defaults"].items():
        missing = sorted(set(defaults) - offered - by_question - left_out)
        assert not missing, (
            f"{CALLS[task]} takes {missing}, which docs/hooks/script_builder.json "
            'neither offers nor leaves out. Add each to its "parameters" (and a '
            "non-default value to ALTERNATIVES in this file), or to its "
            '"left_out" with the reason. An entry to start from:\n'
            + "\n".join(_entry(name, defaults[name]) for name in missing)
        )
        every |= set(defaults)
    stale = sorted((offered | by_question | left_out) - every)
    assert not stale, (
        f"docs/hooks/script_builder.json names {stale}, which beamfeat no longer takes: remove them"
    )
    assert set(ALTERNATIVES) == offered, (
        f"ALTERNATIVES in this file lacks {sorted(offered - set(ALTERNATIVES))} "
        f"and has {sorted(set(ALTERNATIVES) - offered)} too many"
    )


def test_the_choices_are_beamfeats(data):
    control = {name: spec["control"] for name, spec in data["parameters"].items()}
    assert set(control["scorer"]["choices"]) == set(_SCORERS)
    assert set(control["selector"]["choices"]) == set(_SELECTORS)
    plain = {name for name, spec in OPERATORS.items() if not spec.parametric}
    assert set(control["unary_ops"]["choices"]) == {name for name in plain if OPERATORS[name].arity == 1}
    assert set(control["binary_ops"]["choices"]) == {name for name in plain if OPERATORS[name].arity == 2}
    assert set(control["fitted_ops"]["choices"]) == set(parametric_operators())
    # The page lists the default first, so a new name lands after it.
    for name in ("unary_ops", "binary_ops", "fitted_ops", "scorer", "selector"):
        default = data["defaults"]["regression"][name]
        first = default if isinstance(default, list) else [default]
        assert control[name]["choices"][: len(first)] == first, name
    for name in ("on_no_discoveries", "selection_correction", "parsimony"):
        for value in control[name]["choices"]:
            BeamFeatRegressor(**{name: value})._validate_params()
            with pytest.raises(ValueError):
                BeamFeatRegressor(**{name: "something else"})._validate_params()
    rng = np.random.default_rng(0)
    X = rng.uniform(1, 2, (40, 2))
    for value in control["correction"]["choices"]:
        screen_equation("x0", X, X[:, 0], correction=value)


# A fit this small draws notes from the selectors, such as knockoff+ needing
# ten candidates; those are UserWarnings. The suite turns a FutureWarning, and
# a DeprecationWarning from beamfeat, into an error (pyproject.toml), so a name
# beamfeat deprecates still fails here.
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_every_name_offered_fits_with_no_deprecation_warning(data):
    rng = np.random.default_rng(0)
    X = rng.uniform(1, 2, (80, 3))
    y = X[:, 0] * X[:, 1] / X[:, 2] + rng.normal(0, 0.01, 80)
    for name in ("unary_ops", "binary_ops", "fitted_ops", "scorer", "selector", "preset"):
        control = data["parameters"][name]["control"]
        for value in control["choices"]:
            setting = (value,) if control["type"] == "set" else value
            BeamFeatRegressor(**{name: setting}, max_depth=1, beam_width=5, random_state=0).fit(X, y)


@needs_node
def test_regression_preset_and_explicit_settings():
    states = [
        {"task": task, "level": "advanced", "params": {"preset": "compact", "beam_width": 100}}
        for task in ("regression", "classification", "features")
    ]
    reg, classifier, transformer = _write(states)
    assert ["preset", "compact"] in reg["settings"]
    assert ["beam_width", 100] in reg["settings"]
    for other in (classifier, transformer):
        assert "preset" not in dict(other["settings"])
    minimal, = _write([
        {"task": "regression", "level": "advanced", "params": {"preset": "minimal", "parsimony": None}}
    ])
    assert dict(minimal["settings"]) == {"preset": "minimal"}


def test_options_hidden_for_a_class_are_ones_a_classifier_refuses(data):
    rng = np.random.default_rng(0)
    X = rng.uniform(1, 2, (120, 3))
    labels = (X[:, 0] * X[:, 1] > 2.2).astype(int)
    hidden = [name for name, spec in data["parameters"].items() if spec.get("number_only")]
    assert hidden == ["magnitude_slots", "residual_slots"]
    for name in hidden:
        with pytest.raises(ValueError, match="regression only"):
            BeamFeatClassifier(**{name: 1}, max_depth=1, beam_width=5).fit(X, labels)
    assert data["parameters"]["selector"]["control"]["number_only"] == ["knockoff"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        BeamFeatClassifier(selector="knockoff", max_depth=1, beam_width=10).fit(X, labels)
    assert any("the classification path is heuristic" in str(warning.message) for warning in caught)


@needs_node
def test_a_script_with_no_option_chosen_sets_none(data):
    results = _write([{"task": task} for task in TASKS] + [{"task": task, "level": "advanced"} for task in TASKS])
    for result in results:
        assert result["settings"] == []
        script = result["script"]
        arguments = "reported, X_held, y_held" if result["state"]["task"] == "screen" else ""
        assert CALLS[result["state"]["task"]] + "(" + arguments + ")" in script
        assert f"# Written for beamfeat {data['version']}." in script


@needs_node
def test_the_whole_equation_tested_is_offered_for_regression_only():
    results = _write([{"task": task, "priority": "equation"} for task in TASKS])
    # It needs the forward step, so the advanced level's parsimony=None is not offered with it.
    (whole,) = _write([{"task": "regression", "priority": "equation", "level": "advanced", "params": {"parsimony": None}}])
    assert "parsimony" not in whole["state"]["params"] and "parsimony=None" not in whole["script"]
    for result in results:
        task = result["state"]["task"]
        if task == "regression":
            assert result["state"]["priority"] == "equation"
            assert ["input_test", "equation"] in result["settings"]
            assert 'input_test="equation"' in result["script"]
        else:
            assert result["state"]["priority"] != "equation"
            assert 'input_test="equation"' not in result["script"]


@needs_node
def test_each_option_chosen_is_written_and_only_at_the_advanced_level(data):
    states = []
    for task in TASKS:
        own = data["defaults"][task]
        for name, values in ALTERNATIVES.items():
            if name not in own or (task == "classification" and data["parameters"][name].get("number_only")):
                continue
            if name == "selector" and task == "classification":
                continue
            for value in values:
                state = {"task": task, "params": {name: value}, "level": "advanced"}
                if name == "parsimony_alpha":
                    state["priority"] = "short"
                if name == "max_search_rows":
                    state["has"] = ["tall"]
                states.append(state)
    advanced = _write(states)
    beginner = _write([dict(state, level="beginner") for state in states])
    for state, high, low in zip(states, advanced, beginner):
        (name, value), = state["params"].items()
        called = CALLS[state["task"]]
        arguments = _constructor(high["script"], called)
        assert f"{name}=" in arguments, (state, arguments)
        assert [entry[0] for entry in high["settings"]].count(name) == 1
        if name not in ("parsimony_alpha", "max_search_rows"):
            assert f"{name}=" not in _constructor(low["script"], called), state


def _changes(before, after):
    """The page's marks for a script whose lines went from ``before`` to ``after``."""
    program = """
const writer = require(process.argv[1]);
const [before, after] = JSON.parse(process.argv[2]);
process.stdout.write(JSON.stringify(writer.changes(before, after)));
"""
    done = subprocess.run(
        [NODE, "-e", program, str(WRITER), json.dumps([before, after])],
        capture_output=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(done.stdout)


@needs_node
def test_a_change_marks_the_lines_written_and_where_lines_went():
    assert _changes(["a", "b", "c"], ["a", "b", "c"]) == {"added": [], "removed": []}
    assert _changes(["a", "c"], ["a", "b", "c"]) == {"added": [1], "removed": []}
    assert _changes(["a", "b", "c"], ["a", "x", "c"]) == {"added": [1], "removed": []}
    assert _changes(["a", "b", "c"], ["a", "c"]) == {"added": [], "removed": [1]}
    assert _changes(["a", "b", "c"], ["a", "b"]) == {"added": [], "removed": [2]}
    # Blank lines are never marked, and taking one out marks nothing.
    assert _changes(["a", "c"], ["a", "", "b", "", "c"]) == {"added": [2], "removed": []}
    assert _changes(["a", "", "b"], ["a", "b"]) == {"added": [], "removed": []}
    # Saving the model writes its import and the line that saves it, nothing else.
    plain, saved = _write([{"task": "regression"}, {"task": "regression", "outputs": ["heldout", "save"]}])
    before, after = plain["script"].splitlines(), saved["script"].splitlines()
    marks = _changes(before, after)
    dump = next(line for line in after if line.startswith("joblib.dump("))
    assert [after[index] for index in marks["added"]] == ["import joblib", dump]
    assert marks["removed"] == []
    assert _changes(after, before) == {"added": [], "removed": [after.index("import joblib"), len(before)]}


@needs_node
def test_rows_in_time_order_hold_out_the_latest_and_claim_no_guarantee():
    states = [
        {"task": "regression", "has": ["ordered", "missing"], "outputs": ["heldout", "stability"]},
        {"task": "classification", "data": "excel", "file": "data.xlsx", "has": ["ordered"], "time": ""},
        {"task": "screen", "data": "dataframe", "has": ["ordered"]},
        {"task": "features", "data": "numpy", "has": ["ordered"], "target_kind": "class"},
        {"task": "classification"},
    ]
    sorted_by_time, untimed, screened, arrays, plain = (result["script"] for result in _write(states))
    for script in (sorted_by_time, untimed, screened, arrays):
        assert "shuffle=False" in script and "random_state=0" not in script and "stratify" not in script
        assert 'print("No FDR guarantee: the rows are in time order")' in script
        assert "fdr_controlled_" not in script
    assert 'pd.read_csv("data.csv", parse_dates=["date"])' in sorted_by_time
    assert 'data = data.sort_values("date")' in sorted_by_time
    assert 'X = data.drop(columns=["y", "date"])' in sorted_by_time
    assert "# It holds out random rows" in sorted_by_time
    assert '"date"' not in untimed and 'X = data.drop(columns="y")' in untimed
    assert "test_size=0.5, shuffle=False" in screened and 'data.sort_values("date")' in screened
    assert '"date"' not in arrays
    # Rows in no particular order keep a random, stratified split and the guarantee's check.
    assert "stratify=y" in plain and "random_state=0" in plain and "fdr_controlled_" in plain
    assert "time order" not in plain


@needs_node
def test_a_link_to_the_page_opens_the_same_script():
    states = _random_states(300, seed=1)
    for state, result in zip(states, _write(states)):
        again = result["reread"]
        assert again["script"] == result["script"], state
        for answer in ("task", "level", "data", "priority", "has", "outputs", "time"):
            assert again["state"][answer] == result["state"][answer], (answer, state)


@needs_node
def test_the_data_preview_shows_the_time_column_first():
    timed, untimed = _write(
        [
            {"task": "regression", "has": ["ordered", "missing"]},
            {"task": "regression", "has": ["ordered"], "time": ""},
        ]
    )
    assert timed["shape"]["head"][0] == "date"
    assert timed["shape"]["rows"][1][1] == ""  # the missing value sits in an input, not in the time
    notes = timed["shape"]["notes"]
    assert any(note.startswith("date holds when each row was recorded") for note in notes)
    assert "date" not in untimed["shape"]["head"]
    assert "Rows run from oldest to newest." in untimed["shape"]["notes"]


def _random_states(count, seed=0):
    """Answers drawn at random, including ones a task does not offer."""
    generator = random.Random(seed)
    has = ["missing", "categorical", "angles", "units", "tall", "ordered"]
    outputs = ["heldout", "sizes", "latex", "sympy", "table", "stability", "save"]
    priorities = ["prediction", "short", "tested", "equation", "both", "terms", "columns"]
    states = []
    for _ in range(count):
        params = {}
        for name, values in ALTERNATIVES.items():
            if generator.random() < 0.3:
                params[name] = generator.choice(values)
        states.append(
            {
                "task": generator.choice(TASKS),
                "level": generator.choice(["beginner", "advanced"]),
                "target_kind": generator.choice(["number", "class"]),
                "data": generator.choice(["csv", "excel", "dataframe", "numpy"]),
                "priority": generator.choice(priorities),
                "has": [option for option in has if generator.random() < 0.4],
                "outputs": [output for output in outputs if generator.random() < 0.4],
                "params": params,
                "time": generator.choice(["date", "recorded_at", ""]),
            }
        )
    return states


@lru_cache(maxsize=1)
def _sample():
    return _write(_random_states(1500))


@needs_node
def test_every_script_compiles_and_names_what_it_installs():
    for result in _sample():
        script = result["script"]
        compile(script, "beamfeat_script.py", "exec")
        assert max(len(line) for line in script.splitlines()) <= 79
        pip = result["install"]["pip"]
        assert ("pandas" in pip) == ("pd." in script or result["state"]["data"] == "dataframe")
        assert ("units" in pip) == ("units=" in script)
        assert ("display" in pip) == bool(re.search(r"\.(latex|latex_formulas|to_sympy)\(|screen_equation\(", script))
        assert ("openpyxl" in pip) == ("read_excel" in script)


@needs_node
def test_every_script_is_laid_out_as_black_lays_it_out():
    # The writer follows Black at PEP 8's 79 columns; skipped without Black.
    black = pytest.importorskip("black")
    mode = black.Mode(line_length=79)
    for script in sorted({result["script"] for result in _sample()}):
        assert black.format_str(script, mode=mode) == script


def _answers(result):
    state = result["state"]
    answers = {("task", state["task"]), ("level", state["level"]), ("data", state["data"]), ("priority", state["priority"])}
    if state["task"] == "features":
        answers.add(("target", state["target_kind"]))
    answers |= {("has " + option, option in state["has"]) for option in result["has"]}
    answers |= {("output " + output, output in state["outputs"]) for output in result["outputs"]}
    answers |= {("set " + name, json.dumps(value, sort_keys=True)) for name, value in result["settings"]}
    if "ordered" in state["has"] and state["data"] != "numpy":
        answers.add(("time column", bool(state["time"].strip())))
    return answers


def _covering(results):
    """A few states that together show every pair of answers any state shows."""
    pairs = [set(combinations(sorted(_answers(result)), 2)) for result in results]
    left = set().union(*pairs)
    chosen = []
    while left:
        best = max(range(len(results)), key=lambda index: len(pairs[index] & left))
        chosen.append(results[best])
        left -= pairs[best]
    return chosen


def _frame(state, rows=400, seed=0):
    """Synthetic data the example names fit: mass, volume, speed and an angle in radians."""
    import pandas as pd

    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "mass": rng.uniform(1, 5, rows),
            "volume": rng.uniform(1, 5, rows),
            "speed": rng.uniform(1, 5, rows),
            "angle": rng.uniform(0, 3, rows),
        }
    )
    signal = frame["mass"] / frame["volume"] + 0.3 * frame["speed"] + 0.5 * np.sin(frame["angle"])
    if "categorical" in state["has"]:
        frame["material"] = rng.choice(["steel", "glass"], rows)
        signal = signal + 0.8 * (frame["material"] == "steel")
    y = signal + rng.normal(0, 0.05 * signal.std(), rows)
    if state["task"] == "classification" or (state["task"] == "features" and state["target_kind"] == "class"):
        y = pd.Series(np.where(signal > signal.median(), "yes", "no"))
    frame["y"] = y
    if "missing" in state["has"]:
        for column in ("mass", "speed"):
            frame.loc[rng.choice(rows, rows // 20, replace=False), column] = np.nan
        if state["data"] != "numpy":
            frame.loc[rng.choice(rows, rows // 50, replace=False), "y"] = np.nan
    time = state["time"].strip() if "ordered" in state["has"] and state["data"] != "numpy" else ""
    if time:
        # One row a day, saved out of order, as an export may be: the script sorts them.
        frame.insert(0, time, pd.date_range("2026-01-05", periods=rows, freq="D"))
        frame = frame.sample(frac=1, random_state=seed)
    return frame


def _run(result, folder):
    """Run one script on its synthetic data; return what it printed, or raise."""
    state = result["state"]
    folder.mkdir()
    frame = _frame(state)
    script = result["script"]
    if state["data"] == "csv":
        frame.to_csv(folder / "data.csv", index=False)
    elif state["data"] == "excel":
        frame.to_excel(folder / "data.xlsx", index=False)
    elif state["data"] == "dataframe":
        frame.to_pickle(folder / "data.pkl")
        script = re.sub(r"^data = \.\.\..*$", 'data = pd.read_pickle("data.pkl")', script, flags=re.M)
    else:
        np.save(folder / "X.npy", frame[["mass", "volume", "speed", "angle"]].to_numpy())
        np.save(folder / "y.npy", frame["y"].to_numpy(dtype=float if frame["y"].dtype.kind == "f" else str))
        script = re.sub(r"^X = \.\.\..*$", 'X = np.load("X.npy")', script, flags=re.M)
        script = re.sub(r"^y = \.\.\..*$", 'y = np.load("y.npy")', script, flags=re.M)
    # Three splits, not thirty, keep the run short; the code path is the same.
    script = re.sub(r"stability_report\((.*)\)$", r"stability_report(\1, n_splits=3)", script, flags=re.M)
    (folder / "script.py").write_text("import numpy as np\nimport pandas as pd\n" + script, encoding="utf-8")
    # The script prints UTF-8 and is read as UTF-8, whatever the platform's code page.
    environment = dict(
        os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONIOENCODING="utf-8"
    )
    done = subprocess.run(
        [sys.executable, "script.py"],
        cwd=folder,
        capture_output=True,
        encoding="utf-8",
        timeout=1800,
        env=environment,
    )
    if done.returncode:
        # on_no_discoveries="raise" raises when the screen rejects no null, as asked.
        if ["on_no_discoveries", "raise"] in result["settings"] and "NoDiscoveriesError" in done.stderr:
            return None
        raise AssertionError(f"{json.dumps(state)}\n{done.stderr[-3000:]}")
    return done.stdout


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("BEAMFEAT_SCRIPT_BUILDER_RUN") != "1", reason="set BEAMFEAT_SCRIPT_BUILDER_RUN=1")
def test_a_covering_set_of_scripts_runs(tmp_path):
    # Asked for by name, so a missing tool fails the run instead of skipping it.
    assert NODE is not None, "the script writer needs Node"
    for module in ("pandas", "openpyxl", "sympy", "pint"):
        importlib.import_module(module)
    chosen = _covering(_sample())
    workers = int(os.environ.get("BEAMFEAT_SCRIPT_BUILDER_WORKERS", "3"))
    with ThreadPoolExecutor(workers) as pool:
        printed = list(pool.map(lambda pair: _run(pair[1], tmp_path / f"script{pair[0]}"), enumerate(chosen)))
    for result, output in zip(chosen, printed):
        if output is None:
            continue
        if result["state"]["task"] == "screen":
            assert output.startswith("screen_equation:"), output
        else:
            assert "FDR guarantee" in output, output
