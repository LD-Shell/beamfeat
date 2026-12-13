"""Data for the Build your script page.

The page's wording comes from script_builder.json beside this file. The
parameter names, their defaults, the names the operator, scorer and selector
options accept, and the version are read from the installed beamfeat, so the
page offers what the documented release accepts without an edit here.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

import beamfeat
from beamfeat import BeamFeatClassifier, BeamFeatRegressor, BeamFeatTransformer, screen_equation
from beamfeat.expression import OPERATORS, parametric_operators
from beamfeat.scoring import _SCORERS
from beamfeat.selection import _SELECTORS

PAGE = "build-your-script.md"
WORDING = Path(__file__).with_name("script_builder.json")
TASKS = {
    "regression": BeamFeatRegressor,
    "classification": BeamFeatClassifier,
    "features": BeamFeatTransformer,
    "screen": screen_equation,
}


def _plain(value: Any) -> Any:
    """A default as JSON holds it: tuples become lists."""
    return list(value) if isinstance(value, tuple) else value


def defaults(target: Any) -> dict[str, Any]:
    """The keyword parameters of a class or function, with their defaults, in order."""
    return {
        name: _plain(parameter.default)
        for name, parameter in inspect.signature(target).parameters.items()
        if parameter.default is not inspect.Parameter.empty
    }


def names_accepted() -> dict[str, list[str]]:
    """The names each option that takes names accepts, from beamfeat's registries."""
    plain = [name for name, spec in OPERATORS.items() if not spec.parametric]
    return {
        "unary_ops": [name for name in plain if OPERATORS[name].arity == 1],
        "binary_ops": [name for name in plain if OPERATORS[name].arity == 2],
        "fitted_ops": [name for name in OPERATORS if name in parametric_operators()],
        "scorer": list(_SCORERS),
        "selector": list(_SELECTORS),
    }


def _default_first(names: list[str], default: Any) -> list[str]:
    """The names in the default's order, then the others in the registry's."""
    first = [name for name in (default if isinstance(default, list) else [default]) if name in names]
    return first + [name for name in names if name not in first]


def builder_data() -> dict[str, Any]:
    """Everything the page's script needs: wording, defaults, choices and the version."""
    data = json.loads(WORDING.read_text(encoding="utf-8"))
    data["version"] = beamfeat.__version__
    data["defaults"] = {task: defaults(target) for task, target in TASKS.items()}
    for name, names in names_accepted().items():
        default = data["defaults"]["regression"][name]
        data["parameters"][name]["control"]["choices"] = _default_first(names, default)
    return data


def on_page_context(context, page, config, nav, **kwargs):
    if page.file.src_uri == PAGE:
        from jinja2.utils import htmlsafe_json_dumps

        data = builder_data()
        # Jinja's tojson sorts keys; the page lists options in the file's
        # order and writes parameters in the signature's.
        context["script_builder"] = {"json": htmlsafe_json_dumps(data), "noscript": data["noscript"]}
    return context
