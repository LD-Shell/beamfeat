"""Data for the Build your script page.

The page's wording comes from script_builder.json beside this file; the
parameter names and their defaults are read from the installed beamfeat, so
the page always offers what the documented release accepts.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

import beamfeat
from beamfeat import BeamFeatClassifier, BeamFeatRegressor, BeamFeatTransformer, screen_equation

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


def builder_data() -> dict[str, Any]:
    """Everything the page's script needs: wording, defaults and the version."""
    data = json.loads(WORDING.read_text(encoding="utf-8"))
    data["version"] = beamfeat.__version__
    data["defaults"] = {task: defaults(target) for task, target in TASKS.items()}
    return data


def on_page_context(context, page, config, nav, **kwargs):
    if page.file.src_uri == PAGE:
        from jinja2.utils import htmlsafe_json_dumps

        data = builder_data()
        # Jinja's tojson sorts keys; the page lists options in the file's
        # order and writes parameters in the signature's.
        context["script_builder"] = {"json": htmlsafe_json_dumps(data), "noscript": data["noscript"]}
    return context
