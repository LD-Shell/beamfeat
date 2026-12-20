"""Fixed options for both paired studies."""

OPTIONS = {
    "base": {},
    "path": {"equation_selection": "path"},
    "backward": {"equation_selection": "backward"},
    "light": {"node_penalty": 0.0001},
    "node": {"node_penalty": 0.0005},
    "beam": {"beam_penalty": 0.002},
    "joint": {"beam_penalty": 0.002, "node_penalty": 0.0001, "equation_selection": "backward"},
}
