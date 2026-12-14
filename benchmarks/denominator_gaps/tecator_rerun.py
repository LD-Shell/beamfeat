"""tecator as ../denominator_guard/tecator.py runs it, with the installed beamfeat's own rule.

That script switches 0.8.2's rule through guard.py; here one arm, "installed", stands in for it,
so the same fits run under whichever rule the installed beamfeat has. Writes
results/tecator_<label>.jsonl in this folder, never the other study's records.

    <venv>/bin/python -I tecator_rerun.py <label>
"""
import contextlib
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
stub = types.ModuleType("guard")
stub.ARMS = ("installed",)
stub.arm = lambda name: contextlib.nullcontext()
sys.modules["guard"] = stub
sys.path.insert(0, str(HERE.parent / "denominator_guard"))
import tecator  # noqa: E402

label = sys.argv[1]
out = HERE / "tecator_out" / label
(out / "results").mkdir(parents=True, exist_ok=True)
tecator.HERE = out
tecator.main()
(out / "results" / "tecator.jsonl").replace(HERE / "results" / f"tecator_{label}.jsonl")
for path in (out / "results", out, out.parent):
    path.rmdir()
