"""Time and peak memory of the default, input_test=True and input_test="equation" on the
release comparison's 8 perf items, 3 repetitions, each fit in a fresh process with one BLAS
thread, the order of the settings rotated between repetitions.

    python perf.py
"""
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ITEMS = ["designs/planted_snr3_n1000_k20:0", "stress/triple_unif_p100:0", "feynman/coulomb:0", "suite/diabetes:0",
         "suite/california_housing:0", "highdim/tecator:0", "highdim/superconduct:0", "highdim/riboflavin:0"]
CONFIGS = {"default": {}, "input_test": {"input_test": True}, "equation": {"input_test": "equation"}}

if len(sys.argv) == 4 and sys.argv[1] == "--child":
    sys.path.insert(0, str(HERE.parent / "release_comparison"))
    import harness
    harness.CONFIGS["cmp"] = CONFIGS
    harness.perf("cmp", sys.argv[2], sys.argv[3], limit_mb=8000)
    sys.exit()

out = HERE / "results" / "perf.jsonl"
done = {(r["item"], r["config"], r["rep"]) for r in map(json.loads, out.open())} if out.exists() else set()
env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
names = list(CONFIGS)
with out.open("a") as fh:
    for rep in range(3):
        for item in ITEMS:
            for config in names[rep:] + names[:rep]:
                if (item, config, rep) in done:
                    continue
                r = subprocess.run([sys.executable, __file__, "--child", item, config],
                                   capture_output=True, text=True, env=env)
                lines = [text for text in r.stdout.splitlines() if text.startswith("{")]
                rec = json.loads(lines[-1]) if lines else {"item": item, "config": config, "error": r.stderr[-500:]}
                rec["rep"] = rep
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
