"""``parsimony_holdout/calibration.py`` with the defaults of its archived run.

That run (commit b264d46, 0.6.0.dev0) came before fitted constants and magnitude slots were
defaults, so both are off here. The two settings that run the conditional re-test after the forward
step without ``parsimony_alpha`` raise from 0.8 and are left out. The arguments are calibration.py's:

    python benchmarks/rerun_0.8.3/calibration_archived.py --out <dir> [--cells <cell>]
    python benchmarks/rerun_0.8.3/calibration_archived.py --out <dir> --tabulate
"""

import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH / "search_stress"))
sys.path.insert(0, str(BENCH / "parsimony_holdout"))
import with_options  # noqa: E402

with_options.set_defaults({"fitted_ops": (), "magnitude_slots": 0})
import calibration  # noqa: E402

for name in ("conditional_0.3", "conditional_0.5"):
    del calibration.SETTINGS[name]
calibration.main(sys.argv[1:])
