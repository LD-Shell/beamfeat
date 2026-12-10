"""``parsimony_holdout/parsimony_alpha.py`` with the defaults of its archived run.

That run (commit aa9ea25, 0.6.0) had fitted constants on by default and no magnitude slots, so the
slots are off here. The setting that runs the conditional re-test after the forward step without
``parsimony_alpha`` raises from 0.8 and is left out. The arguments are parsimony_alpha.py's:

    python benchmarks/rerun_0.8.3/parsimony_alpha_archived.py --out <dir>
    python benchmarks/rerun_0.8.3/parsimony_alpha_archived.py --out <dir> --tabulate
"""

import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH / "search_stress"))
sys.path.insert(0, str(BENCH / "parsimony_holdout"))
import with_options  # noqa: E402

with_options.set_defaults({"magnitude_slots": 0})
import calibration  # noqa: E402
import parsimony_alpha  # noqa: E402  (sets calibration.SETTINGS to its four settings)

del calibration.SETTINGS["conditional_0.3"]
parsimony_alpha.main(sys.argv[1:])
