"""beamfeat's input_test="equation" against prototype.py's EquationTestRegressor, which made
the records: the same terms and coefficients on 21 items of the release comparison's studies.

    python check_identity.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "release_comparison"))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")
import harness  # noqa: E402
from prototype import EquationTestRegressor  # noqa: E402

from beamfeat import BeamFeatRegressor  # noqa: E402

items = [("designs", f"{d}:{s}") for d in ("planted_snr1_n300_k20", "planted_snr1_n1000_k5", "proxy_snr3_n1000_k20",
                                           "proxy_snr1_n300_k5", "null_n1000_p20") for s in (0, 1)]
items += [("suite", f"{d}:1") for d in ("diamonds", "tips", "friedman1", "mpg", "california_housing", "threshold_step")]
items += [("highdim", "communities:0"), ("highdim", "riboflavin:2"), ("feynman", harness.feynman_items()[7][1]),
          ("stress", harness.stress_items()[5][1]), ("junk", harness.junk_items()[3][1])]
same = 0
for study, name in items:
    X, y, Xt, yt, problem, base, measure = harness.load_item(study, name)
    a = EquationTestRegressor(**base).fit(X, y)
    b = BeamFeatRegressor(**base, input_test="equation").fit(X, y)
    match = a.feature_formulas_ == b.feature_formulas_ and np.allclose(np.atleast_1d(a.coef_), np.atleast_1d(b.coef_))
    same += match
    print(f"{study:<8} {name:<26} {'same' if match else 'DIFFERENT'}  {len(b.feature_formulas_)} terms")
print(f"same fit on {same} of {len(items)} items")
