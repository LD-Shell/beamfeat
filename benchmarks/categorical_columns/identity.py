"""Same fit as 0.8.3 with categorical_columns left at None: formulas and predictions, item by item.

    python identity.py <src of 0.8.3> <src of the branch>
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ITEMS = ["557_analcatdata_apnea1", "1028_SWD", "210_cloud", "auto_insurance_price", "solar_flare", "1027_ESL",
         "monk1", "titanic", "breast_cancer", "credit_approval_germany", "car_evaluation", "penguins"]
CHILD = r'''
import json, sys, warnings, numpy as np, pandas as pd
warnings.simplefilter("ignore")
from sklearn.model_selection import train_test_split
from beamfeat import BeamFeatClassifier, BeamFeatRegressor
out = {}
for name in sys.argv[2:]:
    d = pd.read_csv(f"{sys.argv[1]}/{name}.tsv.gz", sep="\t").dropna()
    X, y = d.drop(columns="target"), d["target"].to_numpy()
    reg = y.dtype.kind == "f" and len(np.unique(y)) > 20
    Xt, Xs, yt, ys = train_test_split(X, y, train_size=0.75, random_state=0)
    m = (BeamFeatRegressor if reg else BeamFeatClassifier)(random_state=0).fit(Xt, yt)
    out[name] = {"formulas": list(m.feature_formulas_), "predict": np.asarray(m.predict(Xs), float).tolist()}
print(json.dumps(out))
'''
runs = []
for src in sys.argv[1:3]:
    result = subprocess.run([sys.executable, "-c", CHILD, str(HERE / "pmlb_cache"), *ITEMS], capture_output=True,
                            text=True, env={"PYTHONPATH": src, "OPENBLAS_NUM_THREADS": "1", "PATH": "/usr/bin"})
    if result.returncode:
        sys.exit(result.stderr[-2000:])
    runs.append(json.loads(result.stdout))
same = [n for n in ITEMS if runs[0][n] == runs[1][n]]
lines = [f"same fit on {len(same)} of {len(ITEMS)} items"] + [f"differs: {n}" for n in ITEMS if n not in same]
(HERE / "IDENTITY.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
