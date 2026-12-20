"""Paired, research-only comparison of required and expanded input domains."""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import subprocess
import sys
import warnings
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time

import numpy as np
import sympy as sp
from _domain import POSSIBLE, VIOLATION, Domain, expanded

from beamfeat import BeamFeatRegressor
from beamfeat.search import DEFAULT_FITTED

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "presets"))
from evaluate import basis_check  # noqa: E402
from experiment import digest, nodes  # noqa: E402

a, b, c = sp.symbols("x0 x1 x2", real=True)
LAWS = {
    "oscillating": a / (sp.Rational(6, 5) + sp.cos(sp.Rational(18, 25) * b)),
    "shifted_log": sp.log(b + sp.Rational(2, 5)) * a,
    "periodic": a * sp.sin(sp.Rational(27, 10) * b),
    "root": sp.sqrt(a + b),
    "product": a * b / (b + c),
    "near_pole": a / (sp.Rational(49, 20) - b),
}
OPS = DEFAULT_FITTED + ("sin_scaled", "cos_scaled")
REAL = {}


class Pilot(BeamFeatRegressor):
    """Only use with the fixed, ordinary regression configuration in this study."""

    arm = "A"
    required = None

    def _search(self, X, y, rows, feature_names, units):
        candidates = super()._search(X, y, rows, feature_names, units)
        self.allocation = digest([rows.search.tolist(), rows.selection.tolist()])
        self.held_out = rows.use_holdout
        self.original = digest([n.key for n in candidates])
        self.removed, self.uncertain, self.charged = set(), set(), set()
        if self.arm == "A":
            return candidates
        box = self.required
        if box is None:
            sample = X[rows.search]
            box = dict(zip(feature_names, zip(sample.min(axis=0), sample.max(axis=0))))
        checks = []
        if self.arm in ("B", "D"):
            checks.append((box, self.removed))
        if self.arm in ("C", "D"):
            checks.append((expanded(box), self.charged))
        for domain, flagged in checks:
            guard = Domain(domain)
            for node in candidates:
                if node in self.removed:
                    continue
                status = guard.check(node)
                if status == VIOLATION:
                    flagged.add(node)
                if status == POSSIBLE:
                    self.uncertain.add(node)
        return [n for n in candidates if n not in self.removed]

    def _choose_terms(
        self,
        X,
        y,
        rows,
        feature_names,
        units,
        matrix,
        selection_data,
        selection_target,
        candidate_nodes,
        screened,
    ):
        # Rebuild by node after the ordinary evaluation of selection columns.
        # A column can be missing if it was undefined on the selection rows.
        self.costs = np.array([0.005 if n in self.charged else 0.0 for n in candidate_nodes])
        return super()._choose_terms(
            X,
            y,
            rows,
            feature_names,
            units,
            matrix,
            selection_data,
            selection_target,
            candidate_nodes,
            screened,
        )

    def _forward_path(self, matrix, target, screened, penalties=None):
        if self.charged:
            penalties = self.costs if penalties is None else penalties + self.costs
        return super()._forward_path(matrix, target, screened, penalties)


def simulated(name, seed):
    rng = np.random.default_rng([74251, list(LAWS).index(name), seed])
    X, inside, outside = [rng.uniform(0.5, 2, (size, 3)) for size in (240, 512, 512)]
    edge = np.where(rng.random(512) < 0.5, rng.uniform(0.2, 0.5, 512), rng.uniform(2, 2.35, 512))
    outside[np.arange(512), rng.integers(0, 3, 512)] = edge
    fn = sp.lambdify((a, b, c), LAWS[name], "numpy")
    sigma = 0.1 * (seed % 2) * np.std(fn(*rng.uniform(0.5, 2, (3, 8192))))
    box = {f"x{i}": (0.2, 2.35) for i in range(3)}
    return [(x, fn(*x.T) + sigma * rng.normal(size=len(x))) for x in (X, inside, outside)], box


def datasets():
    with TemporaryDirectory() as directory:
        subprocess.run(
            [
                "Rscript",
                "--vanilla",
                "-e",
                "frames <- list(cars=cars, hills=MASS::hills, Animals=MASS::Animals, cpus=MASS::cpus[2:8]); "
                "for (name in names(frames)) write.csv(frames[[name]],file.path(commandArgs(TRUE)[1],name),row.names=FALSE)",
                directory,
            ],
            check=True,
        )
        return {f.name: np.loadtxt(f, delimiter=",", skiprows=1) for f in sorted(Path(directory).iterdir())}


def observed(name, seed):
    frame = REAL[name]
    n = len(frame)
    ordered = np.argsort(frame[:, 0], kind="stable")
    keep, outside = np.split(ordered, [4 * n // 5])
    rng = np.random.default_rng([1523, seed])
    train, inside = np.split(rng.permutation(keep), [3 * len(keep) // 4])
    return [(frame[idx, :-1], frame[idx, -1]) for idx in (train, inside, outside)], None


def metrics(model, test, train_y):
    X, y = test
    pred = model.predict(X)
    good = np.isfinite(pred)
    residual = np.where(good, pred, train_y.mean()) - y
    loss = (residual**2).mean() / y.var()
    return dict(
        r2=1 - loss,
        nrmse=np.sqrt(loss),
        extreme=int((abs(residual) > 10 * train_y.std()).sum()),
        undefined=int((~good).sum()),
        n=len(y),
        prediction=digest(np.where(good, pred, train_y.mean()).tolist()),
    )


def run(job):
    name, seed = job
    simulated_case = name in LAWS
    parts, box = simulated(name, seed) if simulated_case else observed(name, seed)
    (X, y), inside, outside = parts
    result = {}
    for arm in np.random.default_rng([seed, 1254]).permutation(list("ABCD")):
        model = Pilot(random_state=seed, fitted_ops=OPS)
        model.arm = str(arm)
        model.required = box
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            start = process_time()
            model.fit(X, y)
            elapsed = process_time() - start
            test, edge = metrics(model, inside, y), metrics(model, outside, y)
        rejected = model.selection_result_.n_selected if model.selection_result_ else 0
        # The ordinary estimator shares rows if either half would have <10 rows.
        # Preserve this behaviour and never infer control on those fits.
        if model.held_out:
            assert model.fdr_controlled_ or not rejected
        else:
            assert not model.fdr_controlled_
        assert not model.removed.intersection(model.features_)
        basis, identity = basis_check(model, [LAWS[name]]) if simulated_case else (None, None)
        result[str(arm)] = dict(
            cpu=elapsed,
            inside=test,
            outside=edge,
            nodes=nodes(model.sympy_equation()),
            terms=len(model.features_),
            features=model.formulas(),
            basis=basis,
            identity=identity,
            removed=len(model.removed),
            possible=len(model.uncertain),
            charged=len(model.charged),
            chosen_charged=len(model.charged.intersection(model.features_)),
            rejected=int(rejected),
            held_out=model.held_out,
            controlled=model.fdr_controlled_,
            allocation=model.allocation,
            original=model.original,
            screen=digest([r["formula"] for r in model.selection_report_ or [] if r["screened"]]),
        )
    assert len({r["allocation"] for r in result.values()}) == 1
    assert len({r["original"] for r in result.values()}) == 1
    for left, right in [("A", "C"), ("B", "D")]:
        assert result[left]["screen"] == result[right]["screen"]
    return dict(panel="laws" if simulated_case else "real", family=name, seed=seed, fits=result)


def save(rows):
    text = "".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in rows)
    (ROOT / "paired.jsonl.gz").write_bytes(gzip.compress(text.encode(), mtime=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    logging.getLogger("beamfeat").setLevel(logging.ERROR)
    REAL.update(datasets())
    jobs = [(name, s) for panel, count in [(LAWS, 16), (REAL, 5)] for name in panel for s in range(count)]
    with get_context("fork").Pool(args.workers) as pool:
        rows = []
        for i, row in enumerate(pool.imap(run, jobs), 1):
            rows.append(row)
            if i % 10 == 0:
                print(i, "of", len(jobs), flush=True)
    save(rows)
