"""Post hoc width and final candidate cap contrasts. Presets remain frozen."""

from __future__ import annotations

import argparse
import logging
from collections import defaultdict
from multiprocessing import get_context

import numpy as np
from evaluate import FRAMES, OUT, pack, path, read, run
from panels import jobs, real_data
from report_presets import contrast, save
from select_presets import paired

# With max_features=None the search uses the width as its final cap.
# The two diagonal cells were already measured in the final evaluation.
CROSSED = {
    "width_only": dict(beam_width=25, max_features=50),
    "cap_only": dict(beam_width=50, max_features=25),
}


def fit(workers):
    FRAMES.update(real_data("final"))
    (OUT / "limits").mkdir(parents=True, exist_ok=True)
    planned = [
        ("limits", job, name, params, 0) for job in jobs("final", FRAMES) for name, params in CROSSED.items()
    ]
    assert len(set(map(path, planned))) == len(planned) == 1232
    pending = [t for t in planned if not path(t).exists()]
    # Randomize order within splits and distribute the long fits.
    np.random.default_rng(11268).shuffle(pending)
    pending.sort(key=lambda t: -t[1]["n"] * t[1]["p"])
    print(len(pending), "pending", flush=True)
    if pending:
        with get_context("fork").Pool(workers, maxtasksperchild=1) as pool:
            for i, filename in enumerate(pool.imap_unordered(run, pending), 1):
                if i % 50 == 0:
                    print(i, filename, flush=True)
    pack("limits", planned)


def contrasts(rows):
    for reference, comparisons in [
        ("default", ("width_only", "cap_only", "compact")),
        ("cap_only", ("compact",)),
        ("width_only", ("compact",)),
    ]:
        cells = defaultdict(list)
        for r, b in paired(rows, reference):
            assert r["allocation"] == b["allocation"] and r["reserved"] == b["reserved"] == 0
            if r["id"] in comparisons:
                for family in ("all", r["family"]):
                    cells[r["panel"], family, r["id"]].append((r, b))
        for (panel, family, name), matches in cells.items():
            yield dict(
                panel=panel,
                family=family,
                reference=reference,
                comparison=name,
                **contrast(matches),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, help="fit both crossed cells before reporting")
    args = parser.parse_args()
    logging.getLogger("beamfeat").setLevel(logging.ERROR)
    if args.workers:
        fit(args.workers)
    records = [r for r in read("final") if r["id"] in ("default", "compact")]
    save("limits", contrasts(records + read("limits")))
