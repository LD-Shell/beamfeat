"""Check three paired predictions for each of 119 laws."""

import json
from pathlib import Path
from statistics import mean, median

path = Path(__file__).with_name("power.jsonl")
rows = [json.loads(s) for s in path.read_text().splitlines()]
laws = {r["dataset"] for r in rows}
assert len(laws) == 119 and len(rows) == 357
assert {(r["dataset"], r["seed"]) for r in rows} == {(law, seed) for law in laws for seed in range(3)}
assert all(r["hit"] or r["base"] == r["probe"] for r in rows)
print("Proposals", sum(r["hit"] for r in rows))
for key in ("0.01", "0.1", "permuted"):
    print(key, sum(r["controls"][key] for r in rows))
for method in ("base", "probe"):
    fits = [r[method] for r in rows]
    print(
        method,
        "undefined",
        sum(f["undefined"] for f in fits),
        "mean score",
        mean(f["r2"] for f in fits),
        "mean terms",
        mean(f["terms"] for f in fits),
        "median terms",
        median(f["terms"] for f in fits),
    )
    for threshold in (0.999, 0.999999):
        print(method, threshold, sum(f["r2"] > threshold for f in fits))
for higher, lower in [("probe", "base"), ("base", "probe")]:
    wins = [r["dataset"] for r in rows if r[higher]["r2"] > 0.999 >= r[lower]["r2"]]
    print(higher, "only", len(wins), "on", len(set(wins)), "laws")
