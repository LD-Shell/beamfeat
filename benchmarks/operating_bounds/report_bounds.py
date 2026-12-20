"""Check matched runs and regenerate the operating bounds tables from the archive."""

import argparse
import gzip
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from design import HERE, RULES, tasks

ARCHIVE = HERE / "records.json.gz"


def collect():
    root = Path(os.environ.get("RUNS", HERE / "runs"))
    records = []
    for task in tasks():
        name = "_".join(map(str, task)) + ".json"
        r = json.loads((root / name).read_bytes())
        r["previous"] = json.loads((root / "previous" / name).read_bytes())
        records.append(r)
    return records


def check(records):
    assert len(records) == 608
    assert {tuple(r["task"]) for r in records} == set(tasks())
    identities = {}
    for r in records:
        old = r["previous"]
        for k in ("task", "train", "tests"):
            assert old[k] == r[k]
        key = tuple(r["task"][:3])
        digests = r["train"], r["tests"], r["state"]
        assert identities.setdefault(key, digests) == digests
        assert set(r["models"]) == set(RULES)
        base = r["models"]["original"]
        for k in ("nodes", "formula", "screen", "scope"):
            assert old[k] == base[k]
        for view, digest in old["predictions"].items():
            assert base["tests"][view]["prediction"] == digest
        for fit in r["models"].values():
            assert fit["screen"] == base["screen"] and fit["terms"] <= fit["screened"]
            assert fit["terms"] == len(fit["formula"]) and fit["nodes"] >= 1
            assert fit["positive"] <= fit["costs"] <= fit["screened"]
            for view, count in r["rows"].items():
                t = fit["tests"][view]
                assert 0 <= t["severe"] <= count and 0 <= t["undefined"] <= count
                for kind, probe in t.get("policy", {}).items():
                    if kind == "clip":
                        assert probe["undefined"] == t["undefined"]
                    else:
                        assert 0 <= probe["missed"] <= min(probe["accepted"], t["severe"])
                        assert probe["accepted"] <= count - t["undefined"]


def frames(records):
    scores, policies = [], []
    for r in records:
        panel, name, seed, setting = r["task"]
        source = r["models"]["original"]
        for view, n in r["rows"].items():
            info = dict(
                panel=panel,
                dataset=name,
                seed=seed,
                setting=setting,
                view=view,
                rows=n,
                train_n=r["n"],
                noisy=r["noisy"],
            )
            base = source["tests"][view]
            for rule, fit in r["models"].items():
                t = fit["tests"][view]
                extra = {k: v for k, v in fit.items() if k not in ("formula", "tests", "rule")}
                scores.append(
                    dict(
                        **info,
                        rule=rule,
                        delta=t["r2"] - base["r2"],
                        changed=base["prediction"] != t["prediction"],
                        **{k: v for k, v in t.items() if k != "policy"},
                        previous_fit=r["previous"]["fit"],
                        original_fit=source["fit"],
                        **extra,
                    )
                )
            for trigger, probe in base["policy"].items():
                if trigger == "clip":
                    policies.append(
                        dict(
                            **info,
                            trigger=trigger,
                            accepted=n - base["undefined"],
                            missed=probe["severe"],
                            sum_sq=None,
                            raw_r2=base["r2"],
                            clipped_r2=probe["r2"],
                            base_severe=base["severe"],
                            undefined=probe["undefined"],
                        )
                    )
                else:
                    policies.append(
                        dict(
                            **info,
                            trigger=trigger,
                            base_severe=base["severe"],
                            undefined=base["undefined"],
                            **probe,
                        )
                    )
    return pd.DataFrame(scores), pd.DataFrame(policies)


def summarize(g, interval=False):
    worst = g.loc[g.delta.idxmin()]
    exact = g.exact.dropna()
    means = g.groupby("dataset").delta.mean().to_numpy()
    low = high = None
    if interval and len(means) > 1:
        rng = np.random.default_rng(872031)
        low, high = np.quantile(rng.choice(means, (10000, len(means))).mean(axis=1), [0.025, 0.975])
    return dict(
        splits=len(g),
        tasks=len(means),
        rows=g.rows.sum(),
        mean_r2=g.r2.mean(),
        median_r2=g.r2.median(),
        mean_delta=g.delta.mean(),
        median_delta=g.delta.median(),
        low=low,
        high=high,
        sd_delta=g.delta.std(),
        wins=(g.delta > 0.005).sum(),
        losses=(g.delta < -0.005).sum(),
        big_losses=(g.delta < -0.05).sum(),
        worst_delta=worst.delta,
        worst_dataset=worst.dataset,
        worst_seed=worst.seed,
        worst_setting=worst.source_setting,
        negative=(g.r2 < 0).sum(),
        mean_nrmse=g.nrmse.mean(),
        median_nrmse=g.nrmse.median(),
        max_sd=g.max_sd.max(),
        undefined=g.undefined.sum(),
        severe=g.severe.sum(),
        changed=g.changed.sum(),
        nodes=g.nodes.median(),
        terms=g.terms.median(),
        matches=exact.sum() if len(exact) else None,
        eligible=len(exact),
        discoveries=(g.screened > 0).sum(),
        fit_cpu=g.fit.sum(),
        cpu_ratio=g.fit.sum() / g.original_fit.sum(),
        predict_ms=1000 * g.predict.median(),
        median_rss=g.rss.median(),
        report_ms=1000 * g.report.median() if g.report.notna().any() else None,
        enclosed=g.enclosed.dropna().sum() if g.enclosed.notna().any() else None,
    )


def decisions(g):
    accepted = g.accepted.sum()
    clip = g.trigger.iloc[0] == "clip"
    return dict(
        splits=len(g),
        rows=g.rows.sum(),
        undefined=g.undefined.sum(),
        accepted=accepted,
        coverage=accepted / g.rows.sum(),
        base_severe=g.base_severe.sum(),
        remaining=g.missed.sum(),
        accepted_nrmse=np.sqrt(g.sum_sq.sum() / accepted) if accepted and not clip else None,
        raw_median=g.raw_r2.median() if clip else None,
        clip_median=g.clipped_r2.median() if clip else None,
        median_delta=(g.clipped_r2 - g.raw_r2).median() if clip else None,
        mean_delta=(g.clipped_r2 - g.raw_r2).mean() if clip else None,
        big_losses=((g.clipped_r2 - g.raw_r2) < -0.05).sum() if clip else None,
    )


def grouped(frame, keys, fn):
    results = []
    for choice in ("all", "each"):
        data = frame.assign(source_setting=frame.setting)
        if choice == "all":
            data = data.assign(setting="all")
        for idx, g in data.groupby(keys, sort=True):
            results.append(dict(**dict(zip(keys, idx, strict=True)), **fn(g)))
    return pd.DataFrame(results)


def report(records):
    check(records)
    fits, policies = frames(records)
    keys = ["panel", "view", "setting"]
    return dict(
        splits=fits,
        summary=grouped(fits, keys + ["rule"], lambda g: summarize(g, True)),
        problems=grouped(fits, keys + ["dataset", "rule"], summarize),
        samples=grouped(
            fits[fits.panel == "synthetic"], keys + ["train_n", "noisy", "rule"], lambda g: summarize(g, True)
        ),
        actions=policies,
        policies=grouped(policies, keys + ["trigger"], decisions),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    records = collect() if args.collect else json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    data = report(records)
    if args.collect:
        raw = json.dumps(records, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ARCHIVE.write_bytes(gzip.compress(raw, mtime=0))
    for k, frame in data.items():
        frame.to_csv(HERE / (k + ".csv"), index=False, float_format="%.14g")
    print(len(records), "matched experiments,", len(data["splits"]), "scored fits and views")
