"""Compare the conditional re-test cell by cell: 0.8.3 (partial correlation)
against 0.8.4 (HC3-studentised), at q = 0.1 with BY and BH.

Given the records of the earlier study whose cells and seeds study.py uses
(made on 0.8.2, not kept in this repository), checks first that 0.8.3
reproduces them exactly: the test did not change between the two releases.

    python -I -B report.py results/cells_0.8.3.json results/cells_0.8.4.dev0.json [--holm FILE]

With --markdown, the README's tables for every run given, the first being the
one the others are measured against:

    python -I -B report.py --markdown results/cells_0.8.3.json \
        results/cells_0.8.4.dev0.json results/cells_0.8.4_hc2.json
"""

import argparse
import json

import numpy as np

KEY = ("noise", "m", "s", "n", "rho")
MEASURES = ("rejections", "FDR", "FWER", "power", "exact")


def load(path):
    data = json.load(open(path))
    rows = data["cells"] if "cells" in data else data["rows"]
    name = data.get("version", data.get("beamfeat"))
    if data.get("weights", "release") != "release":
        name += f" ({data['weights'].upper()} weights)"
    return name, {tuple(r[k] for k in KEY): r for r in rows}


def reproduces(old, holm):
    differ = []
    for key, row in holm.items():
        for arm in ("BY", "BH"):
            for measure in MEASURES:
                a, b = row[arm][measure], old[key][arm][measure]
                if (a is None) != (b is None) or (a is not None and abs(a - b) > 1e-12):
                    differ.append((key, arm, measure, a, b))
    return differ


def markdown(runs):
    """The README's two tables: the summary, and the cells with heteroscedastic errors."""
    names = [name for name, _ in runs]
    first = runs[0][1]
    hetero = sorted(k for k in first if k[0] == "t3_hetero")
    gauss = sorted(k for k in first if k[0] == "gaussian")

    def worst_loss(cells):
        return min(cells[k]["BH"]["power"] - first[k]["BH"]["power"] for k in gauss if k[2])

    rows = [
        ("heteroscedastic errors, no true term: any rejection with BH, worst of 4 cells",
         lambda c: f"{max(c[k]['BH']['FWER'] for k in hetero if not k[2]):.3f}"),
        ("&nbsp;&nbsp;the same with BY",
         lambda c: f"{max(c[k]['BY']['FWER'] for k in hetero if not k[2]):.3f}"),
        ("&nbsp;&nbsp;the first term alone rejected at 0.1, worst of 4",
         lambda c: f"{max(c[k]['first_term_raw_rejection'] for k in hetero if not k[2]):.3f}"),
        ("&nbsp;&nbsp;cells whose BH FDR exceeds 0.1 by more than 2 SE, of 12",
         lambda c: str(sum(c[k]["BH"]["FDR"] > 0.1 + 2 * c[k]["BH"]["FDR_se"] for k in hetero))),
        ("&nbsp;&nbsp;power with BH, mean of 8 cells",
         lambda c: f"{np.mean([c[k]['BH']['power'] for k in hetero if k[2]]):.3f}"),
        ("Gaussian errors: largest FDR with BH, of 126 cells",
         lambda c: f"{max(c[k]['BH']['FDR'] for k in gauss):.3f}"),
        ("&nbsp;&nbsp;power with BH, mean of 90 cells",
         lambda c: f"{np.mean([c[k]['BH']['power'] for k in gauss if k[2]]):.3f}"),
        ("&nbsp;&nbsp;on 45 rows, 45 cells",
         lambda c: f"{np.mean([c[k]['BH']['power'] for k in gauss if k[2] and k[3] == 45]):.3f}"),
        ("&nbsp;&nbsp;on 150 rows, 45 cells",
         lambda c: f"{np.mean([c[k]['BH']['power'] for k in gauss if k[2] and k[3] == 150]):.3f}"),
        ("&nbsp;&nbsp;power with BY, mean of 90 cells",
         lambda c: f"{np.mean([c[k]['BY']['power'] for k in gauss if k[2]]):.3f}"),
        (f"&nbsp;&nbsp;largest loss of BH power in a cell, against {names[0]}",
         lambda c: "—" if c is first else f"{worst_loss(c):+.3f}"),
    ]
    out = ["| measure | " + " | ".join(names) + " |", "| :-- |" + " --: |" * len(names)]
    for label, fn in rows:
        out.append(f"| {label} | " + " | ".join(fn(cells) for _, cells in runs) + " |")
    out += ["", "| terms | true | rows | BH FDR | BY FDR | BH power |", "| --: | --: | --: | :-- | :-- | :-- |"]
    for k in hetero:
        cell = lambda arm, measure: " / ".join(  # noqa: E731
            "—" if cells[k][arm][measure] is None else f"{cells[k][arm][measure]:.3f}" for _, cells in runs)
        out.append(f"| {k[1]} | {k[2]} | {k[3]} | {cell('BH', 'FDR')} | {cell('BY', 'FDR')} | {cell('BH', 'power')} |")
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--holm")
    parser.add_argument("--markdown", action="store_true")
    args = parser.parse_args()
    if args.markdown:
        print(markdown([load(path) for path in args.runs]))
        return
    v_old, old = load(args.runs[0])
    v_new, new = load(args.runs[1])
    if args.holm:
        v_holm, holm = load(args.holm)
        differ = reproduces(old, holm)
        print(f"{v_old} against the Holm study's {v_holm}: {len(holm)} cells, "
              f"{len(differ)} measures differ" + (f", first {differ[0]}" if differ else ""))

    print(f"\n{v_old} -> {v_new}, q = 0.1")
    for noise in ("gaussian", "t3_hetero"):
        keys = sorted(k for k in old if k[0] == noise)
        null = [k for k in keys if k[2] == 0]
        true = [k for k in keys if k[2] > 0]
        print(f"\n== {noise}: {len(keys)} cells ({len(null)} with no true term)")
        for arm in ("BY", "BH"):
            fdr_old = np.array([old[k][arm]["FDR"] for k in keys])
            fdr_new = np.array([new[k][arm]["FDR"] for k in keys])
            se_new = np.array([new[k][arm]["FDR_se"] for k in keys])
            over = [k for k, f, s in zip(keys, fdr_new, se_new) if f > 0.1 + 2 * s]
            print(f"  {arm}: largest FDR {fdr_old.max():.3f} -> {fdr_new.max():.3f}; cells above 0.1 by more "
                  f"than 2 SE: {sum(f > 0.1 + 2 * s for f, s in zip(fdr_old, [old[k][arm]['FDR_se'] for k in keys]))}"
                  f" -> {len(over)}")
            if null:
                g_old = [old[k][arm]["FWER"] for k in null]
                g_new = [new[k][arm]["FWER"] for k in null]
                print(f"      no true term, any rejection: {min(g_old):.3f}-{max(g_old):.3f} -> "
                      f"{min(g_new):.3f}-{max(g_new):.3f}")
            if true:
                p_old = np.array([old[k][arm]["power"] for k in true])
                p_new = np.array([new[k][arm]["power"] for k in true])
                d = p_new - p_old
                print(f"      power, mean over {len(true)} cells: {p_old.mean():.3f} -> {p_new.mean():.3f} "
                      f"(change {d.min():+.3f} to {d.max():+.3f}; lower by > 0.01 in {int((d < -0.01).sum())})")
        raw_old = [old[k]["first_term_raw_rejection"] for k in null if "first_term_raw_rejection" in old[k]]
        raw_new = [new[k]["first_term_raw_rejection"] for k in null if "first_term_raw_rejection" in new[k]]
        if raw_old and raw_new:
            print(f"  first term alone rejected at 0.1, no true term: {min(raw_old):.3f}-{max(raw_old):.3f} -> "
                  f"{min(raw_new):.3f}-{max(raw_new):.3f}")
        if noise == "t3_hetero":
            print("  cell by cell (m, s, n): BY FDR, BH FDR, BH power")
            for k in keys:
                o, w = old[k], new[k]
                pw = (f"{o['BH']['power']:.3f} -> {w['BH']['power']:.3f}" if k[2] else "-")
                print(f"    {k[1:4]}: BY {o['BY']['FDR']:.3f} -> {w['BY']['FDR']:.3f}, "
                      f"BH {o['BH']['FDR']:.3f} -> {w['BH']['FDR']:.3f}, power {pw}")
    secs_old = sum(r["seconds"] for r in old.values())
    secs_new = sum(r["seconds"] for r in new.values())
    print(f"\nCPU seconds over all cells, on a machine shared with other runs (timing.py measures speed): "
          f"{secs_old:.0f} -> {secs_new:.0f}")


if __name__ == "__main__":
    main()
