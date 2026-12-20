"""Exercise the selection logic independently of the saved outcomes."""

import math

import pytest
from report_size import costs
from size_rules import PRESETS, candidates, select, summarize_folds


def toy():
    no_auto = [0, 1, 5, 0, 1, 5, *range(6, 12)]
    part = dict(dataset="example", seed=3, folds=[dict(alias=no_auto), dict(alias=list(range(12)))])
    values = [
        (0.9, 80),
        (0.85, 2),
        (0.81, 1),
        (0.7, 1),
        (0.6, 1),
        (0.9, 80),
        (0.895, 10),
        (0.9, 40),
        (math.nextafter(0.895, 0.0), 1),
        (0.8, 6),
        (0.8, 4),
        (0.7, 4),
    ]
    rows = [
        dict(
            dataset="example",
            seed=3,
            fold=f,
            index=i,
            r2=values[i][0],
            nodes=values[i][1],
            score=2,
            fit=1,
            export=4,
        )
        for f, fold in enumerate(part["folds"])
        for i in sorted(set(fold["alias"]))
    ]
    return part, rows


def test_eligible_threshold_and_ties():
    part, rows = toy()
    summary = summarize_folds(part, rows)
    assert summary["eligible"]["presets"] == [5, 6]
    assert summary["eligible"]["expanded"] == [0, 5, 6, 7]
    sizes = {0: 15, 5: 15, 6: 40, 7: 5, 8: 1}
    aliases = list(range(12))
    assert candidates(summary, aliases) == sorted(sizes)
    picks = select(summary, aliases, sizes)
    assert picks["presets_fold"] == 6 and picks["presets_refit"] == 5
    assert picks["expanded"] == 0 and picks["expanded_fold"] == 6
    assert picks["expanded_refit"] == 7
    assert all(picks[k] == i for k, i in PRESETS.items())
    # For equal counts prefer higher validation R², then grid order.
    assert select(summary, aliases, dict.fromkeys(sizes, 9))["expanded_refit"] == 0
    for r in rows:
        r["test_r2"] = -1000 if r["index"] == 7 else 1
    assert summarize_folds(part, rows[::-1]) == summary


def test_partial_or_mixed_folds_fail():
    part, rows = toy()
    for bad in (rows[:-1], [*rows, rows[0]], [dict(rows[0], seed=4), *rows[1:]]):
        with pytest.raises(AssertionError):
            summarize_folds(part, bad)


def test_cv_aliases_independent_of_refit_aliases_and_costs():
    part, rows = toy()
    for r in rows:
        r["r2"] = 0.9
    summary = summarize_folds(part, rows)
    cv = {(r["fold"], r["index"]): r for r in rows}
    aliases = part["folds"][0]["alias"]
    fits = {i: dict(fit=10, export=5) for i in set(aliases)}
    sizes = dict.fromkeys(fits, 60)
    sizes[5] = 2
    choice = select(summary, aliases, sizes)
    assert choice["shared_refit"] == 2  # Nominal 2 precedes 5.
    assert choice["presets_refit"] == 5

    def measure(method):
        return costs(method, choice[method], summary, aliases, fits, part, cv)

    assert measure("minimal")["total"] == 10
    assert measure("shared")["total"] == 9 * 3 + 10
    assert measure("shared_fold")["total"] == 9 * 7 + 10
    assert measure("shared_refit")["total"] == 9 * 3 + 3 * 15
    assert measure("shared_refit")["refits"] == 3
    assert measure("expanded_refit")["refits"] == 9
    assert measure("expanded_refit")["total"] == 21 * 3 + 9 * 15
    assert measure("presets_refit")["total"] == 6 * 3 + 3 * 15
    summary["eligible"]["shared"] = [2, 5]
    assert measure("shared_refit")["total"] == 9 * 3 + 10
