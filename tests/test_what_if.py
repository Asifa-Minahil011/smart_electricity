"""What-If Simulator tests (synthetic inputs; logic only)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import copy

import numpy as np
import pytest

from src.optimizer import Appliance, optimize
from src.what_if import apply_changes, run_scenario, simulate

FC = np.full(24, 1.0)
APPS = [Appliance("A", 3.0, 2, 18), Appliance("B", 3.0, 2, 18)]


def test_baseline_matches_optimizer_directly():
    res = run_scenario(APPS, FC, "model", limit_kw=6.0)
    rows, before, after = optimize(APPS)
    assert [r["optimal_start"] for r in res["schedule"]] == [
        r["optimal_start"] for r in rows
    ]
    assert res["saving"] == pytest.approx(before - after)
    assert res["estimate_type"].startswith("scenario estimate")
    assert "usual_appliance_load" in res
    assert "optimized_appliance_load" in res
    assert "peak_after" not in res


def test_scenarios_do_not_mutate_inputs():
    apps, fc = copy.deepcopy(APPS), FC.copy()
    simulate(
        apps, fc, "model",
        {"s1": {
            "limit_kw": 3.5,
            "overrides": {"A": {"power_kw": 9.0, "duration_h": 3}},
            "remove": ["B"],
            "add": [Appliance("C", 1.0, 1, 5)],
        }},
        limit_kw=6.0,
    )
    assert apps == APPS and (fc == FC).all()


def test_household_limits_are_reported_as_unverifiable():
    out = simulate(APPS, FC, "model", {"tight": {"limit_kw": 3.5}}, limit_kw=6.0)
    base, scenario = out["baseline"], out["scenarios"]["tight"]

    assert base["violations"] == [
        {"type": "household_limit_unverifiable", "limit_kw": 6.0}
    ]
    assert scenario["violations"] == [
        {"type": "household_limit_unverifiable", "limit_kw": 3.5}
    ]
    assert scenario["limit_kw"] == 3.5 and base["limit_kw"] == 6.0
    assert scenario["vs_baseline"]["n_violations_scenario"] == 1
    assert scenario["limit_check_available"] is False


def test_override_and_remove_and_add():
    apps, _ = apply_changes(
        APPS, 6.0,
        {
            "remove": ["B"],
            "overrides": {"A": {"power_kw": 1.0}},
            "add": [Appliance("C", 1.0, 1, 5)],
        },
    )
    assert [a.name for a in apps] == ["A", "C"]
    assert apps[0].power_kw == 1.0 and APPS[0].power_kw == 3.0

    out = simulate(APPS, FC, "model", {"no B": {"remove": ["B"]}}, limit_kw=6.0)
    assert out["scenarios"]["no B"]["vs_baseline"]["saving_diff"] < 0


def test_manual_saving_in_scenario():
    out = simulate(
        [Appliance("A", 2.0, 2, 18)],
        FC,
        "model",
        {"heavier": {"overrides": {"A": {"power_kw": 4.0}}}},
    )
    assert out["baseline"]["saving"] == pytest.approx(0.6)
    assert out["scenarios"]["heavier"]["saving"] == pytest.approx(1.2)


@pytest.mark.parametrize(
    "changes",
    [
        {"remove": ["nope"]},
        {"overrides": {"nope": {"power_kw": 1}}},
        {"overrides": {"A": {"name": "z"}}},
        {"add": [Appliance("A", 1.0, 1, 5)]},
        {"bogus": 1},
    ],
)
def test_invalid_scenarios_rejected(changes):
    with pytest.raises(ValueError):
        run_scenario(APPS, FC, "model", limit_kw=6.0, changes=changes)


def test_invalid_override_value_rejected_by_optimizer_validation():
    with pytest.raises(ValueError):
        run_scenario(
            APPS, FC, "model",
            changes={"overrides": {"A": {"duration_h": 30}}},
        )


def test_dummy_and_unavailable():
    assert run_scenario(APPS, FC, "dummy")["status"] == "illustrative"
    result = run_scenario(APPS, None, "model")
    assert result["status"] == "unavailable" and "cost_after" not in result

    out = simulate(APPS, None, "model", {"s": {"limit_kw": 4}})
    assert out["scenarios"]["s"]["vs_baseline"] is None
