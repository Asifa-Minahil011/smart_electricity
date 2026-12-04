"""Energy Waste Detective tests (synthetic inputs; logic only)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from src.energy_waste import detect_energy_waste
from src.optimizer import Appliance, optimize

FC = np.full(24, 1.0)


def run(apps, fc=FC, source="model", limit=None):
    rows, _, _ = optimize(apps)
    return detect_energy_waste(fc, source, apps, rows, limit_kw=limit)


def keys(res):
    return [f["key"] for f in res["findings"]]


def test_expensive_usual_schedule_found_with_numbers():
    res = run([Appliance("W", 2.0, 2, 18)])
    f = res["findings"][0]
    assert f["key"] == "usual_expensive_W"
    assert f["severity"] == "high"
    assert f["evidence"]["usual_cost"] == pytest.approx(1.0)
    assert f["evidence"]["optimized_cost"] == pytest.approx(0.4)
    assert f["evidence"]["extra_cost_pct"] == pytest.approx(60.0)
    assert f["kind"] == "potential inefficiency"
    assert "not measured" in f["basis"] and f["suggested_action"]
    assert res["summary"]["potential_saving"] == pytest.approx(0.6)


def test_severity_scales_with_extra_cost():
    res = run([Appliance("W", 1.0, 2, 8)])
    assert res["findings"][0]["severity"] == "high"
    res = run([Appliance("W", 1.0, 1, 22)])
    assert res["findings"][0]["evidence"]["extra_cost"] == pytest.approx(0.05)


def test_no_finding_when_already_cheapest():
    assert run([Appliance("W", 1.0, 2, 5)])["findings"] == []


def test_household_limit_is_reported_as_unverifiable():
    res = run([Appliance("Big", 3.0, 2, 18)], limit=2.0)
    assert keys(res).count("limit_unverifiable") == 1
    finding = next(f for f in res["findings"] if f["key"] == "limit_unverifiable")
    assert finding["evidence"]["limit_check_available"] is False
    assert "cannot be determined" in finding["explanation"]


def test_high_forecast_does_not_create_household_limit_claim():
    res = run([Appliance("A", 1.0, 2, 5)], fc=np.full(24, 7.0), limit=6.0)
    finding = next(f for f in res["findings"] if f["key"] == "limit_unverifiable")
    assert "hours_over_from_forecast_alone" not in finding["evidence"]
    assert "limit_exceeded" not in keys(res)


def test_window_too_short_finding():
    res = run([Appliance("A", 1.0, 3, 10, earliest=10, latest_end=11)])
    assert keys(res) == ["window_too_short_A"]
    assert res["findings"][0]["severity"] == "high"


def test_overlap_finding():
    res = run([Appliance("A", 1.0, 2, 18), Appliance("B", 2.0, 2, 19)])
    f = next(f for f in res["findings"] if f["key"] == "overlap_usual")
    assert f["evidence"]["overlap_hours"] == [19]
    assert f["evidence"]["max_appliance_kw"] == pytest.approx(3.0)
    assert "peak_appliance_hour" in f["evidence"]


def test_dummy_and_unavailable():
    res = run([Appliance("W", 2.0, 2, 18)], source="dummy")
    assert res["status"] == "illustrative"
    assert all(f["illustrative"] for f in res["findings"])

    rows, _, _ = optimize([Appliance("W", 2.0, 2, 18)])
    res = detect_energy_waste(None, "model", [Appliance("W", 2.0, 2, 18)], rows)
    assert res["status"] == "unavailable"
    assert res["findings"] == []
    assert run([])["findings"] == []
