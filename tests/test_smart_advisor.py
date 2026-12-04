"""Smart Energy Advisor tests (synthetic inputs; logic only)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json

import numpy as np
import pandas as pd
import pytest

import src.forecast as fcm
from src.optimizer import Appliance, optimize
from src.smart_advisor import build_advice

FC = np.full(24, 1.0)


def run(apps, fc=FC, source="model", limit=None, **kw):
    rows, _, _ = optimize(apps)
    return rows, build_advice(fc, source, apps, rows, limit_kw=limit, **kw)


def rec(advice, rid):
    return next((r for r in advice["recommendations"] if r["id"] == rid), None)


def test_shift_recommendation_uses_real_numbers():
    apps = [Appliance("Washer", 2.0, 2, 18)]
    _, adv = run(apps)
    r = rec(adv, "shift_Washer")
    assert r["evidence"]["saving"] == pytest.approx(0.6)
    assert r["evidence"]["to_start"] == 5
    assert "05:00-07:00" in r["message"]
    assert "18:00-20:00" in r["message"]
    assert "0.60" in r["message"]
    s = adv["summary"]
    assert s["saving"] == pytest.approx(0.6)
    assert s["cost_before"] - s["cost_after"] == pytest.approx(s["saving"])
    assert "appliance-only" in s["basis"]
    assert adv["status"] == "ok"


def test_already_optimal_gets_no_shift():
    _, adv = run([Appliance("W", 1.0, 2, 5)])
    assert rec(adv, "shift_W") is None
    assert rec(adv, "already_best")
    assert rec(adv, "total_saving")["title"] == "No estimated appliance-cost saving"


def test_peak_hours_listed():
    _, adv = run([Appliance("W", 1.0, 2, 18)])
    e = rec(adv, "expensive_hours")["evidence"]
    assert e["peak_hours"] == [18, 19, 20, 21]
    assert e["appliance_hours_in_peak_usual"] == 2
    assert e["appliance_hours_in_peak_optimized"] == 0


def test_household_limit_is_reported_as_unverifiable():
    _, adv = run([Appliance("Big", 3.0, 2, 18)], limit=2.0)
    r = rec(adv, "limit_unverifiable")
    assert r is not None
    assert r["evidence"]["limit_check_available"] is False
    assert rec(adv, "unscheduled_limit_Big") is None


def test_window_too_short_reported():
    apps = [Appliance("A", 1.0, 3, 10, earliest=10, latest_end=11)]
    _, adv = run(apps)
    assert rec(adv, "unscheduled_window_A")["priority"] == "high"
    assert rec(adv, "shift_A") is None


def test_dummy_forecast_is_illustrative():
    _, adv = run([Appliance("W", 2.0, 2, 18)], source="dummy")
    assert adv["status"] == "illustrative"
    assert "ILLUSTRATIVE" in adv["label"]
    assert adv["recommendations"]
    assert all(r["illustrative"] and r["message"].startswith("[Illustrative]")
               for r in adv["recommendations"])


@pytest.mark.parametrize("fc,src", [
    (None, "model"), (np.ones(23), "model"),
    (np.full(24, np.nan), "model"), (FC, None), (FC, "guess")
])
def test_unavailable_forecast_gives_no_recommendations(fc, src):
    apps = [Appliance("W", 2.0, 2, 18)]
    rows, _, _ = optimize(apps)
    adv = build_advice(fc, src, apps, rows)
    assert adv["status"] == "unavailable"
    assert adv["recommendations"] == []
    assert adv["summary"] is None


def test_empty_appliances():
    adv = build_advice(FC, "model", [], [])
    assert adv["recommendations"][0]["id"] == "no_appliances"
    assert adv["summary"] is None


def test_historical_evaluation_included_and_skips_reported():
    df = pd.DataFrame({
        "appliance_saving": [1.0, 2.0],
        "appliance_saving_pct": [10.0, 20.0],
        "appliance_cost_before": [10.0, 10.0],
    })
    df.attrs["skipped_days"] = [("2010-01-03", "x")]
    _, adv = run([Appliance("W", 2.0, 2, 18)], evaluation=df)
    h = rec(adv, "historical_check")
    assert h["evidence"]["mean_appliance_saving"] == 1.5
    assert h["evidence"]["days_skipped"] == 1
    assert "not measured household savings" in h["message"]


def test_output_is_json_and_inputs_untouched():
    apps = [Appliance("W", 2.0, 2, 18)]
    fc = pd.Series(np.ones(24))
    rows, _, _ = optimize(apps)
    snap = [dict(r) for r in rows]
    adv = build_advice(fc, "model", apps, rows)
    json.dumps(adv)
    assert rows == snap
    assert (fc == 1).all()
    assert apps[0].preferred_start == 18


def test_missing_model_falls_back_to_dummy_with_reason(monkeypatch):
    monkeypatch.setattr(fcm, "load_model", lambda: None)
    fc, source = fcm.get_forecast()
    assert source == "dummy" and fcm.FALLBACK_REASON
    apps = [Appliance("W", 2.0, 2, 18)]
    rows, _, _ = optimize(apps)
    assert build_advice(fc, source, apps, rows)["status"] == "illustrative"
