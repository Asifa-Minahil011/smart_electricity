"""Historical evaluation tests: appliance costs and forecast accuracy are separate."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import pytest

from src import evaluate_savings as ev
from src.optimizer import DEFAULT_APPLIANCES, Appliance, load_profile, optimize
from src.tariff import daily_cost, hourly_rates, percent_saving

APPS = [Appliance(*a) for a in DEFAULT_APPLIANCES]
R = hourly_rates()


def fake(fc_val, act_val, bad_days=()):
    def f(model, history, day):
        d = str(pd.Timestamp(day).date())
        if d in bad_days:
            if bad_days[d] == "raise":
                raise RuntimeError("boom")
            return None, None
        return pd.Series(np.full(24, fc_val)), pd.Series(np.full(24, act_val))
    return f


def test_appliance_costs_match_manual_calculation(monkeypatch):
    monkeypatch.setattr(ev, "forecast_for_day", fake(1.0, 1.5))
    df = ev.evaluate(None, None, pd.date_range("2010-01-01", periods=2), limit_kw=20)

    usual = load_profile(APPS, [a.preferred_start for a in APPS])
    rows, _, _ = optimize(APPS, R)
    optimized = load_profile(APPS, [r["optimal_start"] for r in rows])
    before, after = daily_cost(usual, R), daily_cost(optimized, R)

    assert np.allclose(df.appliance_cost_before, before)
    assert np.allclose(df.appliance_cost_after, after)
    assert np.allclose(df.appliance_saving, before - after)
    assert np.allclose(df.appliance_saving_pct, percent_saving(before, after))
    assert np.allclose(df.forecast_mae, 0.5)
    assert not df.household_limit_check_available.any()


def test_forecast_and_actual_meter_values_do_not_change_appliance_costs(monkeypatch):
    days = pd.date_range("2010-01-01", periods=1)

    monkeypatch.setattr(ev, "forecast_for_day", fake(0.0, 10.0))
    a = ev.evaluate(None, None, days, limit_kw=6)

    monkeypatch.setattr(ev, "forecast_for_day", fake(20.0, 30.0))
    b = ev.evaluate(None, None, days, limit_kw=6)

    for col in ("appliance_cost_before", "appliance_cost_after", "appliance_saving",
                "appliance_saving_pct"):
        assert a[col].iloc[0] == pytest.approx(b[col].iloc[0])

    assert a.forecast_mae.iloc[0] == pytest.approx(10.0)
    assert b.forecast_mae.iloc[0] == pytest.approx(10.0)
    assert not a.household_limit_check_available.iloc[0]


def test_failed_days_are_reported_not_hidden(monkeypatch):
    monkeypatch.setattr(
        ev, "forecast_for_day",
        fake(1.0, 1.0, {"2010-01-02": "raise", "2010-01-03": "none"}),
    )
    df = ev.evaluate(None, None, pd.date_range("2010-01-01", periods=4), limit_kw=6)
    assert len(df) == 2 and df.attrs["days_requested"] == 4
    skipped = dict(df.attrs["skipped_days"])
    assert set(skipped) == {"2010-01-02", "2010-01-03"}
    assert "boom" in skipped["2010-01-02"]


def test_all_days_failed_gives_empty_frame(monkeypatch):
    monkeypatch.setattr(
        ev, "forecast_for_day",
        fake(1.0, 1.0, {"2010-01-01": "none"}),
    )
    df = ev.evaluate(None, None, pd.date_range("2010-01-01", periods=1), limit_kw=6)
    assert df.empty and len(df.attrs["skipped_days"]) == 1


def test_limit_does_not_claim_household_compliance(monkeypatch):
    monkeypatch.setattr(ev, "forecast_for_day", fake(1.0, 3.0))
    df = ev.evaluate(None, None, pd.date_range("2010-01-01", periods=1), limit_kw=2)
    assert not df.household_limit_check_available.iloc[0]
    assert df.appliance_saving.iloc[0] >= 0
    assert df.forecast_mae.iloc[0] == pytest.approx(2.0)
