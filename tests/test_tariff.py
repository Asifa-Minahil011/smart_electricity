"""Tariff tests with hand-calculated costs."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from src.tariff import TARIFF, daily_cost, hourly_rates, percent_saving, rate_tiers


def test_all_24_hours_and_boundaries():
    r = hourly_rates()
    assert r.shape == (24,) and (r > 0).all()
    assert r[0] == 0.10 and r[6] == 0.10          # off-peak 00-07
    assert r[7] == 0.15 and r[17] == 0.15         # standard 07-18
    assert r[18] == 0.25 and r[21] == 0.25        # peak 18-22
    assert r[22] == 0.15 and r[23] == 0.15        # standard 22-24
    assert rate_tiers(r)[6] == "off-peak" and rate_tiers(r)[18] == "peak" and rate_tiers(r)[7] == "standard"


def test_manual_costs():
    # 1 kW all day: 7*0.10 + 11*0.15 + 4*0.25 + 2*0.15 = 3.65
    assert daily_cost(np.ones(24)) == pytest.approx(3.65)
    p = np.zeros(24)
    p[18], p[19] = 2.0, 2.0                       # 2 kW for two peak hours = 4 kWh * 0.25
    assert daily_cost(p) == pytest.approx(1.0)
    p = np.zeros(24)
    p[3] = 1.5                                    # 1.5 kWh off-peak
    assert daily_cost(p) == pytest.approx(0.15)
    assert daily_cost(np.zeros(24)) == 0.0


def test_invalid_tariffs_rejected():
    for bad in ([(0, 7, .1), (8, 24, .2)],                 # gap at 7
                [(0, 12, .1), (6, 24, .2)],                # overlap
                [(0, 24, -1.0)], [(0, 25, .1)], [(5, 5, .1)],
                [(0, 24, float("nan"))], [(0, 24)]):
        with pytest.raises(ValueError):
            hourly_rates(bad)
    assert hourly_rates(TARIFF).shape == (24,)


def test_invalid_profiles_rejected():
    with pytest.raises(ValueError):
        daily_cost(np.ones(25))
    with pytest.raises(ValueError):
        daily_cost(np.full(24, np.nan))
    with pytest.raises(ValueError):
        daily_cost(np.ones(24), rates=np.ones(23))


def test_percent_saving_edge_cases():
    assert percent_saving(10, 7.5) == pytest.approx(25.0)
    assert percent_saving(0, 0) == 0.0 and percent_saving(0, 3) == 0.0
    assert percent_saving(10, 12) == pytest.approx(-20.0)
    assert percent_saving(10, 10) == 0.0


def test_flat_tariff_tiers():
    assert set(rate_tiers(np.full(24, 0.2))) == {"standard"}
