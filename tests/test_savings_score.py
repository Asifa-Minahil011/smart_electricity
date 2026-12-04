"""Energy Savings Score tests (synthetic inputs; logic only)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from src.optimizer import Appliance, optimize
from src.savings_score import compute_savings_score

FC = np.full(24, 1.0)


def score(apps, fc=FC, source="model", limit=None, actual=None):
    rows, _, _ = optimize(apps)
    return compute_savings_score(
        fc, source, apps, rows, limit_kw=limit, actual_load=actual
    )


def test_perfect_schedule_scores_100():
    r = score([Appliance("W", 2.0, 2, 18)], limit=6.0)
    assert r["score"] == pytest.approx(100.0)
    assert r["feasible"] and not r["cap_applied"]
    assert r["components"]["appliance_saving"] == pytest.approx(0.6)
    assert r["interpretation"] == "excellent"


def test_already_cheapest_is_not_penalised():
    assert score([Appliance("W", 1.0, 2, 5)])["score"] == pytest.approx(100.0)


def test_limit_and_actual_load_do_not_affect_appliance_score():
    apps = [Appliance("W", 2.0, 2, 18)]
    normal = score(apps)
    high_limit = score(apps, limit=100.0)
    low_limit = score(apps, limit=0.1)
    actual = score(apps, actual=np.full(24, 100.0))

    assert normal["score"] == pytest.approx(high_limit["score"])
    assert normal["score"] == pytest.approx(low_limit["score"])
    assert normal["score"] == pytest.approx(actual["score"])
    assert actual["basis"] == "appliance_tariff_simulation"
    assert actual["limit_check_available"] is False


def test_infeasible_window_is_capped():
    apps = [Appliance("Big", 3.0, 2, 18, earliest=10, latest_end=11)]
    r = score(apps)
    assert not r["feasible"]
    assert r["cap_applied"]
    assert r["score"] <= 60.0
    assert r["components"]["appliances_not_scheduled"] == 1


def test_dummy_unavailable_empty():
    assert score([Appliance("W", 2.0, 2, 18)], source="dummy")["status"] == "illustrative"

    rows, _, _ = optimize([Appliance("W", 2.0, 2, 18)])
    r = compute_savings_score(None, "model", [Appliance("W", 2.0, 2, 18)], rows)
    assert r["score"] is None and r["status"] == "unavailable"
    assert score([])["score"] is None


def test_score_in_range_and_deterministic():
    apps = [Appliance("W", 2.0, 2, 18), Appliance("X", 1.0, 3, 19)]
    a = score(apps, limit=4.0)
    b = score(apps, limit=4.0)
    assert 0 <= a["score"] <= 100
    assert a == b
