"""Optimizer tests. Synthetic inputs check logic only; they are not project results."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from src.optimizer import NOTE_LIMIT, NOTE_WINDOW, Appliance, load_profile, optimize
from src.tariff import hourly_rates

R = hourly_rates()


def starts(rows):
    return [r["optimal_start"] for r in rows]


def test_manual_single_appliance():
    # 2 kW x 2 h. Usual 18:00 -> 2*(0.25+0.25)=1.0. Cheapest off-peak blocks cost 2*(0.10+0.10)=0.4
    rows, before, after = optimize([Appliance("a", 2.0, 2, 18)])
    assert before == pytest.approx(1.0) and after == pytest.approx(0.4)
    assert rows[0]["optimal_start"] == 5            # off-peak start closest to the usual hour
    assert rows[0]["saving"] == pytest.approx(0.6) and rows[0]["note"] == ""


def test_duration_respected_in_profile():
    a = [Appliance("a", 2.0, 3, 10)]
    p = load_profile(a, [4])
    assert p.sum() == pytest.approx(6.0) and (p[4:7] == 2.0).all() and p[7] == 0 and p[3] == 0


def test_window_respected():
    a = Appliance("a", 1.0, 2, 20, earliest=8, latest_end=12)
    rows, _, _ = optimize([a])
    assert 8 <= rows[0]["optimal_start"] <= 12 - 2
    assert rows[0]["optimal_start"] == 10           # all 0.15 -> tie broken towards usual hour


def test_window_too_short_reported():
    a = Appliance("a", 1.0, 3, 10, earliest=10, latest_end=11)
    rows, _, _ = optimize([a])
    assert rows[0]["note"] == NOTE_WINDOW and rows[0]["optimal_start"] == 10


def test_window_too_short_load_counts_for_others():
    big = Appliance("big", 5.0, 3, 10, earliest=10, latest_end=11)
    b = Appliance("b", 3.0, 2, 10, earliest=10, latest_end=12)
    rows, _, _ = optimize([big, b], limit_kw=6)
    notes = {r["appliance"]: r["note"] for r in rows}
    assert notes["big"] == NOTE_WINDOW and notes["b"] == NOTE_LIMIT     # 5 + 3 > 6 is flagged, not hidden


def test_limit_respected_and_overlap_handled():
    apps = [Appliance("a", 3.0, 2, 18), Appliance("b", 3.0, 2, 18)]
    rows, _, _ = optimize(apps, limit_kw=4)
    prof = load_profile(apps, starts(rows))
    assert prof.max() <= 4 + 1e-9 and all(r["note"] == "" for r in rows)
    assert abs(rows[0]["optimal_start"] - rows[1]["optimal_start"]) >= 2   # no overlap possible under 4 kW


def test_overlap_allowed_when_limit_permits():
    apps = [Appliance("a", 1.0, 2, 18), Appliance("b", 1.0, 2, 18)]
    rows, _, _ = optimize(apps, limit_kw=2)
    assert load_profile(apps, starts(rows)).max() == pytest.approx(2.0)


def test_base_load_counts_towards_limit():
    base = np.full(24, 5.0)
    base[0:4] = 0.0
    rows, _, _ = optimize([Appliance("a", 2.0, 2, 18)], base_load=base, limit_kw=6)
    assert 0 <= rows[0]["optimal_start"] <= 2 and rows[0]["note"] == ""


def test_impossible_limit_is_flagged():
    rows, _, _ = optimize([Appliance("a", 3.0, 2, 18)], limit_kw=2)
    assert rows[0]["note"] == NOTE_LIMIT
    rows, _, _ = optimize([Appliance("a", 2.0, 2, 18)], base_load=np.full(24, 5.0), limit_kw=6)
    assert rows[0]["note"] == NOTE_LIMIT


def test_chosen_start_is_cheapest_feasible():
    a = Appliance("a", 2.0, 2, 18)
    base = np.zeros(24)
    base[0:7] = 9.0                      # off-peak hours blocked by limit
    _, _, after = optimize([a], base_load=base, limit_kw=10)
    best = min(float(R[s:s + 2].sum() * 2) for s in range(23) if (base[s:s + 2] + 2 <= 10).all())
    assert after == pytest.approx(best)


def test_empty_list():
    assert optimize([]) == ([], 0.0, 0.0)
    assert load_profile([], []).sum() == 0


def test_inputs_not_mutated():
    base = np.ones(24)
    apps = [Appliance("a", 1.0, 2, 18)]
    optimize(apps, base_load=base, limit_kw=6)
    assert (base == 1).all() and apps[0].preferred_start == 18


@pytest.mark.parametrize("bad", [
    Appliance("x", -1.0, 2, 5), Appliance("x", 0.0, 2, 5), Appliance("x", float("nan"), 2, 5),
    Appliance("x", 1.0, 0, 5), Appliance("x", 1.0, 2.5, 5), Appliance("x", 1.0, 3, 23),
    Appliance("x", 1.0, 2, -1), Appliance("x", 1.0, 2, 5, earliest=10, latest_end=10),
    Appliance("x", 1.0, 2, 5, earliest=0, latest_end=25),
])
def test_invalid_appliances_rejected(bad):
    with pytest.raises(ValueError):
        optimize([bad])


def test_invalid_other_inputs():
    a = [Appliance("x", 1.0, 2, 5)]
    with pytest.raises(TypeError):
        optimize([("x", 1.0, 2, 5)])
    with pytest.raises(ValueError):
        optimize(a, base_load=[1] * 5)
    with pytest.raises(ValueError):
        optimize(a, base_load=[float("nan")] * 24)
    with pytest.raises(ValueError):
        optimize(a, limit_kw=0)
    with pytest.raises(ValueError):
        optimize(a, rates=[0.1] * 23)


def test_row_format_unchanged():
    rows, _, _ = optimize([Appliance("a", 1.0, 2, 18)])
    assert set(rows[0]) == {"appliance", "power_kw", "duration_h", "preferred_start", "optimal_start",
                            "cost_before", "cost_after", "saving", "note"}
