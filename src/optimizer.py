"""Shift flexible appliances to the cheapest hours inside their allowed window,
without pushing total household load above an optional power limit."""
from dataclasses import dataclass

import numpy as np

from src.tariff import hourly_rates

NOTE_WINDOW = "window too short"      # appliance cannot fit inside its allowed window
NOTE_LIMIT = "limit exceeded"         # no feasible start keeps the load under limit_kw


@dataclass
class Appliance:
    name: str
    power_kw: float
    duration_h: int
    preferred_start: int      # when the user would normally run it
    earliest: int = 0         # allowed window [earliest, latest_end]
    latest_end: int = 24


def _block_cost(rates, start, duration, power):
    return float(rates[start:start + duration].sum() * power)


def _is_int(x):
    return isinstance(x, (int, np.integer)) and not isinstance(x, bool)


def validate_appliances(appliances):
    """Raise ValueError/TypeError for inputs that would silently give wrong schedules or costs."""
    for a in appliances:
        if not isinstance(a, Appliance):
            raise TypeError(f"expected Appliance, got {type(a).__name__}")
        if not (np.isfinite(a.power_kw) and a.power_kw > 0):
            raise ValueError(f"{a.name}: power_kw must be a positive number")
        if not (_is_int(a.duration_h) and 1 <= a.duration_h <= 24):
            raise ValueError(f"{a.name}: duration_h must be an integer from 1 to 24")
        if not (_is_int(a.earliest) and _is_int(a.latest_end) and 0 <= a.earliest < a.latest_end <= 24):
            raise ValueError(f"{a.name}: window must satisfy 0 <= earliest < latest_end <= 24")
        if not (_is_int(a.preferred_start) and 0 <= a.preferred_start and a.preferred_start + a.duration_h <= 24):
            raise ValueError(f"{a.name}: usual run (preferred_start + duration_h) must stay inside the day (0-24)")


def optimize(appliances, rates=None, base_load=None, limit_kw=None):
    """Greedy scheduler.

    base_load: 24 kW values already in the house (the forecast). limit_kw: max total kW per hour.
    Appliances are placed biggest-energy first; each takes the cheapest start hour that keeps
    every hour <= limit_kw. If no start fits, the one with the lowest peak is used and flagged.
    Returns (rows, baseline_cost, optimized_cost) for the appliances only.
    """
    validate_appliances(appliances)
    rates = hourly_rates() if rates is None else np.asarray(rates, dtype=float)
    if rates.shape != (24,) or not np.isfinite(rates).all():
        raise ValueError("rates must be 24 finite values")
    if limit_kw is not None and not (np.isfinite(limit_kw) and limit_kw > 0):
        raise ValueError("limit_kw must be None or a positive number")
    load = np.zeros(24) if base_load is None else np.array(base_load, dtype=float)
    if load.shape != (24,) or not np.isfinite(load).all():
        raise ValueError("base_load must be 24 finite hourly kW values")
    order = sorted(range(len(appliances)),
                   key=lambda i: -appliances[i].power_kw * appliances[i].duration_h)
    chosen, notes = {}, {}
    for i in order:
        a = appliances[i]
        d = a.duration_h
        starts = list(range(a.earliest, a.latest_end - d + 1))
        if not starts:
            # cannot be scheduled: reported at its usual time, and its load still counts for the others
            chosen[i], notes[i] = a.preferred_start, NOTE_WINDOW
            load[a.preferred_start:a.preferred_start + d] += a.power_kw
            continue
        ok = [s for s in starts
              if limit_kw is None or (load[s:s + d] + a.power_kw <= limit_kw + 1e-9).all()]
        if ok:
            best = min(ok, key=lambda s: (_block_cost(rates, s, d, a.power_kw), abs(s - a.preferred_start)))
            notes[i] = ""
        else:
            best = min(starts, key=lambda s: (load[s:s + d].max() + a.power_kw,
                                              _block_cost(rates, s, d, a.power_kw)))
            notes[i] = NOTE_LIMIT
        chosen[i] = best
        load[best:best + d] += a.power_kw

    rows, base_total, opt_total = [], 0.0, 0.0
    for i, a in enumerate(appliances):
        base = _block_cost(rates, a.preferred_start, a.duration_h, a.power_kw)
        opt = _block_cost(rates, chosen[i], a.duration_h, a.power_kw)
        rows.append({"appliance": a.name, "power_kw": a.power_kw, "duration_h": a.duration_h,
                     "preferred_start": a.preferred_start, "optimal_start": chosen[i],
                     "cost_before": round(base, 3), "cost_after": round(opt, 3),
                     "saving": round(base - opt, 3), "note": notes[i]})
        base_total += base
        opt_total += opt
    return rows, base_total, opt_total


def load_profile(appliances, starts):
    """24-value kW profile of the appliances given chosen start hours."""
    p = np.zeros(24)
    for a, s in zip(appliances, starts):
        p[s:s + a.duration_h] += a.power_kw
    return p
DEFAULT_APPLIANCES = [("Washing machine", 0.5, 2, 18), ("Dishwasher", 1.2, 2, 20), ("EV charger", 3.0, 4, 19)]
