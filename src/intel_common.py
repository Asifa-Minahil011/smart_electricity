"""Shared helpers for the intelligence modules (smart_advisor, energy_waste, what_if, savings_score).
Pure logic: no Streamlit, no model training code."""
import json

import numpy as np

from src.optimizer import load_profile
from src.tariff import daily_cost, percent_saving, rate_tiers

STATUS_OK = "ok"
STATUS_ILLUSTRATIVE = "illustrative"
STATUS_UNAVAILABLE = "unavailable"
LABELS = {
    STATUS_OK: "Estimate based on the trained model's forecast and the assumed tariff. Not a guaranteed saving.",
    STATUS_ILLUSTRATIVE: "ILLUSTRATIVE ONLY: the forecast is a dummy placeholder, not a trained-model prediction.",
    STATUS_UNAVAILABLE: "Unavailable: no valid forecast.",
}
TOL = 1e-9
SAVING_HIGH_PCT = 30.0     # appliance-cost reduction (%) that counts as high priority
SAVING_MED_PCT = 10.0      # ... medium priority; below this = low


def check_forecast(forecast, source):
    """Return (status, reason, forecast_array). source must be 'model' (genuine) or 'dummy'."""
    if forecast is None:
        return STATUS_UNAVAILABLE, "no forecast was supplied", None
    try:
        arr = np.asarray(forecast, dtype=float)
    except (TypeError, ValueError):
        return STATUS_UNAVAILABLE, "forecast is not numeric", None
    if arr.shape != (24,) or not np.isfinite(arr).all():
        return STATUS_UNAVAILABLE, "forecast must be 24 finite hourly kW values", None
    if source == "model":
        return STATUS_OK, None, arr
    if source == "dummy":
        return STATUS_ILLUSTRATIVE, "dummy forecast (trained model or data unavailable)", arr
    return STATUS_UNAVAILABLE, f"unknown forecast source: {source!r}", None


def hour_label(h):
    return f"{int(h):02d}:00"


def hour_ranges(hours):
    """[18, 19, 20, 21] -> '18:00-22:00'. Several runs are joined with ', '."""
    hours, out = sorted({int(h) for h in hours}), []
    i = 0
    while i < len(hours):
        j = i
        while j + 1 < len(hours) and hours[j + 1] == hours[j] + 1:
            j += 1
        out.append(f"{hour_label(hours[i])}-{hour_label(hours[j] + 1)}")
        i = j + 1
    return ", ".join(out)


def mean_rate(rates, start, duration):
    return float(np.asarray(rates)[start:start + duration].mean())


def block_cost(rates, start, duration, power):
    return float(np.asarray(rates)[start:start + duration].sum() * power)


def cheapest_unconstrained(rates, a):
    """Lowest possible block cost for appliance a inside its window ignoring the power limit, or None."""
    starts = range(a.earliest, a.latest_end - a.duration_h + 1)
    return min((block_cost(rates, s, a.duration_h, a.power_kw) for s in starts), default=None)


def appliance_cost(rates, a, start):
    return block_cost(rates, start, a.duration_h, a.power_kw)


def estimated_base_load(household_load, appliances):
    """Do not infer appliance-excluded base load from total household data."""
    raise ValueError(
        "Cannot estimate non-flexible base load from total household consumption."
    )


def build_context(forecast_arr, appliances, rows, rates, limit_kw):
    """Calculate estimated appliance-only costs; do not infer whole-house load."""
    if len(rows) != len(appliances):
        raise ValueError("rows must be the result of optimize() for the same appliance list")

    forecast = np.asarray(forecast_arr, dtype=float)
    if forecast.shape != (24,) or not np.isfinite(forecast).all():
        raise ValueError("forecast must be 24 finite hourly kW values")

    rates = np.asarray(rates, dtype=float)
    usual_app = load_profile(appliances, [r["preferred_start"] for r in rows])
    opt_app = load_profile(appliances, [r["optimal_start"] for r in rows])

    before = daily_cost(usual_app, rates)
    after = daily_cost(opt_app, rates)

    return {
        "rates": rates,
        "tiers": rate_tiers(rates),
        "forecast": forecast,
        "limit_kw": limit_kw,
        "limit_check_available": False,
        "usual_app": usual_app,
        "opt_app": opt_app,
        "usual_appliance_load": usual_app,
        "optimized_appliance_load": opt_app,
        # Temporary compatibility aliases; these are appliance-only, NOT household load.
        "usual_load": usual_app,
        "opt_load": opt_app,
        "cost_before": before,
        "cost_after": after,
        "saving": before - after,
        "saving_pct": percent_saving(before, after),
    }


def hours_over(load, limit_kw):
    if limit_kw is None:
        return []
    return [int(h) for h in np.flatnonzero(np.asarray(load) > limit_kw + TOL)]


def jsonable(obj):
    """Round-trip through JSON so outputs contain only plain Python types."""
    def default(o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(f"not serialisable: {type(o).__name__}")
    return json.loads(json.dumps(obj, default=default))
