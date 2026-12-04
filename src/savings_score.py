"""Energy Savings Score (0-100), based on appliance scheduling outcomes.

The score measures estimated appliance tariff savings and scheduling success.
It does not measure household bill savings or whole-house power-limit compliance.

Formula:
    score = 100 * ((2/3 * capture) + (1/3 * scheduled))

    capture:
        Actual simulated appliance-cost saving / maximum possible saving.
        Maximum possible saving assumes each appliance runs in its cheapest
        available slot inside its allowed window.
        If no saving is possible, capture = 1.

    scheduled:
        Successfully scheduled appliances / total appliances.

If any appliance cannot be scheduled, the score is capped at 60.

The forecast is checked for availability/status, but it is not used to infer
appliance consumption. actual_load and limit_kw remain accepted for API
compatibility and do not affect the score.
"""
import numpy as np

from src import intel_common as ic
from src.tariff import hourly_rates

W_CAPTURE, W_SCHEDULED = 2 / 3, 1 / 3
CAP_INFEASIBLE = 60.0
FORMULA = "100*((2/3*capture) + (1/3*scheduled)); capped at 60 if any appliance is unscheduled"


def interpret(score):
    return "excellent" if score >= 80 else "good" if score >= 60 else "fair" if score >= 40 else "poor"


def compute_savings_score(
    forecast, source, appliances, rows, rates=None, limit_kw=None, actual_load=None
):
    rates = hourly_rates() if rates is None else np.asarray(rates, dtype=float)
    status, reason, _ = ic.check_forecast(forecast, source)

    out = {
        "status": status,
        "status_reason": reason,
        "label": ic.LABELS[status],
        "score": None,
        "formula": FORMULA,
        "range": [0, 100],
        "basis": "appliance_tariff_simulation",
        "limit_check_available": False,
        "feasible": None,
        "cap_applied": False,
        "interpretation": None,
        "components": None,
    }

    if status == ic.STATUS_UNAVAILABLE or not appliances:
        if status != ic.STATUS_UNAVAILABLE:
            out["status_reason"] = "no appliances to score"
        return ic.jsonable(out)

    if len(rows) != len(appliances):
        raise ValueError("rows must be the optimizer results for the supplied appliances")

    saved = possible = 0.0
    for appliance, row in zip(appliances, rows):
        best = ic.cheapest_unconstrained(rates, appliance)
        usual = ic.appliance_cost(rates, appliance, row["preferred_start"])
        optimized = ic.appliance_cost(rates, appliance, row["optimal_start"])

        saved += usual - optimized
        if best is not None:
            possible += max(usual - best, 0.0)

    capture = 1.0 if possible <= ic.TOL else float(
        np.clip(saved / possible, 0.0, 1.0)
    )

    n_bad = sum(1 for row in rows if row["note"])
    scheduled = (len(appliances) - n_bad) / len(appliances)

    score = 100 * (W_CAPTURE * capture + W_SCHEDULED * scheduled)
    feasible = n_bad == 0

    if not feasible and score > CAP_INFEASIBLE:
        score = CAP_INFEASIBLE
        out["cap_applied"] = True

    out.update({
        "score": float(score),
        "feasible": feasible,
        "interpretation": interpret(score),
        "components": {
            "capture": capture,
            "scheduled": scheduled,
            "appliance_saving": saved,
            "max_possible_appliance_saving": possible,
            "appliances_not_scheduled": n_bad,
        },
    })

    return ic.jsonable(out)
