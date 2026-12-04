"""Smart Energy Advisor: plain-language recommendations computed from the real optimizer results.

Standalone (no Streamlit). Call:

    advice = build_advice(forecast, source, appliances, rows, rates=None, limit_kw=None, evaluation=None)

forecast    24 hourly kW values representing TOTAL household consumption
source      "model" (trained model) or "dummy" (placeholder); anything else -> unavailable
appliances  list[Appliance] given to optimize()
rows        optimizer rows; optimize appliance profiles without household base load
rates       24 prices (default: tariff.hourly_rates())
limit_kw    household power limit or None
evaluation  optional DataFrame from evaluate_savings.evaluate() (historical backtest, actual load)

Returns a JSON-friendly dict:
    status            "ok" | "illustrative" | "unavailable"
    status_reason     why it is illustrative/unavailable (else None)
    label             one sentence the UI should show next to the advice
    summary           numbers (costs, saving, peaks, limit) or None
    recommendations   list of {id, title, priority, message, evidence, appliances, illustrative}
    caveats           list[str]
Every recommendation is derived from the supplied numbers; nothing is random or generic.
"""
import numpy as np

from src import intel_common as ic
from src.optimizer import NOTE_WINDOW
from src.tariff import CURRENCY, hourly_rates, percent_saving

NEAR_LIMIT_FRACTION = 0.9
_PRIORITY = {"high": 0, "medium": 1, "low": 2, "info": 3}
CAVEATS = [
    "Savings are estimates under the assumed tariff and are not guaranteed real-world savings.",
    "Savings are estimated appliance costs only, not reductions in the total household electricity bill.",
    "Household power-limit compliance cannot be verified without a separately measured non-flexible base load.",
]


def _money(x):
    return f"{CURRENCY}{x:.2f}"


def _priority_from_pct(p):
    return "high" if p >= ic.SAVING_HIGH_PCT else "medium" if p >= ic.SAVING_MED_PCT else "low"


def build_advice(forecast, source, appliances, rows, rates=None, limit_kw=None, evaluation=None):
    rates = hourly_rates() if rates is None else np.asarray(rates, dtype=float)
    status, reason, fc = ic.check_forecast(forecast, source)
    out = {"status": status, "status_reason": reason, "forecast_source": source, "label": ic.LABELS[status],
           "summary": None, "recommendations": [], "caveats": list(CAVEATS)}
    if status == ic.STATUS_UNAVAILABLE:
        return ic.jsonable(out)
    illustrative = status == ic.STATUS_ILLUSTRATIVE
    if illustrative:
        out["caveats"].append("Dummy forecast: do not present these numbers as model-based results.")
    recs = out["recommendations"]

    def add(rid, title, priority, message, evidence, names=()):
        recs.append({"id": rid, "title": title, "priority": priority,
                     "message": ("[Illustrative] " if illustrative else "") + message,
                     "evidence": evidence, "appliances": list(names), "illustrative": illustrative})

    if not appliances:
        add("no_appliances", "No appliances selected", "info",
            "Select at least one flexible appliance to get scheduling advice.", {})
        return ic.jsonable(out)

    c = ic.build_context(fc, appliances, rows, rates, limit_kw)
    tiers = c["tiers"]
    out["summary"] = {
        "currency": CURRENCY, "cost_before": c["cost_before"], "cost_after": c["cost_after"],
        "saving": c["saving"], "saving_pct": c["saving_pct"],
        "limit_kw": limit_kw, "limit_check_available": False,
        "forecast_energy_kwh": float(fc.sum()),
        "basis": "simulated appliance-only costs under the assumed tariff"}

    # 1. appliances that cannot be scheduled
    for a, r in zip(appliances, rows):
        if r["note"] == NOTE_WINDOW:
            add(f"unscheduled_window_{a.name}", f"{a.name} cannot fit its window", "high",
                f"{a.name} needs {a.duration_h} h but its allowed window is only "
                f"{a.latest_end - a.earliest} h ({ic.hour_label(a.earliest)}-{ic.hour_label(a.latest_end)}). "
                f"It is shown at its usual time and was not optimized. Widen the window or shorten the run.",
                {"duration_h": a.duration_h, "window_h": a.latest_end - a.earliest}, [a.name])

    # 2. shift recommendations
    kept = []
    for a, r in zip(appliances, rows):
        if r["note"]:
            continue
        before = ic.appliance_cost(rates, a, r["preferred_start"])
        after = ic.appliance_cost(rates, a, r["optimal_start"])
        if r["optimal_start"] == r["preferred_start"] or before - after <= ic.TOL:
            kept.append(a.name)
            continue
        pct = percent_saving(before, after)
        d = a.duration_h
        add(f"shift_{a.name}", f"Move {a.name} to {ic.hour_label(r['optimal_start'])}", _priority_from_pct(pct),
            f"Run {a.name} at {ic.hour_label(r['optimal_start'])}-{ic.hour_label(r['optimal_start'] + d)} instead of "
            f"{ic.hour_label(r['preferred_start'])}-{ic.hour_label(r['preferred_start'] + d)}: estimated saving "
            f"{_money(before - after)} per day (average rate {ic.mean_rate(rates, r['preferred_start'], d):.3f} -> "
            f"{ic.mean_rate(rates, r['optimal_start'], d):.3f} {CURRENCY}/kWh).",
            {"from_start": r["preferred_start"], "to_start": r["optimal_start"], "energy_kwh": a.power_kw * d,
             "cost_before": before, "cost_after": after, "saving": before - after, "saving_pct": pct}, [a.name])
    if kept:
        add("already_best", "Already at the cheapest feasible time", "info",
            f"{', '.join(kept)} already run at the cheapest feasible start, so no move is needed.", {}, kept)

    # 3. expensive hours
    if "peak" in tiers:
        ph = [h for h, t in enumerate(tiers) if t == "peak"]
        lo = float(rates.min())
        names_usual = [a.name for a, r in zip(appliances, rows)
                       if any(r["preferred_start"] <= h < r["preferred_start"] + a.duration_h for h in ph)]
        hrs_u = sum(1 for a, r in zip(appliances, rows) for h in ph
                    if r["preferred_start"] <= h < r["preferred_start"] + a.duration_h)
        hrs_o = sum(1 for a, r in zip(appliances, rows) for h in ph
                    if r["optimal_start"] <= h < r["optimal_start"] + a.duration_h)
        add("expensive_hours", f"Peak hours: {ic.hour_ranges(ph)}", "info",
            f"The most expensive hours are {ic.hour_ranges(ph)} at {_money(float(rates[ph[0]]))}/kWh "
            f"(cheapest hours cost {_money(lo)}/kWh). Appliance-hours in peak: {hrs_u} on the usual schedule, "
            f"{hrs_o} after optimization.",
            {"peak_hours": ph, "peak_rate": float(rates[ph[0]]), "lowest_rate": lo,
             "appliance_hours_in_peak_usual": hrs_u, "appliance_hours_in_peak_optimized": hrs_o,
             "mean_forecast_kw_in_peak": float(fc[ph].mean())}, names_usual)

    # 4. total saving
    s = out["summary"]
    if s["saving"] > ic.TOL:
        add("total_saving", "Optimized schedule lowers estimated appliance cost", "info",
            f"Following the optimized schedule lowers the estimated daily cost from {_money(s['cost_before'])} to "
            f"{_money(s['cost_after'])}: saving {_money(s['saving'])} ({s['saving_pct']:.1f}% of the estimated appliance cost).",
            {k: s[k] for k in ("cost_before", "cost_after", "saving", "saving_pct")})
    else:
        add("total_saving", "No estimated appliance-cost saving", "info",
            "The optimized schedule does not reduce the estimated daily cost under this tariff and these constraints.",
            {k: s[k] for k in ("cost_before", "cost_after", "saving")})

    # 5. household power limit cannot be checked without a measured base load
    if limit_kw is not None:
        add(
            "limit_unverifiable",
            "Household power limit cannot be verified",
            "info",
            "The forecast is total household consumption and individual appliance use is not measured. "
            "This advisor can optimize appliance schedules, but cannot verify whole-house limit compliance.",
            {"limit_kw": limit_kw, "limit_check_available": False},
        )

    # 6. historical backtest (actual load), if provided
    need = {"appliance_saving", "appliance_saving_pct", "appliance_cost_before"}
    if evaluation is not None and len(evaluation) and need.issubset(evaluation.columns):
        skipped = len(getattr(evaluation, "attrs", {}).get("skipped_days", []))
        add("historical_check", "Historical check on past days", "info",
            f"On {len(evaluation)} past days, simulated appliance scheduling saved "
            f"{_money(float(evaluation['appliance_saving'].mean()))} per day on average "
            f"({float(evaluation['appliance_saving_pct'].mean()):.1f}%). This is an estimate, not measured household savings."
            + (f" {skipped} requested days could not be evaluated." if skipped else ""),
            {"days": len(evaluation), "mean_appliance_saving": float(evaluation["appliance_saving"].mean()),
             "mean_appliance_saving_pct": float(evaluation["appliance_saving_pct"].mean()),
             "days_skipped": skipped})

    recs.sort(key=lambda r: _PRIORITY[r["priority"]])
    return ic.jsonable(out)
