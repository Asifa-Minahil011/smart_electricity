"""Energy Waste Detective: transparent rules that flag POTENTIAL inefficiencies.

Standalone (no Streamlit):

    result = detect_energy_waste(forecast, source, appliances, rows, rates=None, limit_kw=None)

Inputs are the same as smart_advisor.build_advice (rows = first value returned by optimize()).

Important limitation: the project only has household-level historical consumption. Per-appliance
consumption is NOT measured. Findings come from the appliance settings the user entered, the tariff
and the forecast, so every finding is a *potential* inefficiency inferred from the schedule.

Returns a JSON-friendly dict:
    status / status_reason / label      same meaning as smart_advisor
    findings    list of {key, title, severity ("high"|"medium"|"low"), kind ("potential inefficiency"),
                         basis, explanation, evidence, suggested_action, appliances, illustrative}
    summary     {appliance_cost_usual, appliance_cost_optimized, potential_saving, potential_saving_pct, n_findings}
                (the total usual-vs-optimized difference is reported here, not as a separate finding,
                 to avoid duplicating the per-appliance findings)
    limitations list[str]
One finding per underlying issue: keys are unique.

Rules (all thresholds are constants below):
  usual_expensive_<name>   usual run costs more than the optimized slot (severity by % of that appliance's cost)
  limit_forced_<name>      optimized slot is dearer than the cheapest slot only because of the power limit
  limit_unverifiable       household limit cannot be checked without measured base load
  window_too_short_<name>  appliance cannot fit its allowed window
  overlap_usual            two or more appliances run in the same hours on the usual schedule
"""
import numpy as np

from src import intel_common as ic
from src.optimizer import NOTE_WINDOW
from src.tariff import CURRENCY, hourly_rates, percent_saving

BASIS = ("Inferred from the entered appliance settings, the tariff and the forecast; "
         "individual appliance consumption is not measured.")
LIMITATIONS = [
    "Historical data is household-level only: findings are potential inefficiencies, not measured appliance waste.",
    "Costs use the assumed tariff; real bills may differ.",
]


def detect_energy_waste(forecast, source, appliances, rows, rates=None, limit_kw=None):
    rates = hourly_rates() if rates is None else np.asarray(rates, dtype=float)
    status, reason, fc = ic.check_forecast(forecast, source)
    out = {"status": status, "status_reason": reason, "label": ic.LABELS[status],
           "findings": [], "summary": None, "limitations": list(LIMITATIONS)}
    if status == ic.STATUS_UNAVAILABLE or not appliances:
        return ic.jsonable(out)
    illus = status == ic.STATUS_ILLUSTRATIVE
    c = ic.build_context(fc, appliances, rows, rates, limit_kw)
    found = out["findings"]

    def add(key, title, severity, explanation, evidence, action, names=()):
        found.append({"key": key, "title": title, "severity": severity, "kind": "potential inefficiency",
                      "basis": BASIS, "explanation": ("[Illustrative] " if illus else "") + explanation,
                      "evidence": evidence, "suggested_action": action, "appliances": list(names),
                      "illustrative": illus})

    tot_u = tot_o = 0.0
    for a, r in zip(appliances, rows):
        d = a.duration_h
        if r["note"] == NOTE_WINDOW:
            add(f"window_too_short_{a.name}", f"{a.name}: allowed window too short", "high",
                f"{a.name} runs {d} h but is only allowed {a.latest_end - a.earliest} h, so it cannot be scheduled.",
                {"duration_h": d, "window_h": a.latest_end - a.earliest},
                "Widen the allowed window or shorten the run.", [a.name])
            continue
        usual = ic.appliance_cost(rates, a, r["preferred_start"])
        opt = ic.appliance_cost(rates, a, r["optimal_start"])
        tot_u += usual
        tot_o += opt
        if usual - opt > ic.TOL:
            pct = percent_saving(usual, opt)
            sev = "high" if pct >= ic.SAVING_HIGH_PCT else "medium" if pct >= ic.SAVING_MED_PCT else "low"
            add(f"usual_expensive_{a.name}", f"{a.name} runs in costlier hours than necessary", sev,
                f"Running {a.name} at {ic.hour_label(r['preferred_start'])} costs {CURRENCY}{usual:.2f}; "
                f"{ic.hour_label(r['optimal_start'])} would cost {CURRENCY}{opt:.2f}.",
                {"usual_start": r["preferred_start"], "optimized_start": r["optimal_start"],
                 "usual_cost": usual, "optimized_cost": opt, "extra_cost": usual - opt, "extra_cost_pct": pct},
                f"Start {a.name} at {ic.hour_label(r['optimal_start'])} instead.", [a.name])
        best = ic.cheapest_unconstrained(rates, a)
        if best is not None and opt - best > ic.TOL:
            add(f"costlier_slot_{a.name}", f"{a.name} is not in its cheapest available slot", "low",
                f"The selected slot costs {CURRENCY}{opt:.2f}; the cheapest available slot costs "
                f"{CURRENCY}{best:.2f}.", {"cheapest_cost": best, "chosen_cost": opt,
                "extra_cost": opt - best}, "Review the appliance time window and tariff.", [a.name])

    if limit_kw is not None:
        add(
            "limit_unverifiable",
            "Household power limit cannot be verified",
            "low",
            "The forecast represents total household consumption and appliance-level readings are unavailable. "
            "Whole-house limit exceedance cannot be determined.",
            {"limit_kw": limit_kw, "limit_check_available": False},
            "Use a separately measured non-flexible base load to assess household limit compliance.",
        )

    stacked = [h for h in range(24) if sum(1 for a, r in zip(appliances, rows)
               if r["preferred_start"] <= h < r["preferred_start"] + a.duration_h) >= 2]
    if stacked:
        peak_h = int(c["usual_app"].argmax())
        names = sorted({a.name for a, r in zip(appliances, rows) for h in stacked
                        if r["preferred_start"] <= h < r["preferred_start"] + a.duration_h})
        add("overlap_usual", "Appliances overlap on the usual schedule", "medium" if peak_h in stacked else "low",
            f"{', '.join(names)} run together at {ic.hour_ranges(stacked)}, adding up to "
            f"{float(c['usual_app'][stacked].max()):.2f} kW of appliance load.",
            {"overlap_hours": stacked, "max_appliance_kw": float(c["usual_app"][stacked].max()),
             "peak_appliance_hour": peak_h, "overlap_contains_appliance_peak": peak_h in stacked},
            "Stagger these appliances so they do not run at the same time.", names)

    order = {"high": 0, "medium": 1, "low": 2}
    found.sort(key=lambda f: order[f["severity"]])
    out["summary"] = {"currency": CURRENCY, "appliance_cost_usual": tot_u, "appliance_cost_optimized": tot_o,
                      "potential_saving": tot_u - tot_o, "potential_saving_pct": percent_saving(tot_u, tot_o),
                      "n_findings": len(found)}
    return ic.jsonable(out)
