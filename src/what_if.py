"""What-If Simulator: explore alternative scenarios with the EXISTING optimizer. Never touches the
model, dataset, forecast or the caller's appliance objects (everything is copied).

    simulate(appliances, forecast, source, scenarios, rates=None, limit_kw=None)

scenarios: dict name -> changes, where changes may contain
    "limit_kw": new household limit (kW) or None for no limit
    "remove":   [appliance names] to leave out
    "add":      [Appliance, ...] extra appliances (names must be new)
    "overrides": {appliance name: {"power_kw"|"duration_h"|"preferred_start"|"earliest"|"latest_end": value}}

Returns {"baseline": result, "scenarios": {name: result + "vs_baseline"}} (JSON-friendly).
Each result: status, label, estimate_type, limit_kw, appliances, schedule (optimizer rows), usual_load,
optimized_load, cost_before, cost_after, saving, saving_pct, peak_*, violations.
violations: list of {"type": "limit_exceeded"|"window_too_short"|"limit_unmet_by_appliance", ...}.
Scenario numbers are model-based ESTIMATES under the assumed tariff, not measured savings.
"""
from dataclasses import replace

import numpy as np

from src import intel_common as ic
from src.optimizer import NOTE_WINDOW, optimize
from src.tariff import hourly_rates

EDITABLE = {"power_kw", "duration_h", "preferred_start", "earliest", "latest_end"}
KNOWN_CHANGES = {"limit_kw", "remove", "add", "overrides"}
ESTIMATE_TYPE = "scenario estimate (not measured savings)"


def apply_changes(appliances, limit_kw, changes):
    """Return (new appliance list, new limit) without mutating the inputs."""
    changes = changes or {}
    unknown = set(changes) - KNOWN_CHANGES
    if unknown:
        raise ValueError(f"unknown scenario keys: {sorted(unknown)}")
    apps = [replace(a) for a in appliances]
    names = [a.name for a in apps]
    if len(set(names)) != len(names):
        raise ValueError("appliance names must be unique for what-if scenarios")
    for n in changes.get("remove", []):
        if n not in names:
            raise ValueError(f"cannot remove unknown appliance: {n}")
    apps = [a for a in apps if a.name not in set(changes.get("remove", []))]
    for n, fields_ in changes.get("overrides", {}).items():
        target = [a for a in apps if a.name == n]
        if not target:
            raise ValueError(f"cannot override unknown or removed appliance: {n}")
        bad = set(fields_) - EDITABLE
        if bad:
            raise ValueError(f"cannot change {sorted(bad)} (allowed: {sorted(EDITABLE)})")
        for k, v in fields_.items():
            setattr(target[0], k, v)
    for new in changes.get("add", []):
        if new.name in [a.name for a in apps] or new.name in names:
            raise ValueError(f"added appliance name already exists: {new.name}")
        apps.append(replace(new))
    return apps, changes.get("limit_kw", limit_kw) if "limit_kw" in changes else limit_kw


def run_scenario(appliances, forecast, source, rates=None, limit_kw=None, changes=None):
    rates = hourly_rates() if rates is None else np.asarray(rates, dtype=float)
    status, reason, fc = ic.check_forecast(forecast, source)
    base = {"status": status, "status_reason": reason, "label": ic.LABELS[status], "estimate_type": ESTIMATE_TYPE}
    if status == ic.STATUS_UNAVAILABLE:
        return ic.jsonable(base)
    apps, lim = apply_changes(appliances, limit_kw, changes)
    rows, _, _ = optimize(apps, rates)
    c = ic.build_context(fc, apps, rows, rates, lim)
    viol = []
    if lim is not None:
        viol.append({"type": "household_limit_unverifiable", "limit_kw": lim})
    for a, r in zip(apps, rows):
        if r["note"] == NOTE_WINDOW:
            viol.append({"type": "window_too_short", "appliance": a.name})
    base.update({"limit_kw": lim, "appliances": [vars(a).copy() for a in apps], "schedule": rows,
                 "usual_appliance_load": c["usual_app"],
                 "optimized_appliance_load": c["opt_app"],
                 "cost_before": c["cost_before"], "cost_after": c["cost_after"],
                 "saving": c["saving"], "saving_pct": c["saving_pct"],
                 "limit_check_available": False, "violations": viol})
    return ic.jsonable(base)


def compare(baseline, scenario):
    """Differences scenario - baseline for the headline numbers (None if either is unavailable)."""
    if "cost_after" not in baseline or "cost_after" not in scenario:
        return None
    keys = ("cost_before", "cost_after", "saving", "saving_pct")
    d = {f"{k}_diff": scenario[k] - baseline[k] for k in keys}
    d["n_violations_baseline"] = len(baseline["violations"])
    d["n_violations_scenario"] = len(scenario["violations"])
    return d


def simulate(appliances, forecast, source, scenarios, rates=None, limit_kw=None):
    baseline = run_scenario(appliances, forecast, source, rates, limit_kw)
    out = {"baseline": baseline, "scenarios": {}}
    for name, ch in scenarios.items():
        res = run_scenario(appliances, forecast, source, rates, limit_kw, ch)
        res["vs_baseline"] = compare(baseline, res)
        out["scenarios"][name] = res
    return ic.jsonable(out)
