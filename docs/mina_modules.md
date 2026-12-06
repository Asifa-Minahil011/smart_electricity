# Optimization & Intelligence modules (Mina) - interfaces and integration notes

Standalone logic. No Streamlit and no model code in these modules. (A later PR adapted `app.py` and `ui/house3d.py` to the appliance-only evaluation.) Note: the household `limit_kw` examples below describe the module API; the app and `evaluate_savings` currently run without a household limit.
All functions return JSON-friendly dicts (plain Python types).

## Common inputs
| name | meaning |
|---|---|
| `forecast` | 24 hourly kW values (array/Series) - the same forecast passed to `optimize()` |
| `source` | `"model"` (trained model) or `"dummy"`. From `get_forecast()` it is the second return value |
| `appliances` | the `list[Appliance]` passed to `optimize()` |
| `rows` | first return value of `optimize(appliances, rates, base_load=forecast, limit_kw=limit_kw)` |
| `rates`, `limit_kw` | as in `optimize()` (`rates=None` -> default tariff, `limit_kw=None` -> no limit) |

**Status field (every module):** `"ok"` = genuine model forecast; `"illustrative"` = dummy forecast (every
message is prefixed `[Illustrative]`, items carry `illustrative: true`); `"unavailable"` = no valid forecast
(no recommendations/findings/score). Show `label` next to the results.

## `src/smart_advisor.py`
`build_advice(forecast, source, appliances, rows, rates=None, limit_kw=None, evaluation=None) -> dict`
Keys: `status, status_reason, forecast_source, label, summary, recommendations, caveats`.
`evaluation` is optional: the DataFrame from `evaluate_savings.evaluate()` (adds a historical-check item).
Recommendation: `{id, title, priority ("high"|"medium"|"low"|"info"), message, evidence, appliances, illustrative}`,
sorted by priority. Ids: `shift_<name>`, `already_best`, `expensive_hours`, `total_saving`, `limit_exceeded`,
`limit_fixed`, `near_limit`, `limit_ok`, `unscheduled_window_<name>`, `unscheduled_limit_<name>`, `historical_check`, `no_appliances`.

Sample (REAL run: repo's trained model, forecast for 2010-06-15, default appliances, 6 kW limit; trimmed):
```json
{
 "status": "ok",
 "status_reason": null,
 "label": "Estimate based on the trained model's forecast and the assumed tariff. Not a guaranteed saving.",
 "summary": {
  "currency": "€",
  "cost_before": 7.551071420311928,
  "cost_after": 5.541071420311929,
  "saving": 2.009999999999999,
  "saving_pct": 26.618739091689953,
  "peak_before_kw": 5.992879343032837,
  "peak_after_kw": 5.46098108291626,
  "peak_hour_after": 6,
  "limit_kw": 6.0,
  "forecast_energy_kwh": 23.626881808042526,
  "basis": "forecast-based estimate (household load = forecast + appliances)"
 },
 "recommendations": [
  {
   "id": "shift_Washing machine",
   "title": "Move Washing machine to 05:00",
   "priority": "high",
   "message": "Run Washing machine at 05:00-07:00 instead of 18:00-20:00: estimated saving €0.15 per day (average rate 0.250 -> 0.100 €/kWh).",
   "evidence": {
    "from_start": 18,
    "to_start": 5,
    "energy_kwh": 1.0,
    "cost_before": 0.25,
    "cost_after": 0.1,
    "saving": 0.15,
    "saving_pct": 60.0
   },
   "appliances": [
    "Washing machine"
   ],
   "illustrative": false
  },
  {
   "id": "near_limit",
   "title": "Load comes close to the power limit",
   "priority": "medium",
   "message": "The optimized peak is 5.46 kW at 06:00, 91% of the 6.0 kW limit.",
   "evidence": {
    "limit_kw": 6.0,
    "peak_after_kw": 5.46098108291626,
    "peak_hour_after": 6,
    "peak_before_kw": 5.992879343032837,
    "hours_over_after": [],
    "hours_over_before": []
   },
   "appliances": [],
   "illustrative": false
  }
 ]
}
```

## `src/energy_waste.py`
`detect_energy_waste(forecast, source, appliances, rows, rates=None, limit_kw=None) -> dict`
Keys: `status, status_reason, label, findings, summary, limitations`.
Finding: `{key, title, severity ("high"|"medium"|"low"), kind: "potential inefficiency", basis, explanation, evidence, suggested_action, appliances, illustrative}`.
Household-level data only: findings are *potential* inefficiencies inferred from settings + tariff, never measured appliance waste.
The total usual-vs-optimized difference is in `summary` (not a separate finding, to avoid duplicates).

Sample (same real run, trimmed):
```json
{
 "status": "ok",
 "label": "Estimate based on the trained model's forecast and the assumed tariff. Not a guaranteed saving.",
 "findings": [
  {
   "key": "usual_expensive_Washing machine",
   "title": "Washing machine runs in costlier hours than necessary",
   "severity": "high",
   "kind": "potential inefficiency",
   "basis": "Inferred from the entered appliance settings, the tariff and the forecast; individual appliance consumption is not measured.",
   "explanation": "Running Washing machine at 18:00 costs €0.25; 05:00 would cost €0.10.",
   "evidence": {
    "usual_start": 18,
    "optimized_start": 5,
    "usual_cost": 0.25,
    "optimized_cost": 0.1,
    "extra_cost": 0.15,
    "extra_cost_pct": 60.0
   },
   "suggested_action": "Start Washing machine at 05:00 instead.",
   "appliances": [
    "Washing machine"
   ],
   "illustrative": false
  },
  {
   "key": "overlap_usual",
   "title": "Appliances overlap on the usual schedule",
   "severity": "medium",
   "kind": "potential inefficiency",
   "basis": "Inferred from the entered appliance settings, the tariff and the forecast; individual appliance consumption is not measured.",
   "explanation": "Dishwasher, EV charger, Washing machine run together at 19:00-22:00, adding up to 4.20 kW of appliance load.",
   "evidence": {
    "overlap_hours": [
     19,
     20,
     21
    ],
    "max_appliance_kw": 4.2,
    "household_peak_hour": 21,
    "overlap_contains_household_peak": true
   },
   "suggested_action": "Stagger these appliances so they do not run at the same time.",
   "appliances": [
    "Dishwasher",
    "EV charger",
    "Washing machine"
   ],
   "illustrative": false
  }
 ],
 "summary": {
  "currency": "€",
  "appliance_cost_usual": 3.5500000000000003,
  "appliance_cost_optimized": 1.54,
  "potential_saving": 2.0100000000000002,
  "potential_saving_pct": 56.61971830985916,
  "n_findings": 4
 }
}
```

## `src/what_if.py` (standalone, pending team approval; not integrated anywhere)
`simulate(appliances, forecast, source, scenarios, rates=None, limit_kw=None) -> {"baseline": ..., "scenarios": {name: ...}}`
`scenarios = {"Lower limit": {"limit_kw": 4}, "No EV": {"remove": ["EV charger"]}, "Bigger EV": {"overrides": {"EV charger": {"power_kw": 7.0}}}}`
Allowed changes: `limit_kw, remove, add, overrides` (fields `power_kw, duration_h, preferred_start, earliest, latest_end`).
Each result has `schedule, usual_load, optimized_load, cost_before, cost_after, saving, saving_pct, violations, estimate_type`;
each scenario also has `vs_baseline` deltas. Inputs are copied, never mutated. Estimates only - not measured savings.

## `src/savings_score.py`
`compute_savings_score(forecast, source, appliances, rows, rates=None, limit_kw=None, actual_load=None) -> dict`
`score = 100*(0.50*capture + 0.25*limit_ok + 0.25*scheduled)`, capped at 60 if the schedule is infeasible.
`capture` = actual appliance saving / maximum possible saving (every appliance at its cheapest slot in its window, ignoring the limit; 1.0 if nothing to save).
`limit_ok` = hours within limit / 24. `scheduled` = appliances without optimizer note / total.
`basis` = `"forecast_based"` or `"actual_historical"` (when `actual_load` is given). Bands: >=80 excellent, 60-79 good, 40-59 fair, <40 poor.
Weights, cap and bands are design parameters for the team to confirm.

## Changes to existing files (Mina's scope)
- `src/optimizer.py`: input validation (`validate_appliances`, rates/base_load/limit checks, raises `ValueError`/`TypeError`);
  notes constants `NOTE_WINDOW`/`NOTE_LIMIT` (same strings as before); a "window too short" appliance's load now counts for
  later appliances (previously a limit breach caused by it was not flagged). Algorithm, signatures and row format unchanged.
- `src/tariff.py`: `hourly_rates()` rejects gaps/overlaps/negative or non-finite prices; `daily_cost()` checks lengths;
  new `percent_saving()` (0.0 when cost before <= 0) and `rate_tiers()`. Default tariff and its values unchanged.
- `src/evaluate_savings.py`: safe `saving_pct`; skipped days are recorded in `df.attrs["skipped_days"]` and
  `df.attrs["days_requested"]` instead of being silently dropped. Columns and return type unchanged.

## For Manahil (UI integration, nothing done in `app.py`)
After the existing `rows, _, _ = optimize(...)` and `forecast, source` are available in `app.py`:
```python
from src.smart_advisor import build_advice
from src.energy_waste import detect_energy_waste
from src.savings_score import compute_savings_score
advice = build_advice(forecast, source, appliances, rows, rates, limit_kw)           # evaluation=df optional
waste  = detect_energy_waste(forecast, source, appliances, rows, rates, limit_kw)
score  = compute_savings_score(forecast, source, appliances, rows, rates, limit_kw)  # actual_load=actual if known
```
- Always display `label`; if `status != "ok"` show it prominently and do not present values as model results.
- `optimize()` now raises `ValueError` for invalid appliances; the current sidebar limits already prevent them.
- `evaluate()` result may be empty with `attrs["skipped_days"]`; consider showing "N of M days evaluated".
- `source` must be passed through from `get_forecast()` / `"model"` for `forecast_for_day()` (genuine) - never "model" for the dummy.

## Material for the final README (modules and commands)
- Modules: optimizer (greedy scheduler), tariff (time-of-use cost), evaluate_savings (backtest on actual load),
  smart_advisor, energy_waste, what_if, savings_score, intel_common (shared helpers).
- Tests: `python -m pytest -q` (all) or `python -m pytest tests/test_optimizer.py tests/test_tariff.py tests/test_evaluate_savings.py tests/test_smart_advisor.py tests/test_energy_waste.py tests/test_what_if.py tests/test_savings_score.py -q`.
- Limitations: tariff rates are assumed, not a real bill; savings are estimates, not guaranteed; household-level data only;
  the greedy scheduler minimizes cost per appliance and may stack appliances into the cheapest hours (raising the peak).
