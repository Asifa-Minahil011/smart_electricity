"""Historical evaluation of estimated appliance-only scheduling costs.

Household meter readings do not identify individual appliance consumption.
Savings below are simulated appliance-cost estimates, not household bill savings.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.forecast import forecast_for_day, load_history, load_model
from src.optimizer import DEFAULT_APPLIANCES, Appliance, load_profile, optimize
from src.tariff import daily_cost, hourly_rates, percent_saving


def evaluate(model, history, days, limit_kw=None):
    rates = hourly_rates()
    apps = [Appliance(*a) for a in DEFAULT_APPLIANCES]
    naive = load_profile(apps, [a.preferred_start for a in apps])
    rows, skipped = [], []

    for day in days:
        try:
            fc, actual = forecast_for_day(model, history, day)
        except (RuntimeError, ValueError, TypeError, KeyError) as exc:
            skipped.append((str(pd.Timestamp(day).date()), f"forecast failed: {exc}"))
            continue

        if fc is None or actual is None:
            skipped.append((str(pd.Timestamp(day).date()), "not enough history or incomplete day"))
            continue

        fc, act = fc.to_numpy(), actual.to_numpy()
        sched, _, _ = optimize(apps, rates)
        opt = load_profile(apps, [r["optimal_start"] for r in sched])
        before, after = daily_cost(naive, rates), daily_cost(opt, rates)

        rows.append({
            "day": pd.Timestamp(day).date(),
            "appliance_cost_before": before,
            "appliance_cost_after": after,
            "appliance_saving": before - after,
            "appliance_saving_pct": percent_saving(before, after),
            "forecast_mae": float(np.abs(fc - act).mean()),
            "household_limit_check_available": False,
        })

    df = pd.DataFrame(rows)
    df.attrs["skipped_days"] = skipped
    df.attrs["days_requested"] = len(days)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=float, default=6.0,
                    help="retained for CLI compatibility; household limit cannot be verified")
    ap.add_argument("--step", type=int, default=7)
    ap.add_argument("--start", default="2010-01-01")
    ap.add_argument("--out", default="results/savings.csv")
    a = ap.parse_args()

    model, history = load_model(), load_history()
    if model is None or history is None:
        raise SystemExit("Need models/best_model.joblib and src/data_prep.load_data()")

    days = pd.date_range(
        a.start,
        history.index.max().normalize() - pd.Timedelta(days=1),
        freq=f"{a.step}D",
    )
    df = evaluate(model, history, days, a.limit)
    if df.empty:
        raise SystemExit("No days could be evaluated")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)

    print(f"Days evaluated: {len(df)} of {df.attrs['days_requested']}")
    if df.attrs["skipped_days"]:
        print(f"Skipped {len(df.attrs['skipped_days'])} days, first: {df.attrs['skipped_days'][0]}")
    print(f"Mean daily appliance cost before: {df.appliance_cost_before.mean():.3f}")
    print(f"Mean daily appliance cost after: {df.appliance_cost_after.mean():.3f}")
    print(
        f"Mean estimated appliance saving: {df.appliance_saving.mean():.3f} "
        f"({df.appliance_saving_pct.mean():.1f}%)"
    )
    print(f"Mean forecast MAE: {df.forecast_mae.mean():.3f} kW")
    print("Household power-limit compliance: unavailable (no appliance-level disaggregation)")
    print(f"Saved per-day results to {a.out}")


if __name__ == "__main__":
    main()
